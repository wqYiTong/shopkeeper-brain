"""
文件导入后端服务接口（FastAPI）

接口一览：
  GET  /import.html       → 导入页面
  POST /upload            → 多文件上传（存本地 + 后台启动导入图）
  GET  /status/{task_id}  → 查询任务进度（done_list / running_list / status）

启动：
  python -m api.file_import_service
  （或者 uvicorn api.file_import_service:app --reload）
"""
import time
import uuid
from datetime import datetime
from pathlib import Path

import uvicorn
from fastapi import FastAPI, UploadFile, BackgroundTasks
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse

from processor.import_processor.main_graph import kb_import_app
from processor.import_processor.state import get_default_state
from utils.path_util import PROJECT_ROOT
from utils.task_utils import (
    get_running_task_list, get_done_task_list,
    add_running_task, add_done_task,
    get_task_status, update_task_status,
    TASK_STATUS_PROCESSING, TASK_STATUS_COMPLETED, TASK_STATUS_FAILED,
)
from common.logging.logger import logger

# 创建fastapi应用实例
app = FastAPI()

# 跨域配置（页面可能在不同端口打开）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============ 页面跳转接口 ============
@app.get("/import.html")
def to_import_page():
    html_path = PROJECT_ROOT / "page" / "import.html"
    return FileResponse(
        path=str(html_path),
        media_type="text/html"
    )


# ============ 后台任务：跑导入图 ============
def run_graph(task_id: str, local_dir: str, local_file_path: str):
    """
    在后台执行 LangGraph 导入全流程。
    由 BackgroundTasks 调用——接口会立刻返回，不用等导入完成。
    """
    try:
        update_task_status(task_id, TASK_STATUS_PROCESSING)
        logger.info(f"[{task_id}] 开始执行LangGraph全流程，本地文件路径：{local_file_path}")

        init_state = get_default_state()
        init_state["task_id"] = task_id
        init_state["local_dir"] = local_dir
        init_state["local_file_path"] = local_file_path
        kb_import_app.invoke(init_state)

        update_task_status(task_id, TASK_STATUS_COMPLETED)
        logger.info(f"[{task_id}] LangGraph全流程执行完毕，任务完成")
    except Exception as e:
        update_task_status(task_id, TASK_STATUS_FAILED)
        logger.error(f"[{task_id}] LangGraph全流程执行失败，异常信息：{str(e)}", exc_info=True)


# ============ 上传文件接口 ============
@app.post("/upload")
async def file_upload(files: list[UploadFile], background_tasks: BackgroundTasks):
    """
    多文件上传：
      接收文件 → 存到 output/日期/任务ID/ → 加入后台任务（跑导入图）
    返回每个文件对应的 task_id（前端拿它轮询 /status）
    """
    today_str = datetime.today().strftime("%Y%m%d")
    date_based_root_dir = PROJECT_ROOT / "output" / today_str

    task_ids = []
    for file in files:
        task_id = str(uuid.uuid4())
        task_ids.append(task_id)
        logger.info(f"[{task_id}] 开始处理上传文件，文件名：{file.filename}，文件类型：{file.content_type}")

        add_running_task(task_id, "upload_file")

        # 每个任务一个目录：output/日期/task_id/
        local_dir = date_based_root_dir / task_id
        local_dir.mkdir(parents=True, exist_ok=True)

        local_file_path: Path = local_dir / file.filename
        file_data = await file.read()
        local_file_path.write_bytes(file_data)
        logger.info(f"[{task_id}] 文件已保存至本地，路径：{local_file_path}")
        add_done_task(task_id, "upload_file")

        # 把"跑图"丢到后台
        background_tasks.add_task(
            run_graph,
            task_id,
            str(local_dir),
            str(local_file_path)
        )
        logger.info(f"[{task_id}] 已将LangGraph全流程加入后台任务，任务已启动")

    logger.info(f"多文件上传处理完毕，共处理{len(files)}个文件，生成TaskID列表：{task_ids}")
    return {
        "code": 200,
        "message": f"Files uploaded successfully, total: {len(files)}",
        "task_ids": task_ids
    }


# ============ 任务状态查询接口 ============
@app.get("/status/{task_id}")
def get_status(task_id: str):
    running_task_list = get_running_task_list(task_id)
    done_task_list = get_done_task_list(task_id)
    task_status = get_task_status(task_id)

    return {
        "code": 200,
        "task_id": task_id,
        "done_list": done_task_list,
        "running_list": running_task_list,
        "status": task_status
    }


# ============ 启动入口 ============
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)

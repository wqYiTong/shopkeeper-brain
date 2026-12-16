import os
import shutil
import time
from pathlib import Path

import requests

from common.config.mineru_config import mineru_config
from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState, create_default_state
from utils.path_util import PROJECT_ROOT
from utils.task_utils import add_done_task, add_running_task


@step_log("step_1_validate_and_get_data")
def step_1_validate_and_get_data(state) -> tuple[Path, Path]:
    """
    入参: state
    出参: pdf_path_obj [Path]  local_dir_obj [Path]
    步骤:
      1. 通过state获取对应的地址
      2. 进行非空校验(pdf_path -> none -> 结束 | local_dir 给与默认地址)
      3. 将两个参数转成Path (str -> Path )
      4. 判断pdf_path_obj是否有文件,local_dir_path 是否存在文件夹
         没有文件->抛出异常
         没有文件夹 -> 创建文件mkdir
      5. 返回两个路径对象-元组
    """
    # 1. 获取state中定义的地址
    pdf_path = state.get("pdf_path")
    local_dir = state.get("local_dir")
    # 2. 做非空判断
    if not pdf_path:
        # pdf地址不存在
        logger.error("pdf_path的值为空,无法读取文件,直接抛出异常!")
        raise ValueError("pdf_path的参数值为空,无法读取文件!")
    if not local_dir:
        # 输出警告日志
        logger.warning("没有传入local_dir地址,给与默认值!")
        local_dir = PROJECT_ROOT / "output"  # Path
        state["local_dir"] = str(local_dir)
    # 3.将地址转化成Path对象
    pdf_path_obj = Path(pdf_path)
    # Path(str -> Path -> 返回  | Path -> 直接返回Path)
    local_dir_obj = Path(local_dir)
    # 4. 判断是否真的存在
    # pdf文件
    if not pdf_path_obj.is_file():
        # pdf地址不存在,抛出异常
        logger.error(f"pdf_path:{pdf_path_obj},不存在或者不是一个文件!")
        raise ValueError(f"pdf_path:{pdf_path_obj},不存在或者不是一个文件!")
    if not local_dir_obj.is_dir():
        logger.warning(f"local_dir:{local_dir_obj}不存在，或者不是文件夹,我们主动创建!")
        # parents=True  可以创建多层结构文件夹
        # exist_ok=True 存在也不报错! 没有才会创建
        local_dir_obj.mkdir(parents=True, exist_ok=True)
    return pdf_path_obj, local_dir_obj


@step_log("step_2_upload_and_poll")
def step_2_upload_and_poll(pdf_path_obj) -> str:
    """
    入参: pdf_path_obj
    出参: zip_url (str)
    步骤:
      1. 参数校验 (minerU -> 检查下miner url和key)
      2. 申请上传地址 (minerU) [batch_id]
      3. 向执行地址进行上传文件
      4. 轮询获取返回结果(zip_url) [batch_id]
      5. 返回zip_url
    """
    # 1. ===========校验minerU核心参数===========
    if not mineru_config.base_url or not mineru_config.api_key:
        logger.error("minerU配置错误,请检查minerU配置!")
        raise ValueError("minerU配置错误,请检查minerU配置!")

    # 2. ===========申请上传地址和批量ID===========
    token = mineru_config.api_key
    url = f"{mineru_config.base_url}/file-urls/batch"
    header = {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}

    data = {
        "files": [{"name": f"{pdf_path_obj.name}", "data_id": f"{pdf_path_obj.stem}"}],
        "model_version": "vlm",
    }

    response = requests.post(url, headers=header, json=data)
    # 结果处理和解析 上传地址和批量ID
    # http原始的状态码
    http_status_code = response.status_code
    if http_status_code != 200:
        logger.error(
            f"申请上传地址失败,返回状态码为:{http_status_code},请检查minerU配置!"
        )
        raise RuntimeError(
            f"申请上传地址失败,返回状态码为:{http_status_code},请检查minerU配置!"
        )
    # response .json() [json字符串 -> 响应体的字符数据,转成 -> 字典类型]
    # .text [获取原始的文本类型] .content [获取字节数据(返回二进制文件)]
    response_dict = response.json()
    # 获取接口调用状态码
    response_dict_code = response_dict["code"]
    # 获取接口处理信息
    response_dict_msg = response_dict["msg"]
    if response_dict_code != 0:
        logger.error(
            f"申请地址网络状态成功!但是业务失败!错误码:{response_dict_code},失败信息:{response_dict_msg}"
        )
        raise RuntimeError(
            f"申请地址网络状态成功!但是业务失败!错误码:{response_dict_code},失败信息:{response_dict_msg}"
        )
    # 获取文件上传的链接地址
    file_upload_urls = response_dict["data"]["file_urls"]
    # 获取批量操作的id，用于轮询获取本次上传解析结果
    batch_id = response_dict["data"]["batch_id"]

    if not file_upload_urls:
        logger.error("没有申请到上传地址")
        raise RuntimeError("没有申请到上传地址")
    if not batch_id:
        logger.error("没有批量操作标识")
        raise RuntimeError("没有批量操作标识")

    file_upload_url = file_upload_urls[0]
    logger.info(f">>>申请地址成功{file_upload_url}>>>")

    # 3. ===========向指定地址进行文件上传===========
    pdf_file_data = pdf_path_obj.read_bytes()
    # 获取session对象
    with requests.Session() as session:
        session.trust_env = False  # 纯净版的请求头,不随意携带代理的参数
        upload_response = session.put(file_upload_url, data=pdf_file_data)
        # 网络状态
        if upload_response.status_code != 200:
            logger.error(
                f"上传文件失败,返回状态码为:{upload_response.status_code},请检查minerU配置!"
            )
            raise RuntimeError(
                f"上传文件失败,返回状态码为:{upload_response.status_code},请检查minerU配置!"
            )

    logger.info(f">>>向{file_upload_url}上传{pdf_path_obj}成功>>>")

    # 4. =========== 轮询获取服务器的解析响应结果 ===========
    # 轮询就是死循环,终止条件: 1. 拿到结果  2. 失败了 3. 超时
    poll_url = f"{mineru_config.base_url}/extract-results/batch/{batch_id}"
    timeout = 600  # 轮询最大超时时间 单位秒
    interval_time = 3  # 设置轮询的间隔时间
    start_time = time.time()
    while True:
        # 4.1 判断是否超时了
        if time.time() - start_time > timeout:
            logger.error("轮询超时,请检查minerU配置!")
            raise TimeoutError("轮询超时,请检查minerU配置!")
        # 4.2 进行轮询请求(鲁棒性)
        try:
            poll_response = requests.get(poll_url, headers=header)
        except Exception:
            logger.warning("请求出现异常!可以稍后重试!!")
            time.sleep(interval_time)
            continue
        # 4.3 判断网络请求状态码
        http_poll_status_code = poll_response.status_code
        # 不等于200 但是5xx系列给与机会,希望minerU珍惜和修复
        if http_poll_status_code != 200:
            if 500 <= http_poll_status_code < 600:
                logger.warning(f"可有修复的网络异常,状态码为:{http_poll_status_code}")
                time.sleep(interval_time)
                continue
            else:
                logger.error(f"不可修复的网络状态异常,状态码为:{http_poll_status_code}")
                raise RuntimeError(
                    f"不可修复的网络状态异常,状态码为:{http_poll_status_code}"
                )
        # 4.4 判断业务状态码
        poll_response_dict = poll_response.json()
        if poll_response_dict["code"] != 0:
            logger.error(
                f"轮询业务异常,错误码:{poll_response_dict['code']},失败信息:{poll_response_dict['msg']}"
            )
            raise RuntimeError(
                f"轮询业务异常,错误码:{poll_response_dict['code']},失败信息:{poll_response_dict['msg']}"
            )
        # 4.5 判断具体的转化状态 state
        extract_result = poll_response_dict["data"]["extract_result"][0]
        extract_result_state = extract_result["state"]
        # 1. done 终结了 获取url地址 2. failed 终结了 失败  3. 其他 进行中 给机会
        if extract_result_state == "done":
            extract_result_url = extract_result["full_zip_url"]
            if not extract_result_url:
                logger.error("已经完成了解析,但是zip地址为空!!")
                raise RuntimeError("已经完成了解析,但是zip地址为空!!")
            logger.info(f">>>获取mineru服务器的解析结果：{extract_result_url}>>>")
            return extract_result_url
        elif extract_result_state == "failed":
            logger.error(
                f"已经完成了解析,但是失败了!!失败信息:{extract_result['err_msg']}"
            )
            raise RuntimeError(
                f"已经完成了解析,但是失败了!!失败信息:{extract_result['err_msg']}"
            )
        else:
            logger.warning(f"解析正在进行中,状态:{extract_result_state}!")
            time.sleep(interval_time)
            continue


@step_log("step_3_download_and_extract")
def step_3_download_and_extract(zip_url, local_dir_obj, stem) -> Path:
    """
    1. 从 zip_url 下载解析结果压缩包
    2. 解压到指定目录
    3. 自动查找最合适的 MD 文件（优先同名 → full.md → 第一个）
    4. 重命名为统一规范的文件名并返回
    """
    # ---------------------- 1. 下载 ZIP 压缩包 ----------------------
    # 发送请求下载解析好的 ZIP 文件
    response = requests.get(zip_url, timeout=60)
    if response.status_code != 200:
        logger.error(f"从{zip_url}下载文件失败!")
        raise RuntimeError(f"从{zip_url}下载文件失败!")
    # 拼接 ZIP 保存路径：输出目录 + 文件名_result.zip
    md_zip_path_obj = local_dir_obj / f"{stem}_result.zip"
    # 将二进制内容写入 ZIP 文件
    md_zip_path_obj.write_bytes(response.content)

    # ---------------------- 2. 解压 ZIP 文件 ----------------------
    # 解压目录 = 输出目录 / PDF 文件名（无后缀）
    extract_path_obj = local_dir_obj / stem
    # 如果解压目录已存在，先删除（防止旧文件干扰）
    if extract_path_obj.is_dir():
        shutil.rmtree(extract_path_obj)
    # 创建新的解压目录
    extract_path_obj.mkdir(parents=True, exist_ok=True)
    # 解压 ZIP 包到目标目录
    # 参数1: 压缩文件
    # 参数2: 解压到哪文件夹
    shutil.unpack_archive(md_zip_path_obj, extract_path_obj)

    # ---------------------- 3. 查找所有 MD 文件 ----------------------
    # 递归查找解压目录下所有 .md 文件
    md_file_list = list(extract_path_obj.rglob("*.md"))
    # 没有找到 MD 文件则抛出异常
    if not md_file_list:
        logger.error(f"文件解压失败,在:{extract_path_obj}没有任何md文件!")
        raise RuntimeError(f"文件解压失败,在:{extract_path_obj}没有任何md文件!")

    # ---------------------- 4. 按优先级选择 MD 文件 ----------------------
    # 优先级 1：找和 PDF 同名的 MD（最标准）
    for md_file_obj in md_file_list:
        if md_file_obj.stem == stem:
            logger.info(f"文件{md_file_obj}解压成功")
            return md_file_obj

    # 优先级 2：找不到同名，找 full.md（MinerU 默认完整导出文件）
    target_md_obj = None
    for md_file_obj in md_file_list:
        if md_file_obj.name.lower() == "full.md":
            target_md_obj = md_file_obj
            logger.info("文件解压成功,但是名字是full.md,后续需要重命名")
            break

    # 优先级 3：还找不到，直接取第一个 MD
    if not target_md_obj:
        target_md_obj = md_file_list[0]

    # ---------------------- 5. 重命名为统一规范名称 ----------------------
    # 将选中的 MD 重命名为 {stem}.md（和 PDF 同名）
    # with_name() :只负责生成新路径对象，不会修改磁盘文件
    # rename() 才是真正磁盘重命名操作。
    final_md_path_obj = target_md_obj.rename(target_md_obj.with_name(f"{stem}.md"))
    logger.info(f"文件{final_md_path_obj}解压成功")
    return final_md_path_obj


@node_log("node_pdf_to_md")
def node_pdf_to_md(state: ImportGraphState) -> ImportGraphState:
    """
    节点: PDF转Markdown (node_pdf_to_md)
    """
    # TODO 1. 添加节点到运行时列表
    add_running_task(state.get("task_id"), "node_pdf_to_md")
    # TODO 2. 从状态中获取数据并校验
    pdf_path_obj, local_dir_obj = step_1_validate_and_get_data(state)
    # TODO 3. 让MinerU进行文件的解析
    zip_url = step_2_upload_and_poll(pdf_path_obj)
    # TODO 4. 下载结果并进行解压
    md_path = step_3_download_and_extract(zip_url, local_dir_obj, pdf_path_obj.stem)
    # TODO 5. 更新状态
    state["md_path"] = md_path
    # TODO 6. 添加节点到已完成列表
    add_done_task(state.get("task_id"), "node_pdf_to_md")
    return state


if __name__ == "__main__":
    # 单元测试：验证PDF转MD全流程
    logger.info("===== 开始node_pdf_to_md节点单元测试 =====")

    logger.info(f"测试获取根地址：{PROJECT_ROOT}")

    test_pdf_name = os.path.join("doc", "hak180产品安全手册.pdf")
    test_pdf_path = os.path.join(PROJECT_ROOT, test_pdf_name)

    # 构造测试状态
    test_state = create_default_state(
        task_id="test_pdf2md_task_001",
        pdf_path=test_pdf_path,
        local_dir=os.path.join(PROJECT_ROOT, "output"),
    )

    node_pdf_to_md(test_state)

    logger.info("===== 结束node_pdf_to_md节点单元测试 =====")

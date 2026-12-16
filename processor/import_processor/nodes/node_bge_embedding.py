import json
from pathlib import Path

from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState
from utils.lm.embedding_utils import generate_embeddings
from utils.task_utils import add_running_task, add_done_task

# 向量化批次大小：每批处理 5 条切片，避免显存/内存溢出
EMBEDDING_BATCH_SIZE = 5


@step_log("step_1_validate_and_get_data")
def step_1_validate_and_get_data(state):
    # 从状态中获取chunks
    chunks = state.get("chunks")
    # 状态里没有 chunks → 尝试从备份文件读
    if not chunks:
        md_path = state.get("md_path")
        if (not md_path) or (not Path(md_path).is_file()):
            logger.error("状态中没有chunks，同时也没有md_path或者文件不存在，也不能从磁盘读取到")
            raise FileNotFoundError("状态中没有chunks，同时也没有md_path或者文件不存在，也不能从磁盘读取到")

        md_path_obj = Path(md_path)
        json_path_obj = md_path_obj.with_name(md_path_obj.stem + ".json")
        if not json_path_obj.is_file():
            logger.error(f"{json_path_obj}不存在或者不是文件")
            raise FileNotFoundError(f"{json_path_obj}不存在或者不是文件")

        chunks = json.loads(json_path_obj.read_text(encoding="utf-8"))
        logger.warning("从备份文件中读取chunks成功")
        # 从备份读出来的 chunk 没有 item_name，用 state 里的补上
        for chunk in chunks:
            chunk["item_name"] = state.get("item_name")

        state["chunks"] = chunks

    return chunks


@step_log("step_2_batch_generate_vector")
def step_2_batch_generate_vector(chunks):
    """
    分批次为 chunk 生成稠密+稀疏向量（方式3：攒批）
      方式1：一次性所有 chunk 拼成列表 → 内存压力大
      方式2：一条一条调模型 → 调用过于频繁
      方式3：每批 5 条 → 折中
    """
    for i in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
        current_chunks = chunks[i:i + EMBEDDING_BATCH_SIZE]
        # 文本 = item_name + "_" + content（把主体名带上，让向量能匹配"关于X的问题"）
        content_list: list[str] = [
            chunk.get("item_name") + "_" + chunk.get("content")
            for chunk in current_chunks
        ]
        # result: {"dense": [[1024], ...], "sparse": [{}, ...]}
        result = generate_embeddings(content_list)
        for index, chunk in enumerate(current_chunks):
            chunk["dense_vector"] = result.get("dense")[index]
            chunk["sparse_vector"] = result.get("sparse")[index]


@node_log("node_bge_embedding")
def node_bge_embedding(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 向量化 (node_bge_embedding)
    """
    # 1. 登记运行中
    add_running_task(state.get("task_id"), "node_bge_embedding")
    # 2. 取数据并校验
    chunks = step_1_validate_and_get_data(state)
    # 3. 调 BGE-M3 生成向量
    step_2_batch_generate_vector(chunks)
    # 4. 更新状态
    state["embeddings_content"] = chunks
    # 5. 登记完成
    add_done_task(state.get("task_id"), "node_bge_embedding")
    return state


if __name__ == '__main__':
    # 测试：不传 chunks → 走"从 json 备份读 + 用 item_name 补"的逻辑
    from utils.path_util import PROJECT_ROOT

    md_path = PROJECT_ROOT / "output" / "hak180产品安全手册" / "hak180产品安全手册_new.md"

    test_state = ImportGraphState({
        "task_id": "test_task_embedding_001",
        "md_path": str(md_path),
        "item_name": "Brother HAK 180 烫金机",
    })

    result_state = node_bge_embedding(test_state)

    chunks = result_state.get("chunks", [])
    print(f"chunks={len(chunks)}")
    if chunks:
        print("第一块字段:", list(chunks[0].keys()))
        print("dense 维度:", len(chunks[0]["dense_vector"]))
        print("sparse 条目数:", len(chunks[0]["sparse_vector"]))

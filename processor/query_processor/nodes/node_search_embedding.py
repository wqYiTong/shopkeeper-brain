"""
检索节点 2/7：普通向量检索（骨架版）。

真正逻辑（第 16 章）：
    rewritten_query → BGE-M3 生成稠密+稀疏向量 → Milvus 按 item_names 过滤做混合检索 → Top5 切片。

⚠️ 这是一个并行分支（和 HyDE、联网搜索同时执行）。
    只能返回自己负责的字段 {"embedding_chunks": ...}；
    如果 return state，三条分支会在同一步同时写 session_id 等公共字段，
    LangGraph 合并状态时会报"同一个 key 收到多个值"的冲突。
"""
import time

from common.logging.logger import logger, node_log
from processor.query_processor.state import QueryGraphState
from utils.task_utils import add_done_task, add_running_task


@node_log("node_search_embedding")
def node_search_embedding(state: QueryGraphState):
    """节点功能：用改写后的问题做向量检索。"""
    session_id = state["session_id"]
    is_stream = state.get("is_stream", False)

    logger.info("---node_search_embedding 开始处理---")
    add_running_task(session_id, "node_search_embedding", is_stream)

    # 占位：第 16 章这里会真正调用 BGE-M3 + Milvus
    time.sleep(1)

    add_done_task(session_id, "node_search_embedding", is_stream)
    logger.info("---node_search_embedding 处理结束---")

    # 先用字符串占位，证明"各分支只写自己的 key"；第 16 章会换成切片列表
    return {"embedding_chunks": "embedding_chunks"}

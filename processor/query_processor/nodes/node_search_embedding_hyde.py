"""
检索节点 3/7：HyDE 假设性文档检索（骨架版）。

真正逻辑（第 17 章）：
    先让 LLM 针对问题写一段"假设的理想答案"，再把答案向量化去 Milvus 检索。
    适用场景：用户问题很口语、和手册原文"字面不匹配但语义相关"。

同样属于并行分支：只返回 hyde_embedding_chunks。
"""
import time

from common.logging.logger import logger, node_log
from processor.query_processor.state import QueryGraphState
from utils.task_utils import add_done_task, add_running_task


@node_log("node_search_embedding_hyde")
def node_search_embedding_hyde(state: QueryGraphState):
    """节点功能：HyDE (Hypothetical Document Embeddings) 检索。"""
    session_id = state["session_id"]
    is_stream = state.get("is_stream", False)

    logger.info("---HyDE 开始处理---")
    add_running_task(session_id, "node_search_embedding_hyde", is_stream)

    # 占位：第 17 章会让 LLM 生成假设答案，再拿它去检索
    time.sleep(1)

    add_done_task(session_id, "node_search_embedding_hyde", is_stream)
    logger.info("---HyDE 处理结束---")

    return {"hyde_embedding_chunks": "hyde_embedding_chunks"}

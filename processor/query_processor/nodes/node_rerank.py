"""
检索节点 6/7：重排序（骨架版）。

真正逻辑（第 20 章）：
    把 RRF 候选和联网文档合并，用 BGE Reranker（Cross-Encoder）逐条打分，
    按得分"断崖"动态截断，保留最多 Top10 高质量结果。

为什么不让大模型直接读所有候选？
    Cross-Encoder 把"问题 + 文档"拼在一起读，比向量相似度更准，但更慢。
    所以先用召回粗筛出少量候选，再精排，把最相关的几篇喂给大模型。
"""
import time

from common.logging.logger import logger, node_log
from processor.query_processor.state import QueryGraphState
from utils.task_utils import add_done_task, add_running_task


@node_log("node_rerank")
def node_rerank(state: QueryGraphState):
    """节点功能：使用 Cross-Encoder 模型对 RRF 后的结果精确打分重排。"""
    session_id = state["session_id"]
    is_stream = state.get("is_stream", False)

    logger.info("---Rerank 开始处理---")
    add_running_task(session_id, "node_rerank", is_stream)

    # 占位：第 20 章会真正调用 BGE Reranker，把结果写入 state["reranked_docs"]
    time.sleep(1)

    add_done_task(session_id, "node_rerank", is_stream)
    logger.info("---Rerank 处理结束---")

    return state

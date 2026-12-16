"""
检索节点 4/7：联网搜索（骨架版）。

真正逻辑（第 18 章）：
    通过 MCP 调用百炼联网搜索，补充本地手册里没有的实时信息，
    结果是 {"title", "url", "text"} 形式的文档列表。

同样属于并行分支：只返回 web_search_docs。
"""
import time

from common.logging.logger import logger, node_log
from processor.query_processor.state import QueryGraphState
from utils.task_utils import add_done_task, add_running_task


@node_log("node_web_search_mcp")
def node_web_search_mcp(state: QueryGraphState):
    """节点功能：调用外部搜索引擎补充信息。"""
    session_id = state["session_id"]
    is_stream = state.get("is_stream", False)

    logger.info("---node_web_search_mcp 开始处理---")
    add_running_task(session_id, "node_web_search_mcp", is_stream)

    # 占位：第 18 章会调用 MCP 联网搜索
    time.sleep(1)

    add_done_task(session_id, "node_web_search_mcp", is_stream)
    logger.info("---node_web_search_mcp 处理结束---")

    return {"web_search_docs": "web_search_docs"}

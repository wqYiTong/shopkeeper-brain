"""
检索节点 1/7：确认用户问题中的核心商品名称（骨架版）。

真正逻辑在第 15 章：
    结合历史对话提取商品名、改写问题 → 用商品名到 Milvus 对齐标准型号 →
    置信度不够时生成"反问/拒答"写入 answer → 把对话写入 MongoDB。

本章只做占位实现：保证主图能编译、能跑通，并演示节点怎么"局部更新"状态。
"""
import time

from common.logging.logger import logger, node_log
from processor.query_processor.state import QueryGraphState
from utils.task_utils import add_done_task, add_running_task


@node_log("node_item_name_confirm")
def node_item_name_confirm(state: QueryGraphState):
    """
    节点功能：确认用户问题中的核心商品名称。
    输入：state["original_query"]
    输出（局部更新）：{"item_names": [...]}
    """
    session_id = state["session_id"]
    is_stream = state.get("is_stream", False)

    logger.info("---node_item_name_confirm---开始处理")
    add_running_task(session_id, "node_item_name_confirm", is_stream)

    # 占位：模拟后续"调用大模型 + 检索商品名"的耗时
    time.sleep(1)

    add_done_task(session_id, "node_item_name_confirm", is_stream)
    logger.info("---node_item_name_confirm---处理结束")

    # 只返回本节点负责的字段（局部更新），而不是 return state。
    # 第 15 章里，若无法唯一确认商品，还会多返回一个 answer；
    # 主图的路由函数看到 answer 非空就会跳过检索。
    return {"item_names": ["示例商品"]}

"""
检索节点 5/7：RRF 倒数排名融合（骨架版）。

真正逻辑（第 19 章）：
    合并普通向量检索、HyDE 检索、联网搜索三路结果，按排名做融合去重。

为什么用 RRF 而不是直接比分数？
    Milvus 相似度和网页相关性分数量纲不同，不能直接相加。
    RRF 只看"在每个榜单排第几"，把不同来源的结果拉到同一把尺子上：
        分数 = Σ 1 / (k + rank)，常用 k = 60。
    一个切片在越多榜单上排得靠前，融合后的名次就越高。

本节点是三条并行分支的汇合点：LangGraph 会等三条分支全部结束，才执行 RRF。
"""
import time

from common.logging.logger import logger, node_log
from processor.query_processor.state import QueryGraphState
from utils.task_utils import add_done_task, add_running_task


@node_log("node_rrf")
def node_rrf(state: QueryGraphState):
    """节点功能：Reciprocal Rank Fusion。"""
    session_id = state["session_id"]
    is_stream = state.get("is_stream", False)

    logger.info("---node_rrf 开始处理---")
    add_running_task(session_id, "node_rrf", is_stream)

    # 占位：第 19 章会真正做 RRF 融合，把结果写入 state["rrf_chunks"]
    time.sleep(1)

    add_done_task(session_id, "node_rrf", is_stream)
    logger.info("---node_rrf 处理结束---")

    # 本节点是串行的（前面已经汇合），返回整个 state 不会产生并行写冲突
    return state

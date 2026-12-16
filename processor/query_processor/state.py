"""
检索流程的状态定义（QueryGraphState）。

和导入流程的 ImportGraphState 一样，检索流程的每个节点也是：
    输入 state → 返回"要更新的字段"
节点之间不直接传参，全靠这份共享状态接力。

为什么字段按阶段分组？
    检索流程是：确认商品 → 多路召回 → 融合 → 重排 → 生成答案。
    每一组字段的"生产者"和"消费者"都很清楚，排错时能立刻知道该看哪个字段。

为什么用 TypedDict？
    它只是类型提示，运行时仍是普通 dict；IDE 能补全字段，写错 key 能标黄。
    节点里依然用 state["x"] / state.get("x") 访问。

为什么默认状态要 deepcopy？
    embedding_chunks / history 等都是可变对象（list/dict）。
    若多个任务共用同一个默认 dict，A 任务 append 的内容会"串"到 B 任务里。
"""
import copy
from typing import TypedDict


class QueryGraphState(TypedDict):
    """检索全流程共享的状态。"""

    # ---------- 会话与入口 ----------
    session_id: str
    """会话唯一标识。同一个 session 的多轮问答共用一个 ID，也用于 SSE 队列和任务追踪。"""

    original_query: str
    """用户原始问题，原样保存，用于展示和日志。"""

    # ---------- 多路召回（并行分支各写各的） ----------
    embedding_chunks: list
    """普通向量检索召回的切片（第 16 章实现，BGE-M3 混合检索 Top5）。"""
    hyde_embedding_chunks: list
    """HyDE 检索召回的切片（第 17 章实现：先让 LLM 写假设答案，再拿答案去检索）。"""
    web_search_docs: list
    """联网搜索召回的文档（第 18 章实现，来源 MCP）。"""

    # ---------- 融合与重排（串行） ----------
    rrf_chunks: list
    """三路召回经 RRF 融合后的候选列表（第 19 章实现）。"""
    reranked_docs: list
    """重排模型精排后的最终 Top-K 文档，直接喂给答案生成（第 20 章实现）。"""

    # ---------- 答案生成 ----------
    prompt: str
    """组装好的回答 Prompt（留档/调试用）。"""
    answer: str
    """最终答案。它同时是"短路信号"：商品名确认节点无法唯一确定型号时，
    会把反问/拒答写在这里；主图路由看到 answer 非空就直接去输出答案。"""

    # ---------- 辅助信息 ----------
    item_names: list[str]
    """从问题中提取并对齐到标准型号的商品名列表。向量检索靠它做 item_name 过滤。"""
    rewritten_query: str
    """结合历史对话改写后的完整、独立问题。后续所有检索都用它，而不是 original_query。"""
    history: list
    """历史对话记录（后续由节点按需从 MongoDB 读取）。"""
    is_stream: bool
    """是否流式输出。True 时节点通过 SSE 推 delta，前端显示打字机效果。"""
    image_urls: list[str]
    """最终答案关联的图片 URL，供前端在回答下方展示。"""


# 全流程的"干净默认值"。
# 注意：不要直接把它交给节点使用，一律走下面的函数拿深拷贝。
query_graph_default_state: QueryGraphState = {
    "session_id": "",
    "original_query": "",
    "embedding_chunks": [],
    "hyde_embedding_chunks": [],
    "web_search_docs": [],
    "rrf_chunks": [],
    "reranked_docs": [],
    "prompt": "",
    "answer": "",
    "item_names": [],
    "rewritten_query": "",
    "history": [],
    "is_stream": False,
    "image_urls": [],
}


def create_query_default_state(**overrides) -> QueryGraphState:
    """
    创建一份默认状态，并允许覆盖部分字段。

    用法（第 14 章 Web 层的调用方式）：
        state = create_query_default_state(
            session_id=session_id,
            is_stream=is_stream,
            original_query=user_query,
        )

    这里用的是 deepcopy：默认状态里的 list 都是可变对象，
    直接 `state = query_graph_default_state` 会让多个请求共用同一个列表。
    """
    state = copy.deepcopy(query_graph_default_state)
    state.update(overrides)
    return state


def get_query_default_state() -> QueryGraphState:
    """只取一份干净的默认状态（不带覆盖），语义上等同于 create_query_default_state()。"""
    return copy.deepcopy(query_graph_default_state)


def copy_query_state(state: QueryGraphState, **overrides) -> QueryGraphState:
    """
    基于已有状态复制一份新状态，并覆盖指定字段。

    什么时候用？
        重试 / 对比实验 / 不想污染原始状态时，复制一份再改。
        同样是深拷贝，所以修改新状态里的列表不会影响旧状态。
    """
    new_state = copy.deepcopy(state)
    new_state.update(overrides)
    return new_state


if __name__ == "__main__":
    # 自测：直接运行本文件
    #   .venv\Scripts\python.exe -m processor.query_processor.state
    s = create_query_default_state(
        session_id="test_001",
        original_query="华为P60怎么样?",
        is_stream=False,
    )
    print("初始化状态：", s)

    new_state = copy_query_state(s, original_query="修改后的问题")
    print("复制后的状态：", new_state)
    print("原状态的 original_query 没有被改动：", s["original_query"])

"""
检索主图：串起"确认商品 → 并行召回 → RRF 融合 → 重排 → 输出答案"。

流程图：

    START
      │
    node_item_name_confirm                ← 1. 确认商品名 + 改写问题
      │
      ├── state["answer"] 非空 ──────────────────────────→ node_answer_output
      │   （无法确定型号，已经生成了反问/拒答）
      │
      └── state["answer"] 为空 ──┬──→ node_search_embedding ──────┐
                                 ├──→ node_search_embedding_hyde ─┤
                                 └──→ node_web_search_mcp ────────┤
                                                                  ▼
                                                              node_rrf
                                                                  │
                                                                  ▼
                                                              node_rerank
                                                                  │
                                                                  ▼
                                                          node_answer_output
                                                                  │
                                                                  ▼
                                                                 END

几个要点：
    1. 条件路由函数返回的是"下一步节点名"；返回多个节点名（tuple）表示并行 fan-out。
    2. node_rrf 是三条召回分支的汇合点：LangGraph 会等三条分支都完成后才执行它（fan-in）。
    3. 三个并行召回节点只返回各自负责的字段，避免同一步合并状态时写同一个 key 冲突。
    4. 编译后得到 query_app；第 14 章的 Web 层通过 query_app.invoke(state) 调用。
"""
from langgraph.graph import END, START, StateGraph

from processor.query_processor.nodes.node_answer_output import node_answer_output
from processor.query_processor.nodes.node_item_name_confirm import node_item_name_confirm
from processor.query_processor.nodes.node_rerank import node_rerank
from processor.query_processor.nodes.node_rrf import node_rrf
from processor.query_processor.nodes.node_search_embedding import node_search_embedding
from processor.query_processor.nodes.node_search_embedding_hyde import node_search_embedding_hyde
from processor.query_processor.nodes.node_web_search_mcp import node_web_search_mcp
from processor.query_processor.state import QueryGraphState

# ===================== 1. 建图 =====================
workflow = StateGraph(QueryGraphState)

# ===================== 2. 注册节点 =====================
workflow.add_node("node_item_name_confirm", node_item_name_confirm)
workflow.add_node("node_search_embedding", node_search_embedding)
workflow.add_node("node_search_embedding_hyde", node_search_embedding_hyde)
workflow.add_node("node_web_search_mcp", node_web_search_mcp)
workflow.add_node("node_rrf", node_rrf)
workflow.add_node("node_rerank", node_rerank)
workflow.add_node("node_answer_output", node_answer_output)

# ===================== 3. 入口 =====================
# set_entry_point("x") 等价于 add_edge(START, "x")
workflow.add_edge(START, "node_item_name_confirm")


# ===================== 4. 条件路由：确认商品之后往哪走 =====================
def route_after_item_confirm(state: QueryGraphState):
    """
    确认节点之后的岔路口。

    两种走法：
      1. answer 非空：确认节点已经写好"反问/拒答"，流程到此结束，直接输出答案；
      2. answer 为空：商品已确定，三条召回分支同时开跑。

    为什么可以返回 tuple？
        条件边除了返回单个节点名，也可以返回多个节点名，LangGraph 会把它们作为
        并行分支放在同一步执行；等它们都结束后，再沿着各自的出边往下走。
    """
    if state.get("answer"):
        return "node_answer_output"
    return (
        "node_search_embedding",
        "node_search_embedding_hyde",
        "node_web_search_mcp",
    )


workflow.add_conditional_edges(
    "node_item_name_confirm",       # 从哪个节点出发做判断
    route_after_item_confirm,       # 用哪个函数判断
    {                               # path_map：把返回值映射到节点标识（必须完整）
        "node_answer_output": "node_answer_output",
        "node_search_embedding": "node_search_embedding",
        "node_search_embedding_hyde": "node_search_embedding_hyde",
        "node_web_search_mcp": "node_web_search_mcp",
    },
)

# ===================== 5. 静态边 =====================
# 三条召回分支 → 汇合到 RRF
workflow.add_edge("node_search_embedding", "node_rrf")
workflow.add_edge("node_search_embedding_hyde", "node_rrf")
workflow.add_edge("node_web_search_mcp", "node_rrf")

# 汇合之后的串行流程
workflow.add_edge("node_rrf", "node_rerank")
workflow.add_edge("node_rerank", "node_answer_output")
workflow.add_edge("node_answer_output", END)

# ===================== 6. 编译 =====================
# 编译后得到可反复调用的图对象；每次传入不同的初始 state 就是一次新查询
query_app = workflow.compile()

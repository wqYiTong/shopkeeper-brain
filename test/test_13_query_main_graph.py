"""
检索主图骨架验证（第 13 章第三步）。

验证四件事：
    1. 状态工具：默认状态每次都是深拷贝，创建/覆盖/复制不会互相污染；
    2. 条件路由：answer 非空走捷径，answer 为空走三路并行召回；
    3. 正常路线：确认商品 → 三路并行召回 → RRF → 重排 → 输出答案，整张图能跑通；
    4. 短路路线：确认节点已经写好 answer（反问/拒答）时，跳过所有检索直接输出答案。

运行（在项目根目录下）：
    .venv\\Scripts\\python.exe -m test.test_13_query_main_graph
"""
import json

from common.logging.logger import logger
from processor.query_processor.main_graph import query_app, route_after_item_confirm
from processor.query_processor.state import (
    copy_query_state,
    create_query_default_state,
    get_query_default_state,
    query_graph_default_state,
)

SEARCH_NODES = (
    "node_search_embedding",
    "node_search_embedding_hyde",
    "node_web_search_mcp",
)
NORMAL_ROUTE = (
    "node_item_name_confirm",
    *SEARCH_NODES,
    "node_rrf",
    "node_rerank",
    "node_answer_output",
)


def check(ok: bool, title: str):
    """统一断言出口：失败直接抛异常，脚本以非 0 退出码结束。"""
    if ok:
        logger.info(f"  ✅ {title}")
        return
    logger.error(f"  ❌ {title}")
    raise AssertionError(title)


def run_graph(name: str, **overrides):
    """跑一遍主图，返回（实际执行节点列表, 合并后的最终状态）。"""
    state = create_query_default_state(
        session_id=f"test_{name}",
        original_query="华为P60怎么样?",
        is_stream=False,
        **overrides,
    )
    logger.info("=" * 72)
    logger.info(f"用例：{name}")

    executed: list[str] = []
    final_state = dict(state)
    for event in query_app.stream(state, stream_mode="updates"):
        for node_name, update in event.items():
            executed.append(node_name)
            if isinstance(update, dict):
                final_state.update(update)
            logger.info(
                f"  节点 {node_name} 更新：{json.dumps(update, ensure_ascii=False, default=str)}"
            )

    logger.info(f"  实际路线：{' → '.join(executed)}")
    return executed, final_state


def test_state_helpers():
    """验证三种状态辅助函数的深拷贝语义。"""
    logger.info("=" * 72)
    logger.info("用例：状态工具（默认值 / 覆盖 / 深拷贝）")

    a = get_query_default_state()
    b = get_query_default_state()
    a["history"].append({"role": "user", "text": "hi"})
    check(
        b["history"] == [] and query_graph_default_state["history"] == [],
        "get_query_default_state() 返回深拷贝，改一份不影响另一份",
    )

    s = create_query_default_state(session_id="s1", original_query="q1", is_stream=True)
    check(
        s["session_id"] == "s1" and s["original_query"] == "q1" and s["is_stream"] is True,
        "create_query_default_state() 能覆盖指定字段",
    )
    check(
        s["answer"] == "" and s["item_names"] == [],
        "未覆盖的字段保持默认空值",
    )

    c = copy_query_state(s, original_query="q2")
    check(
        c["original_query"] == "q2" and s["original_query"] == "q1",
        "copy_query_state() 只改新状态，不污染原状态",
    )
    c["embedding_chunks"].append("x")
    check(
        s["embedding_chunks"] == [],
        "copy_query_state() 是深拷贝，列表互不影响",
    )


def test_router():
    """直接验证条件路由函数的分支判断。"""
    logger.info("=" * 72)
    logger.info("用例：条件路由函数")

    check(
        route_after_item_confirm({"answer": "请确认型号：A 还是 B？"}) == "node_answer_output",
        "answer 非空 → 直接去 node_answer_output",
    )
    check(
        route_after_item_confirm({"answer": ""}) == SEARCH_NODES,
        "answer 为空 → 并行去三路召回",
    )
    check(
        route_after_item_confirm({}) == SEARCH_NODES,
        "answer 缺省 → 同样并行去三路召回",
    )


def test_normal_route():
    """三路并行召回的分支能正确汇合，且顺序正确。"""
    executed, final_state = run_graph("normal")

    check(executed[0] == "node_item_name_confirm", "第一个节点是 node_item_name_confirm")
    check(
        len(executed) == len(NORMAL_ROUTE) and set(executed) == set(NORMAL_ROUTE),
        f"正常路线恰好执行 {len(NORMAL_ROUTE)} 个节点，无缺失无重复",
    )
    check(executed[-1] == "node_answer_output", "最后一个节点是 node_answer_output")
    check(
        executed.index("node_rrf")
        < executed.index("node_rerank")
        < executed.index("node_answer_output"),
        "RRF → 重排 → 输出答案 顺序正确",
    )
    for node_name in SEARCH_NODES:
        check(
            executed.index(node_name) < executed.index("node_rrf"),
            f"{node_name} 在 node_rrf 之前完成（三路汇合）",
        )

    check(final_state["item_names"] == ["示例商品"], "item_names 已写入状态")
    check(
        final_state["embedding_chunks"] == "embedding_chunks"
        and final_state["hyde_embedding_chunks"] == "hyde_embedding_chunks"
        and final_state["web_search_docs"] == "web_search_docs",
        "三条并行分支各自写回了自己的字段，没有状态合并冲突",
    )
    check(
        final_state["answer"].startswith("这是关于「华为P60怎么样?」"),
        "答案节点已写入 answer（当前为骨架演示文本）",
    )


def test_shortcut_route():
    """已有 answer 时（例如反问/拒答），应跳过检索直接输出。"""
    answer = "请先确认型号：华为P60 128G 还是华为P60 Art？"
    executed, final_state = run_graph("shortcut", answer=answer)

    check(
        executed == ["node_item_name_confirm", "node_answer_output"],
        "已有 answer → 跳过三路召回/RRF/重排，直接输出",
    )
    check(
        final_state["answer"] == answer,
        "短路时沿用已有 answer，不生成新答案",
    )


def main():
    logger.info("=" * 72)
    logger.info("开始验证检索主图（骨架阶段）")

    test_state_helpers()
    test_router()
    test_normal_route()
    test_shortcut_route()

    logger.info("=" * 72)
    logger.info("图结构（ASCII 图）：")
    query_app.get_graph().print_ascii()
    logger.info("=" * 72)
    logger.info("全部验证通过。下一步可以按章节填充节点内部逻辑。")


if __name__ == "__main__":
    main()

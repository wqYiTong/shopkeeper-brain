"""
主图：把 7 个节点串成一条流水线。

LangGraph 的核心概念只有三个：
    1. StateGraph(状态类型)   → 建一张"状态图"，规定所有节点共享 ImportGraphState
    2. add_node(名字, 函数)   → 往图里注册一个节点（函数必须是 state → state）
    3. add_edge / add_conditional_edges → 规定节点之间怎么走

本项目的流程图：

    START
      │
    node_entry                       ← 判断输入是 pdf 还是 md
      ├──(pdf)──→ node_pdf_to_md ──┐
      ├──(md)─────────────────────┤
      └──(其他)──→ END            │
                                  ▼
                          node_md_img           图片：VLM 摘要 + 上传 MinIO
                                  ▼
                        node_document_split     按标题切块
                                  ▼
                    node_item_name_recognition  识别"这东西叫什么"
                                  ▼
                         node_bge_embedding     文本 → 稠密/稀疏向量
                                  ▼
                        node_import_milvus      写进 Milvus
                                  ▼
                                 END
"""
import json

from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END

from common.logging.logger import logger
from processor.import_processor.state import ImportGraphState, create_default_state

# 7 个节点（目前都是空壳，第 4~10 章逐个填实现）
from processor.import_processor.nodes.node_entry import node_entry
from processor.import_processor.nodes.node_pdf_to_md import node_pdf_to_md
from processor.import_processor.nodes.node_md_img import node_md_img
from processor.import_processor.nodes.node_document_split import node_document_split
from processor.import_processor.nodes.node_item_name_recognition import node_item_name_recognition
from processor.import_processor.nodes.node_bge_embedding import node_bge_embedding
from processor.import_processor.nodes.node_import_milvus import node_import_milvus

# 配置必须在任何 os.getenv 之前加载
load_dotenv()

# ===================== 1. 建图 =====================
workflow = StateGraph(ImportGraphState)

# ===================== 2. 注册节点 =====================
# add_node(节点标识, 节点函数)
# "节点标识"就是后面连边时用的名字，建议和函数同名，方便对应
workflow.add_node("node_entry", node_entry)
workflow.add_node("node_pdf_to_md", node_pdf_to_md)
workflow.add_node("node_md_img", node_md_img)
workflow.add_node("node_document_split", node_document_split)
workflow.add_node("node_item_name_recognition", node_item_name_recognition)
workflow.add_node("node_bge_embedding", node_bge_embedding)
workflow.add_node("node_import_milvus", node_import_milvus)

# ===================== 3. 入口 =====================
# set_entry_point("x") 等价于 add_edge(START, "x")
workflow.set_entry_point("node_entry")


# ===================== 4. 条件路由：entry 之后往哪走 =====================
def route_after_entry(state: ImportGraphState) -> str:
    """
    这个函数**只做判断**，返回目标节点的"标识字符串"。
    LangGraph 拿到返回值后自动跳转。

    注意：返回值必须和下面 path_map 里的 key 对得上。
    """
    if state.get("is_md_read_enabled"):
        return "node_md_img"        # md 直接跳到图片处理，跳过 pdf 转换
    if state.get("is_pdf_read_enabled"):
        return "node_pdf_to_md"
    return END                      # 其他格式：流程到此结束


workflow.add_conditional_edges(
    "node_entry",                   # 从哪个节点出发做判断
    route_after_entry,              # 用哪个函数判断
    {                               # path_map：把"返回值"映射到"节点标识"
        "node_md_img": "node_md_img",
        "node_pdf_to_md": "node_pdf_to_md",
        END: END,
    },
)

# ===================== 5. 静态边：分支汇合后的固定顺序 =====================
# add_edge(A, B)：A 执行完一定执行 B，没有分支
workflow.add_edge("node_pdf_to_md", "node_md_img")
workflow.add_edge("node_md_img", "node_document_split")
workflow.add_edge("node_document_split", "node_item_name_recognition")
workflow.add_edge("node_item_name_recognition", "node_bge_embedding")
workflow.add_edge("node_bge_embedding", "node_import_milvus")
workflow.add_edge("node_import_milvus", END)

# ===================== 6. 编译 =====================
# compile() 之后才能 invoke / stream。
# 编译出来的对象可以反复调用，每次传不同的初始 state 就是一次新任务。
kb_import_app = workflow.compile()


if __name__ == "__main__":
    # 骨架验证：跑两种输入，看走的路线对不对
    logger.info("=" * 70)
    logger.info("测试 1：PDF 输入（应该走 entry → pdf_to_md → md_img → ... → import_milvus）")
    state_pdf = create_default_state(
        task_id="test_pdf_001",
        local_file_path="hak180产品安全手册.pdf",
    )
    final = kb_import_app.invoke(state_pdf)
    logger.info(f"最终路由标记：is_pdf_read_enabled={final.get('is_pdf_read_enabled')}, "
                f"is_md_read_enabled={final.get('is_md_read_enabled')}")

    logger.info("=" * 70)
    logger.info("测试 2：MD 输入（应该跳过 pdf_to_md）")
    state_md = create_default_state(
        task_id="test_md_001",
        local_file_path="某文档.md",
    )
    kb_import_app.invoke(state_md)

    logger.info("=" * 70)
    logger.info("测试 3：不支持的类型（应该只跑 entry 就结束）")
    state_docx = create_default_state(
        task_id="test_docx_001",
        local_file_path="某文档.docx",
    )
    kb_import_app.invoke(state_docx)

    logger.info("=" * 70)
    logger.info("图结构（ASCII 图）：")
    kb_import_app.get_graph().print_ascii()

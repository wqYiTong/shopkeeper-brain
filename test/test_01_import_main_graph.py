"""
骨架验证脚本：不实现任何业务，只验证「图能不能跑通、路线对不对」。

这是课程第 3 章的第三步。通过它你能确认三件事：
    1. 7 个节点都被正确注册（没有 import 错误）
    2. 条件路由生效（pdf 走 pdf_to_md，md 直接跳 md_img，其他格式直接结束）
    3. state 在各节点之间正确传递

运行方式（在项目根目录下执行）：
    .venv\\Scripts\\python.exe -m test.test_01_import_main_graph

注意：模块名不能以数字开头，所以文件名写成 test_01_xxx 而不是 01_xxx。
"""
import os

from common.logging.logger import logger
from utils.path_util import PROJECT_ROOT, DOC_DIR, OUTPUT_DIR
from processor.import_processor.main_graph import kb_import_app
from processor.import_processor.state import create_default_state


def run_case(name: str, local_file_path: str, need_pdf: bool = False):
    """
    跑一个用例，打印「实际执行了哪些节点」。

    为什么用 stream 而不是 invoke：
        invoke 只给你最终 state，看不到中间过程；
        stream(stream_mode="updates") 每执行完一个节点就吐一次，形如 {节点名: 更新内容}，
        正好用来验证「路线对不对」。
    """
    logger.info("=" * 72)
    logger.info(f"用例：{name}    输入：{local_file_path}")

    if need_pdf and not os.path.exists(local_file_path):
        logger.error(f"测试文件不存在：{local_file_path}")
        logger.info("请确认 doc 目录下有这个 PDF（骨架阶段只要求文件存在，节点是空壳不会真解析）")
        return []

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    state = create_default_state(
        task_id=f"test_{name}",
        local_file_path=local_file_path,
        local_dir=str(OUTPUT_DIR),
    )

    executed = []
    for step in kb_import_app.stream(state, stream_mode="updates"):
        for node_name in step.keys():
            executed.append(node_name)
            logger.info(f"  ✅ 执行了节点：{node_name}")

    logger.info(f"  实际路线：{' → '.join(executed) if executed else '(没有节点执行)'}")
    return executed


def main():
    logger.info("=" * 72)
    logger.info("开始验证导入主图（骨架阶段）")
    logger.info(f"项目根目录：{PROJECT_ROOT}")

    # 用例 1：PDF → 应该走 entry → pdf_to_md → md_img → ... → import_milvus
    pdf_path = str(DOC_DIR / "hak180产品安全手册.pdf")
    pdf_route = run_case("PDF 输入", pdf_path, need_pdf=True)

    # 用例 2：MD → 应该跳过 node_pdf_to_md
    md_route = run_case("MD 输入", str(DOC_DIR / "某文档.md"))

    # 用例 3：不支持的类型 → 只跑 node_entry 就结束
    other_route = run_case("DOCX 输入", str(DOC_DIR / "某文档.docx"))

    # ---------------- 结论 ----------------
    logger.info("=" * 72)
    logger.info("验证结论：")

    def check(title, actual, should_have, should_not_have=None):
        missing = [n for n in should_have if n not in actual]
        bad = [n for n in (should_not_have or []) if n in actual]
        if not missing and not bad:
            logger.info(f"  ✅ {title}")
        else:
            logger.info(f"  ❌ {title}   缺少={missing}  不该有={bad}")

    check("PDF 流程包含 pdf_to_md", pdf_route, ["node_entry", "node_pdf_to_md"])
    check("PDF 流程完整走到 milvus", pdf_route,
          ["node_md_img", "node_document_split", "node_item_name_recognition",
           "node_bge_embedding", "node_import_milvus"])
    check("MD 流程跳过 pdf_to_md", md_route, ["node_entry", "node_md_img"], ["node_pdf_to_md"])
    check("不支持的格式只跑 entry", other_route, ["node_entry"],
          ["node_pdf_to_md", "node_md_img"])

    logger.info("=" * 72)
    logger.info("图结构（ASCII 图）：")
    kb_import_app.get_graph().print_ascii()
    logger.info("=" * 72)
    logger.info("骨架验证结束。如果上面全是 ✅，说明流程搭好了，可以开始填节点逻辑了。")


if __name__ == "__main__":
    main()

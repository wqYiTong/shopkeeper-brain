"""
第 11 章：整图端到端测试（导入全流程）

从 PDF 开始，走完 7 个节点：
  node_entry → node_pdf_to_md → node_md_img → node_document_split
             → node_item_name_recognition → node_bge_embedding → node_import_milvus

运行：
    .venv\\Scripts\\python.exe -m test.test_11_import_full

会真实调用：MinerU（解析 PDF）、DeepSeek（看图 + 识别主体）、BGE-M3（向量化）、Milvus（入库）。
"""
import time

from common.logging.logger import logger
from processor.import_processor.main_graph import kb_import_app
from processor.import_processor.state import ImportGraphState
from utils.path_util import PROJECT_ROOT


def main():
    logger.info("=" * 72)
    logger.info("开始执行导入全流程测试")
    logger.info("=" * 72)

    test_pdf_path = PROJECT_ROOT / "doc" / "hak180产品安全手册.pdf"
    output_dir = PROJECT_ROOT / "output"
    output_dir.mkdir(exist_ok=True)

    if not test_pdf_path.is_file():
        logger.error(f"测试 PDF 不存在：{test_pdf_path}")
        return

    test_state = ImportGraphState({
        "task_id": "test_import_full_001",
        "local_file_path": str(test_pdf_path),
        "local_dir": str(output_dir),
    })

    start = time.time()
    final_state = kb_import_app.invoke(test_state)
    cost = time.time() - start

    logger.info("=" * 72)
    logger.info("导入全流程测试完成")
    logger.info("=" * 72)
    logger.info(f"总耗时    : {cost:.1f} 秒")
    logger.info(f"file_title: {final_state.get('file_title')}")
    logger.info(f"item_name : {final_state.get('item_name')}")
    logger.info(f"md_path   : {final_state.get('md_path')}")
    logger.info(f"chunks    : {len(final_state.get('chunks', []))} 个")
    logger.info(f"vectors   : {len(final_state.get('embeddings_content', []))} 个")

    chunks = final_state.get("chunks", [])
    if chunks:
        logger.info(f"chunk[0] 字段: {list(chunks[0].keys())}")
        logger.info(f"dense 维度   : {len(chunks[0].get('dense_vector', []))}")


if __name__ == "__main__":
    main()

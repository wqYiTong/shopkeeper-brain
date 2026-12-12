"""
节点：PDF 转 Markdown（node_pdf_to_md）

作用：把 PDF 这种非结构化数据转成 Markdown 结构化数据。

未来要实现：
    调用 MinerU 云端 API 上传 PDF。
    轮询任务状态，拿到结果 zip。
    下载解压，得到 md + images/，写入 state["md_path"]。

当前状态：空壳（只返回 state），先保证主图流程能跑通，
        具体实现放在后面的章节里填。
"""
from common.logging.logger import logger, node_log
from processor.import_processor.state import ImportGraphState


@node_log("node_pdf_to_md")
def node_pdf_to_md(state: ImportGraphState) -> ImportGraphState:
    return state
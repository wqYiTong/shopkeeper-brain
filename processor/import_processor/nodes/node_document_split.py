"""
节点：文档切分（node_document_split）

作用：把长文档切成小片（Chunks），才能做向量化和检索。

未来要实现：
    按 Markdown 标题层级做递归切分。
    对过长的段落做二次切分。
    给每片补 metadata（file_title / parent_title / part）。

当前状态：空壳（只返回 state），先保证主图流程能跑通，
        具体实现放在后面的章节里填。
"""
from common.logging.logger import logger, node_log
from processor.import_processor.state import ImportGraphState


@node_log("node_document_split")
def node_document_split(state: ImportGraphState) -> ImportGraphState:
    return state
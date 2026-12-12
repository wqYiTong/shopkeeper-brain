"""
节点：向量化（node_bge_embedding）

作用：用 BGE-M3 模型把文本转成向量（Embedding）。

未来要实现：
    加载 BGE-M3 模型（本地模型路径见 .env）。
    对每个 chunk 生成 dense（稠密）+ sparse（稀疏）向量。
    写入 state["embeddings_content"]，准备入库。

当前状态：空壳（只返回 state），先保证主图流程能跑通，
        具体实现放在后面的章节里填。
"""
from common.logging.logger import logger, node_log
from processor.import_processor.state import ImportGraphState


@node_log("node_bge_embedding")
def node_bge_embedding(state: ImportGraphState) -> ImportGraphState:
    return state
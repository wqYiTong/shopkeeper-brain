"""
节点：导入向量库（node_import_milvus）

作用：把向量数据写进 Milvus。

未来要实现：
    连接 Milvus，确保 collection 存在。
    按 item_name 删除旧数据（幂等：同一个文档重导不会重复）。
    批量插入新数据，把返回的 id 回填。

当前状态：空壳（只返回 state），先保证主图流程能跑通，
        具体实现放在后面的章节里填。
"""
from common.logging.logger import logger, node_log
from processor.import_processor.state import ImportGraphState


@node_log("node_import_milvus")
def node_import_milvus(state: ImportGraphState) -> ImportGraphState:
    return state
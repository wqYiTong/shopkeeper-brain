"""
节点：主体识别（node_item_name_recognition）

作用：识别这篇文档讲的是什么东西（Item Name）。

未来要实现：
    取文档前几段内容。
    调 LLM 识别主体（如「HAK 180 烫金机」）。
    写入 state["item_name"]，并回填到每个 chunk。

当前状态：空壳（只返回 state），先保证主图流程能跑通，
        具体实现放在后面的章节里填。
"""
from common.logging.logger import logger, node_log
from processor.import_processor.state import ImportGraphState


@node_log("node_item_name_recognition")
def node_item_name_recognition(state: ImportGraphState) -> ImportGraphState:
    return state
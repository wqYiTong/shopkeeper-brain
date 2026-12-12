"""
节点：图片处理（node_md_img）

作用：处理 Markdown 里引用的图片（Image）。

未来要实现：
    扫描 md 里引用了哪些图片。
    调视觉模型给每张图生成中文描述。
    上传图片到 MinIO 拿到外链。
    把 md 里的图片语法替换成「描述 + 外链」。

当前状态：空壳（只返回 state），先保证主图流程能跑通，
        具体实现放在后面的章节里填。
"""
from common.logging.logger import logger, node_log
from processor.import_processor.state import ImportGraphState


@node_log("node_md_img")
def node_md_img(state: ImportGraphState) -> ImportGraphState:
    return state
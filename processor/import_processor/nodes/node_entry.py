"""
节点：入口节点（node_entry）

作用：作为图的 Entry Point，负责接收外部输入并决定流程走向。

未来要实现：
    接收文件路径。
    判断文件类型（PDF / Markdown）。
    设置 state 里的路由标记 is_pdf_read_enabled / is_md_read_enabled。

当前状态：空壳（只返回 state），先保证主图流程能跑通，
        具体实现放在后面的章节里填。
"""
from common.logging.logger import logger, node_log
from processor.import_processor.state import ImportGraphState


@node_log("node_entry")
def node_entry(state: ImportGraphState) -> ImportGraphState:
    # 骨架阶段先写一个最简单的判断，让主图能跑通。
    # 第 4 章（04_..._节点1_node_entry.md）会把这里换成完整实现：
    #   - 校验文件是否存在、后缀是否支持
    #   - 把 local_file_path 标准化成 pdf_path / md_path
    #   - 生成 file_title
    path = state.get("local_file_path", "")
    if path.endswith(".pdf"):
        state["is_pdf_read_enabled"] = True
    elif path.endswith(".md"):
        state["is_md_read_enabled"] = True
    return state
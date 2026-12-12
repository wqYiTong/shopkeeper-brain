"""
导入流程的状态定义（ImportGraphState）。

这是整个项目**最重要的数据结构**。想清楚这里有什么，比写代码更重要。

为什么需要"状态"？
    LangGraph 的每个节点都是一个函数：  输入 state → 输出 state（或局部更新）
    节点之间不直接传参，而是**共享同一个 state 字典**：
        节点A 往 state 里写 md_path
        节点B 从 state 里读 md_path
    所以 state 就是整条流水线的"共享白板"。

为什么用 TypedDict？
    TypedDict 是 typing 里的东西，它**不影响运行时**（还是普通 dict），
    但能让 IDE 和类型检查器知道"这个字典应该有哪些 key、类型是什么"。
    写 state["md_path"] 时会有自动补全，写错 key 会标黄。便宜又好用。

项目里怎么用？
    state 是字典，所以用 state["x"] 读写、state.get("x") 带默认值读取。
"""
from typing import TypedDict
import copy

from common.logging.logger import logger


class ImportGraphState(TypedDict):
    """所有节点共享的状态字段。每个字段都是"某一类节点负责写、后面的节点负责读"。"""

    # ---- 任务追踪 ----
    task_id: str
    """每次导入的唯一 ID。日志里靠它把一次任务的多条日志串起来。"""

    # ---- 流程控制标记（由 node_entry 写，路由函数读）----
    is_md_read_enabled: bool
    """True = 输入是 md，直接走"md 分支"（跳过 PDF 转换）。"""
    is_pdf_read_enabled: bool
    """True = 输入是 pdf，先走"pdf 分支"。"""

    # ---- 路径相关 ----
    local_dir: str
    """输出目录（md、图片、chunks.json 都落在这里）。"""
    local_file_path: str
    """用户传进来的原始文件路径（可能是 .md 也可能是 .pdf）。"""
    file_title: str
    """文档标题（一般取文件名去掉后缀）。后面切片时作为每个 chunk 的归属。"""
    pdf_path: str
    """标准化后的 PDF 路径（node_entry 写，node_pdf_to_md 读）。"""
    md_path: str
    """标准化后的 Markdown 路径（各节点读，node_md_img 可能改写成 _new.md）。"""

    # ---- 内容数据 ----
    md_content: str
    """Markdown 全文。下游直接用，不用反复读盘。"""
    chunks: list
    """切片列表。每项形如：
        {"file_title": "", "parent_title": "", "part": 1, "title": "", "content": ""}
    这是后面"识别主体 / 向量化 / 入库"的核心载体。"""
    item_name: str
    """文档级的主体名（比如"HAK 180 烫金机"）。用于入库时做幂等删除、检索时过滤。"""

    # ---- 数据库相关 ----
    embeddings_content: list
    """切片 + 向量。每项在 chunk 的基础上多了 dense_vector / sparse_vector。"""


# 默认值：用 create_default_state() 每次拿到一份**深拷贝**，避免多个任务互相污染。
graph_default_state: ImportGraphState = {
    "task_id": "",
    "is_pdf_read_enabled": False,
    "is_md_read_enabled": False,
    "local_dir": "",
    "local_file_path": "",
    "pdf_path": "",
    "md_path": "",
    "file_title": "",
    "md_content": "",
    "chunks": [],
    "item_name": "",
    "embeddings_content": [],
}


def create_default_state(**overrides) -> ImportGraphState:
    """
    创建一份默认状态，并允许覆盖部分字段。

    用法：
        create_default_state(task_id="t1", local_file_path="a.pdf")

    为什么用 deepcopy？
        graph_default_state 里有 list（chunks / embeddings_content）。
        如果直接 return 它，两个任务会共用一个 list，A 任务加的切片会出现在 B 任务里。
    """
    state = copy.deepcopy(graph_default_state)
    state.update(overrides)
    return state


def get_default_state() -> ImportGraphState:
    """只拿默认状态，不带覆盖（和上面的区别只是语义更清楚）。"""
    return copy.deepcopy(graph_default_state)


if __name__ == "__main__":
    # 自测：直接运行本文件，看状态长什么样
    #   .venv\Scripts\python.exe processor\import_processor\state.py
    s = create_default_state(task_id="demo_001", local_file_path="万用表RS-12的使用.pdf")
    logger.info(f"state = {s}")
    logger.info(f"字段数 = {len(s)}")

import json
import re
from pathlib import Path
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState
from utils.path_util import PROJECT_ROOT
from utils.task_utils import add_running_task, add_done_task

# ====================== 全局配置（可根据模型调整）======================
# 文本切块最大长度：单个文本块最多包含 1000 字符（防止过长导致向量失真）
CHUNK_MAX_SIZE = 1000
# 文本切块基准长度：单个文本块理想大小为 600 字符（兼顾语义完整性 + 检索精度）
CHUNK_SIZE = 600
# 文本块重叠长度：相邻块之间重叠 50 字符，保证语义不被切断、上下文连贯
CHUNK_OVERLAP = 50
# 最小碎片阈值：低于这个长度判定为短碎片，需要尝试合并
CHUNK_MIN = 400


@step_log("step_1_validate_get_data")
def step_1_validate_get_data(state):
    # 从状态中获取 md_content / md_path / file_title
    md_content = state.get("md_content")
    md_path = state.get("md_path")
    file_title = state.get("file_title")

    if not md_content:
        if (not md_path) or (not Path(md_path).is_file()):
            logger.error("md_content内容为空,md_path也为空或者没有对应的文件,业务无法继续,提前终止!")
            raise ValueError("md_content内容为空,md_path也为空或者没有对应的文件,业务无法继续,提前终止!")
        md_content = Path(md_path).read_text(encoding="utf-8")
        state["md_content"] = md_content

    if not file_title:
        file_title = Path(md_path).stem
        state["file_title"] = file_title

    # 统一换行符，方便后面按行处理
    md_content = md_content.replace("\r\n", "\n").replace("\r", "\n")

    return md_content, file_title, md_path


@step_log("step_2_split_document_by_title")
def step_2_split_document_by_title(md_content, file_title):
    """
    按照标题对md文件内容进行切分---保语义
    :return:   [{"file_title":"","title":"","content":""},{},{}...]
    """
    chunks: list[dict[str, Any]] = []
    current_title: str | None = None          # 当前激活的标题
    current_content_lines: list[str] = []     # 正文缓冲区
    orphan_lines: list[str] = []              # 孤儿数据缓冲区（还没有标题时的内容）
    is_code: bool = False                     # 是否在代码块中
    heading_stack: list[str] = []             # 标题栈（记住各级标题）
    title_rep = re.compile(r"^#{1,6}\s.+")
    document_lines: list[str] = md_content.splitlines()

    for line in document_lines:
        line_strip = line.strip()
        if not line_strip:
            continue

        # 代码块标记 ``` 或 ~~~：进出都翻一下标记位
        if line_strip.startswith("~~~") or line_strip.startswith("```"):
            is_code = not is_code
            if not current_title:
                orphan_lines.append(line_strip)
            else:
                current_content_lines.append(line_strip)
            continue

        # 代码块内部的 raw 行原样保留
        if is_code:
            if not current_title:
                orphan_lines.append(line)
            else:
                current_content_lines.append(line)
            continue

        if title_rep.match(line_strip):
            # 遇到新标题：先"结算"上一个标题的正文
            if current_title and len(current_content_lines) > 0:
                if len(orphan_lines) > 0:
                    current_content_lines = orphan_lines + current_content_lines
                    orphan_lines = []

                full_content = current_title + "\n" + "\n".join(current_content_lines)

                chunks.append({
                    "file_title": file_title,
                    "title": current_title,
                    "content": full_content
                })
                current_content_lines = []

            # 维护标题栈（处理跳级 / 缩级）
            heading_level = len(line_strip) - len(line_strip.lstrip("#"))
            while len(heading_stack) < heading_level:
                heading_stack.append(None)
            heading_stack = heading_stack[:heading_level]
            heading_stack[heading_level - 1] = line_strip
            current_title = "_".join([h for h in heading_stack if h])
            continue
        else:
            if not current_title:
                orphan_lines.append(line)
            else:
                current_content_lines.append(line)

    # 循环结束后，结算最后一个标题
    if current_title and (len(current_content_lines) > 0 or len(orphan_lines) > 0):
        if len(orphan_lines) > 0:
            current_content_lines = orphan_lines + current_content_lines
            orphan_lines = []
        full_content = f"{current_title}\n" + "\n".join(current_content_lines)
        chunks.append({
            "title": current_title,
            "content": full_content,
            "file_title": file_title
        })
    elif (not current_title) and len(orphan_lines) > 0:
        chunks.append({
            "title": file_title,
            "content": "\n".join(orphan_lines),
            "file_title": file_title
        })

    logger.info(f"已经根据标题进行多级切块（极简稳健版），现有的块: {len(chunks)}")
    return chunks


@step_log("_split_chunk_content")
def _split_chunk_content(chunk):
    """
    使用递归切分器对超长的chunk进行切分
    :return:  list [{"file_title","title","content","parent_title","part"}, ...]
    """
    sub_chunks: list[dict[str, Any]] = []

    content = chunk.get("content")
    prefix = chunk.get("title") + "\n"      # 前缀 = 标题 + 换行
    real_content = content[len(prefix):]    # 去掉前缀的正文

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE - len(prefix),
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " "]
    )

    for index, text in enumerate(splitter.split_text(real_content), start=1):
        sub_chunks.append({
            "file_title": chunk.get("file_title"),
            "parent_title": chunk.get("title"),
            "part": index,
            "title": f"{chunk.get('title')}_{index}",
            "content": prefix + text
        })

    return sub_chunks


@step_log("_merge_chunk_content")
def _merge_chunk_content(refine_chunks):
    merged_list: list[dict[str, Any]] = []
    base_chunk: dict[str, Any] = None

    for next_chunk in refine_chunks:
        if base_chunk is None:
            base_chunk = next_chunk
            continue

        is_too_short = len(base_chunk.get("content")) < CHUNK_MIN
        if is_too_short:
            # 只有同一个父标题下的碎片才可能合并
            is_same_parent_title = (
                base_chunk.get("parent_title")
                and base_chunk.get("parent_title") == next_chunk.get("parent_title")
            )
            if is_same_parent_title:
                base_content: str = base_chunk.get("content")
                # 去掉 next_chunk 里重复的标题前缀，算出合并后的长度
                next_cleared_content: str = next_chunk.get("content")[len(next_chunk.get("parent_title")) + 1:]
                is_merged_too_long = (len(base_content) + len(next_cleared_content)) > CHUNK_MAX_SIZE
                if not is_merged_too_long:
                    base_chunk["content"] = base_content + "\n" + next_cleared_content
                else:
                    merged_list.append(base_chunk)
                    base_chunk = next_chunk
            else:
                merged_list.append(base_chunk)
                base_chunk = next_chunk
        else:
            merged_list.append(base_chunk)
            base_chunk = next_chunk

    if base_chunk:
        merged_list.append(base_chunk)

    logger.info(f"完成小于400的chunk的合并,合并后的数量:{len(merged_list)}")
    return merged_list


@step_log("step_3_refine_split_and_merge_chunks")
def step_3_refine_split_and_merge_chunks(chunks):
    """
    精细化切分：
      超长的再切（递归切分器），切完太短的再合
    """
    refine_chunks: list[dict[str, Any]] = []

    for chunk in chunks:
        if len(chunk.get("content")) > CHUNK_SIZE:
            refine_chunks.extend(_split_chunk_content(chunk))
        else:
            refine_chunks.append(chunk)
    logger.info(f"chunks经过超长以后向短切割处理! 切割后的数量:{len(refine_chunks)}")

    refine_chunks = _merge_chunk_content(refine_chunks)
    return refine_chunks


@step_log("step_4_padding_chunks_metadata")
def step_4_padding_chunks_metadata(chunks):
    for chunk in chunks:
        if "parent_title" not in chunk:
            chunk["parent_title"] = chunk.get("title")
        if "part" not in chunk:
            chunk["part"] = 1

    logger.info(f"完成chunks的元素补充,所有属性都完整!")


@step_log("step_5_backup_chunks_json")
def step_5_backup_chunks_json(chunks, md_path):
    """把切分后的 chunks 备份成 json 文件（和 md 同目录、同名）"""
    md_path_obj = Path(md_path)
    chunk_json_path_obj = md_path_obj.with_name(md_path_obj.stem + ".json")

    chunk_json_path_obj.write_text(
        data=json.dumps(chunks, ensure_ascii=False, indent=4),
        encoding="utf-8"
    )


@node_log("node_document_split")
def node_document_split(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 文档切分 (node_document_split)
    """
    # 1. 登记运行中
    add_running_task(state.get("task_id"), "node_document_split")
    # 2. 取数据并校验
    md_content, file_title, md_path = step_1_validate_get_data(state)
    # 3. 按标题切分——保语义
    chunks: list[dict[str, Any]] = step_2_split_document_by_title(md_content, file_title)
    # 4. 精细化切分——保长度
    chunks: list[dict[str, Any]] = step_3_refine_split_and_merge_chunks(chunks)
    # 5. 补充元数据——可追溯
    step_4_padding_chunks_metadata(chunks)
    # 6. 持久化 chunks 备份
    step_5_backup_chunks_json(chunks, md_path)
    # 7. 更新状态
    state["chunks"] = chunks
    # 8. 登记完成
    add_done_task(state.get("task_id"), "node_document_split")
    return state


if __name__ == '__main__':
    # 测试：读取 node_md_img 产出的 _new.md
    test_md_path = str(PROJECT_ROOT / "output" / "hak180产品安全手册" / "hak180产品安全手册_new.md")

    test_state = {
        "md_path": test_md_path,
        "task_id": "test_task_123456",
        "md_content": "",
        "file_title": "hak180产品安全手册"
    }

    final_state = node_document_split(test_state)

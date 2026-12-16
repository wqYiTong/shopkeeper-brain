"""
检索节点 7/7：输出最终答案（骨架版）。

真正逻辑（第 21 章）：
    如果前置节点已经给了 answer（反问/拒答）就直接用；
    否则组装 Prompt 调 LLM，流式推 delta，最后提取图片并推送 FINAL，同时写入 MongoDB。

本章先把"打字机流式输出 + FINAL"这段跑通，证明状态和 SSE 通道都能用。
"""
import time

from common.logging.logger import logger, node_log
from processor.query_processor.state import QueryGraphState
from utils.sse_utils import SSEEvent, push_to_session
from utils.task_utils import add_done_task, add_running_task


@node_log("node_answer_output")
def node_answer_output(state: QueryGraphState):
    """节点功能：输出答案（支持流式打字机效果和非流式整体输出）。"""
    session_id = state["session_id"]
    is_stream = state.get("is_stream", False)

    logger.info("---node_answer_output 节点处理开始---")
    add_running_task(session_id, "node_answer_output", is_stream)

    # 前置节点若已生成 answer（如商品型号需要反问），优先使用；否则用演示文本
    base_answer = state.get("answer") or (
        f"这是关于「{state.get('original_query', '当前问题')}」的测试回答，正在演示打字机流式输出效果。"
    )
    final_text = ""

    if is_stream:
        # 流式：每吐一个字符就推一个 delta 事件，前端就能看到打字机效果
        for ch in base_answer:
            final_text += ch
            push_to_session(session_id, SSEEvent.DELTA, {"delta": ch})
            time.sleep(0.03)

        # 骨架阶段用两张固定图片演示 FINAL（第 21 章会从召回切片里提取真图）
        # 注意：这里推 FINAL 只是为了本章能独立演示；接入第 14 章 Web 层后，
        # FINAL 由服务层在 invoke 结束后统一推送，届时移除这里的推送，避免重复。
        image_urls = [
            "https://www.baidu.com/img/PCtm_d9c8750bed0b3c7d089fa7d55720d6cf.png",
            "https://atguigu.com/images/index_new/logo.png",
        ]
        push_to_session(
            session_id,
            SSEEvent.FINAL,
            {
                "answer": final_text,
                "status": "completed",
                "image_urls": image_urls,
            },
        )
        logger.info(f"流式输出完成，总长度: {len(final_text)}")
    else:
        final_text = base_answer

    add_done_task(session_id, "node_answer_output", is_stream)
    logger.info("---node_answer_output 节点处理结束---")

    # 只返回本节点负责的字段
    return {"answer": final_text}

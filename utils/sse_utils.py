import asyncio
import json
import queue
from typing import Any

from fastapi import Request

from common.logging.logger import logger


class SSEEvent:
    READY = "ready"  # 连接建立
    PROGRESS = "progress"  # 任务节点进度
    DELTA = "delta"  # LLM 流式输出增量
    FINAL = "final"  # 最终完整答案
    ERROR = "error"  # 错误信息
    CLOSE = "__close__"  # 关闭连接信号


_session_stream: dict[str, queue.Queue] = {}


def get_sse_queue(session_id: str) -> queue.Queue | None:
    return _session_stream.get(session_id)


def create_sse_queue(session_id: str) -> queue.Queue:
    q = queue.Queue()
    _session_stream[session_id] = q
    return q


def remove_sse_queue(session_id: str):
    _session_stream.pop(session_id, None)


def _sse_pack(event: str, data: dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def push_to_session(session_id: str, event: str, data: dict[str, Any]):
    q = get_sse_queue(session_id)
    if q is None:
        logger.debug(f"[SSE] 没有找到 {session_id} 的队列, event={event}")
        return
    q.put({"event": event, "data": data})


async def sse_generator(session_id: str, request: Request):
    q = get_sse_queue(session_id)
    if q is None:
        return

    loop = asyncio.get_running_loop()
    try:
        yield _sse_pack("ready", {})

        while True:
            if await request.is_disconnected():
                break
            try:
                msg = await loop.run_in_executor(None, q.get, True, 1.0)
            except queue.Empty:
                continue
            event = msg.get("event")
            data = msg.get("data")
            if event == "__close__":
                break
            yield _sse_pack(event, data)
    except (asyncio.CancelledError, ConnectionResetError, BrokenPipeError):
        return
    finally:
        remove_sse_queue(session_id)

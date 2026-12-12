"""
日志模块：全项目统一用这一个 logger。

为什么要自己封装？
    1. loguru 默认输出太啰嗦，而且不能按 .env 开关；
    2. 更重要的是我们想要两个"装饰器"：
         @node_log("node_entry")   → 自动打印：节点开始 / 节点完成(耗时) / 节点异常(堆栈)
         @step_log("step_1_xxx")   → 自动打印：步骤开始 / 步骤完成(耗时) / 步骤异常
       这样每个节点、每个步骤都不用自己写"开始/结束/计时"的样板代码。

    这两个装饰器是这套项目最值得学的设计之一：
    节点函数只关心业务，日志和计时全部由装饰器兜住。

用法：
    from common.logging.logger import logger, node_log, step_log

    logger.info("普通日志")

    @step_log("step_1_读取文件")
    def step_1(path): ...

    @node_log("node_entry")
    def node_entry(state): ...
"""
import sys
import time
from functools import wraps
from typing import Mapping

from dotenv import load_dotenv
from loguru import logger as _logger
import os

from utils.path_util import PROJECT_ROOT

# 先加载 .env，后面 os.getenv 才读得到
load_dotenv(PROJECT_ROOT / ".env")

# 从 .env 读日志配置（给了默认值，就算 .env 里没写也能跑）
LOG_CONSOLE_ENABLE = os.getenv("LOG_CONSOLE_ENABLE", "True").lower() == "true"
LOG_CONSOLE_LEVEL = os.getenv("LOG_CONSOLE_LEVEL", "INFO").upper()
LOG_FILE_ENABLE = os.getenv("LOG_FILE_ENABLE", "True").lower() == "true"
LOG_FILE_LEVEL = os.getenv("LOG_FILE_LEVEL", "INFO").upper()
LOG_FILE_RETENTION = os.getenv("LOG_FILE_RETENTION", "7 days")

LOG_DIR = PROJECT_ROOT / "logs"

# 日志格式：时间 | 级别 | 文件:函数:行号 - 消息
LOG_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{name: <22}</cyan>:<cyan>{function: <22}</cyan>:<cyan>{line: <4}</cyan> - "
    "<level>{message}</level>"
)


def _init_logger():
    """按 .env 的配置初始化 loguru（先清空默认配置，再按需添加输出）。"""
    _logger.remove()

    if LOG_CONSOLE_ENABLE:
        _logger.add(
            sink=sys.stdout,
            level=LOG_CONSOLE_LEVEL,
            format=LOG_FORMAT,
            colorize=True,
            enqueue=True,        # 异步入队，多线程/多进程下不会串行阻塞
        )

    if LOG_FILE_ENABLE:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        _logger.add(
            sink=str(LOG_DIR / "app_{time:YYYYMMDD}.log"),
            level=LOG_FILE_LEVEL,
            format=LOG_FORMAT,
            rotation="00:00",     # 每天零点切一个新文件
            retention=LOG_FILE_RETENTION,  # 过期自动删
            encoding="utf-8",     # 中文不乱码
            enqueue=True,
            backtrace=True,       # 异常时打印完整调用栈
            diagnose=True,
        )
    return _logger


logger = _init_logger()


# ---------------------- 两个装饰器 ----------------------

def _trace_id(state) -> str:
    """从 state 里取一个"任务标识"用于串联日志。取不到就返回 '-'。"""
    if isinstance(state, Mapping):
        return str(state.get("task_id") or state.get("session_id") or "-")
    return "-"


def node_log(node_name: str):
    """
    节点装饰器：包住一个节点函数，自动打印 开始 / 完成(耗时) / 异常(堆栈)。

    为什么用闭包（函数里返回函数）？
        因为装饰器要"带参数"（node_name），所以写成三层：
        node_log("名字") 返回 deco，deco 接收原函数，返回新的 wrapper。
    """
    def deco(func):
        @wraps(func)                      # 保留原函数的名字/文档字符串
        def wrapper(state, *args, **kwargs):
            trace_id = _trace_id(state)
            start = time.time()
            logger.info(f"[{node_name}] 节点开始，追踪ID={trace_id}")
            try:
                result = func(state, *args, **kwargs)
                cost_ms = int((time.time() - start) * 1000)
                logger.info(f"[{node_name}] 节点完成，追踪ID={trace_id}，耗时={cost_ms}ms")
                return result
            except Exception:
                # logger.exception 会自动带上完整堆栈
                logger.exception(f"[{node_name}] 节点异常，追踪ID={trace_id}")
                raise                      # 不吞异常，让上层知道失败了
        return wrapper
    return deco


def step_log(step_name: str):
    """步骤装饰器：比节点更细一层，用来给节点内部的每个 step_x 计时。"""
    def deco(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            start = time.time()
            logger.info(f"[{step_name}] 步骤开始")
            try:
                result = func(*args, **kwargs)
                cost_ms = int((time.time() - start) * 1000)
                logger.info(f"[{step_name}] 步骤完成，耗时={cost_ms}ms")
                return result
            except Exception:
                logger.exception(f"[{step_name}] 步骤异常")
                raise
        return wrapper
    return deco


if __name__ == "__main__":
    # 自测：直接跑这个文件，能看到日志格式和装饰器效果
    logger.info("日志模块自测：INFO")
    logger.debug("日志模块自测：DEBUG（.env 里 LOG_CONSOLE_LEVEL=DEBUG 才显示）")

    @step_log("演示步骤")
    def demo_step():
        return 1 + 1

    demo_step()
    print("日志文件目录:", LOG_DIR)

from typing import Optional

from langchain_core.exceptions import LangChainException
from langchain_openai import ChatOpenAI

from common.config.lm_config import lm_config
from common.logging.logger import logger

# 全局缓存：键为 (模型名, JSON输出模式) 元组，值为 ChatOpenAI 实例
# 作用：避免重复初始化客户端，统一实例管理
_llm_client_cache = {}


def get_llm_client(model: Optional[str] = None, json_mode: bool = False) -> ChatOpenAI:
    """
    获取带全局缓存的 LangChain ChatOpenAI 客户端实例
    适配 OpenAI 兼容 API（DeepSeek / 千问 / 等），支持自定义模型和 JSON 输出模式

    :param model: 模型名称，优先级：传入参数 > lm_config.llm_model
    :param json_mode: 是否开启 JSON 输出模式
    :return: ChatOpenAI 实例（优先从全局缓存获取）
    """
    # 1. 确定目标模型
    target_model = model or lm_config.llm_model or "qwen3-32b"
    cache_key = (target_model, json_mode)

    # 2. 缓存命中直接返回
    if cache_key in _llm_client_cache:
        logger.debug(f"[LLM客户端] 缓存命中，模型={target_model}，JSON模式={json_mode}")
        return _llm_client_cache[cache_key]

    # 3. 配置校验
    if not lm_config.api_key:
        raise ValueError("[LLM客户端] 配置缺失：请在.env中配置OPENAI_API_KEY（大模型API密钥）")
    if not lm_config.base_url:
        raise ValueError("[LLM客户端] 配置缺失：请在.env中配置OPENAI_BASE_URL（API接口基础地址）")
    logger.info(f"[LLM客户端] 开始初始化新实例：模型={target_model}，JSON模式={json_mode}")

    # 4. 参数组装
    # extra_body：千问等国产模型的私有参数（DeepSeek 会忽略），关闭思考链输出
    extra_body = {"enable_thinking": False}
    # model_kwargs：OpenAI 通用参数
    model_kwargs = {}
    if json_mode:
        model_kwargs["response_format"] = {"type": "json_object"}
        logger.debug("[LLM客户端] 已开启JSON输出模式")

    # 5. 创建客户端
    try:
        llm_client = ChatOpenAI(
            model=target_model,
            temperature=lm_config.llm_temperature or 0.1,
            api_key=lm_config.api_key,
            base_url=lm_config.base_url,
            extra_body=extra_body,
            model_kwargs=model_kwargs,
        )
    except LangChainException as e:
        raise Exception(f"[LLM客户端] 模型【{target_model}】初始化失败（LangChain层）：{str(e)}") from e

    # 6. 存入缓存
    _llm_client_cache[cache_key] = llm_client
    logger.info(f"[LLM客户端] 实例初始化成功并缓存：模型={target_model}，JSON模式={json_mode}")
    return llm_client


if __name__ == "__main__":
    logger.info("===== 开始执行LLM客户端工具测试 =====")
    try:
        client1 = get_llm_client()
        logger.info("测试1通过：默认配置客户端创建成功")

        client2 = get_llm_client(model="deepseek-flash")
        logger.info("测试2通过：指定模型客户端创建成功")

        client3 = get_llm_client(model="deepseek-flash")
        logger.info(f"测试3通过：缓存机制验证 {client2 is client3}")

        client4 = get_llm_client(json_mode=True)
        logger.info("测试4通过：JSON输出模式客户端创建成功")
    except Exception as e:
        logger.error(f"LLM客户端工具测试失败：{str(e)}", exc_info=True)
    finally:
        logger.info("===== LLM客户端工具测试结束 =====")

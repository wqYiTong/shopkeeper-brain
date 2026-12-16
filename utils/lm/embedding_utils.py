from pymilvus.model.hybrid import BGEM3EmbeddingFunction

from common.config.embedding_config import embedding_config
from common.logging.logger import logger

# 模型单例对象，避免重复初始化
_bge_m3_ef = None


def get_bge_m3_ef():
    """
    获取 BGE-M3 模型单例对象，自动加载环境变量配置
    :return: 初始化完成的 BGEM3EmbeddingFunction 实例
    """
    global _bge_m3_ef
    if _bge_m3_ef is not None:
        logger.debug("BGE-M3模型单例已存在，直接返回实例")
        return _bge_m3_ef

    # 本地有就用本地路径（你 .env 里配了 D:\ai_models\...\BAAI\bge-m3）
    # 没有就按 "BAAI/bge-m3" 自动下载
    model_name = embedding_config.bge_m3_path or "BAAI/bge-m3"
    device = embedding_config.bge_device or "cpu"
    use_fp16 = embedding_config.bge_fp16 or False

    logger.info(f"开始初始化BGE-M3模型 model={model_name} device={device} fp16={use_fp16}")

    try:
        # normalize_embeddings=True：原生 L2 归一化（适配 Milvus IP 内积检索）
        _bge_m3_ef = BGEM3EmbeddingFunction(
            model_name=model_name,
            device=device,
            use_fp16=use_fp16,
            normalize_embeddings=True,
        )
        logger.success("BGE-M3模型初始化成功，已开启原生L2归一化")
        return _bge_m3_ef
    except Exception as e:
        logger.error(f"BGE-M3模型初始化失败：{str(e)}", exc_info=True)
        raise


def generate_embeddings(texts):
    """
    为文本列表生成稠密+稀疏混合向量嵌入
    :return: {"dense": [[1024], ...], "sparse": [{特征索引:权重}, ...]}
    """
    if not isinstance(texts, list) or len(texts) == 0:
        logger.warning("生成向量入参不合法，texts必须为非空列表")
        raise ValueError("参数texts必须是包含文本的非空列表")

    logger.info(f"开始为{len(texts)}条文本生成混合向量嵌入")
    try:
        model = get_bge_m3_ef()
        embeddings = model.encode_documents(texts)

        processed_sparse = []
        for i in range(len(texts)):
            # 稀疏向量是 CSR 格式，要按 indptr 切片取出第 i 条
            # 并用 .tolist() 把 numpy 类型转成 Python 原生类型
            sparse_indices = embeddings["sparse"].indices[
                embeddings["sparse"].indptr[i]:embeddings["sparse"].indptr[i + 1]
            ].tolist()
            sparse_data = embeddings["sparse"].data[
                embeddings["sparse"].indptr[i]:embeddings["sparse"].indptr[i + 1]
            ].tolist()
            sparse_dict = {k: v for k, v in zip(sparse_indices, sparse_data)}
            processed_sparse.append(sparse_dict)

        result = {
            "dense": [emb.tolist() for emb in embeddings["dense"]],
            "sparse": processed_sparse,
        }
        logger.success(f"{len(texts)}条文本向量生成完成")
        return result

    except Exception as e:
        logger.error(f"文本向量生成失败：{str(e)}", exc_info=True)
        raise

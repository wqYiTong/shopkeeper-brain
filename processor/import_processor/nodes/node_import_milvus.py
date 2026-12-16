from typing import Any

from pymilvus import DataType

from common.config.milvus_config import milvus_config
from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState
from utils.clients.milvus_utils import get_milvus_client
from utils.task_utils import add_running_task, add_done_task


@step_log("step_1_validate_and_get_data")
def step_1_validate_and_get_data(state: ImportGraphState) -> list[dict[str, Any]]:
    # 1. 获取数据
    embeddings_content: list[dict[str, Any]] = state.get("embeddings_content")
    # 2. 数据校验
    if not embeddings_content:
        logger.error("embeddings_content没有值,业务无法继续,提前终止!")
        raise ValueError("embeddings_content没有值,业务无法继续,提前终止!")
    # 3. 返回结果
    return embeddings_content


@step_log("step_2_prepared_chunks_collection")
def step_2_prepared_chunks_collection():
    """在milvus中创建 kb_chunks 集合（切片主表）"""
    milvus_client = get_milvus_client()
    has_collection = milvus_client.has_collection(collection_name=milvus_config.chunks_collection)
    if has_collection:
        logger.warning(f"集合{milvus_config.chunks_collection}已经存在，不需要再次创建")
        return

    logger.warning(f"集合{milvus_config.chunks_collection}不存在，开始创建集合")
    schema = milvus_client.create_schema(
        auto_id=True,
        enable_dynamic_field=True,
    )
    # 字段：切片的各种元信息 + 稠密/稀疏向量
    schema.add_field(field_name="chunk_id", datatype=DataType.INT64, is_primary=True)
    schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=512)
    schema.add_field(field_name="parent_title", datatype=DataType.VARCHAR, max_length=512)
    schema.add_field(field_name="title", datatype=DataType.VARCHAR, max_length=512)
    schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=512)
    schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=65535)
    schema.add_field(field_name="part", datatype=DataType.INT8)
    schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024)
    schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)

    index_params = milvus_client.prepare_index_params()
    index_params.add_index(
        field_name="dense_vector",
        index_type="HNSW",
        index_name="dense_vector_index",
        metric_type="COSINE",
        params={"M": 64, "efConstruction": 100}
    )
    index_params.add_index(
        field_name="sparse_vector",
        index_type="SPARSE_INVERTED_INDEX",
        index_name="sparse_vector_index",
        metric_type="IP",
        params={"inverted_index_algo": "DAAT_MAXSCORE"},
    )

    milvus_client.create_collection(
        collection_name=milvus_config.chunks_collection,
        schema=schema,
        index_params=index_params
    )
    logger.success(f"集合{milvus_config.chunks_collection}创建成功~")


@step_log("step_3_insert_chunks_data")
def step_3_insert_chunks_data(embeddings_content):
    """向 kb_chunks 集合写入数据（先按 file_title 删除旧数据，幂等）"""
    milvus_client = get_milvus_client()

    file_title: str = embeddings_content[0].get("file_title")
    milvus_client.delete(
        collection_name=milvus_config.chunks_collection,
        filter=f"file_title=='{file_title}'"
    )
    logger.info(f"先从{milvus_config.chunks_collection}集合中删除{file_title}对应的数据")

    milvus_client.insert(
        collection_name=milvus_config.chunks_collection,
        data=embeddings_content
    )
    logger.info(f"向{milvus_config.chunks_collection}集合中插入数据成功~~")


@node_log("node_import_milvus")
def node_import_milvus(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 导入向量库 (node_import_milvus)
    """
    # 1. 登记运行中
    add_running_task(state.get("task_id"), "node_import_milvus")
    # 2. 取数据并校验
    embeddings_content = step_1_validate_and_get_data(state)
    # 3. 在 milvus 中创建集合
    step_2_prepared_chunks_collection()
    # 4. 向集合中插入数据
    step_3_insert_chunks_data(embeddings_content)
    logger.info(
        f"{embeddings_content[0].get('file_title')}文档对应的数据已经完成向量数据库的导入,导入的数量:{len(embeddings_content)}!"
    )
    # 5. 登记完成
    add_done_task(state.get("task_id"), "node_import_milvus")
    return state


if __name__ == '__main__':
    # 测试：先跑 node_bge_embedding 生成 embeddings_content，再导入 Milvus
    from utils.path_util import PROJECT_ROOT
    from processor.import_processor.nodes.node_bge_embedding import node_bge_embedding

    md_path = PROJECT_ROOT / "output" / "hak180产品安全手册" / "hak180产品安全手册_new.md"

    test_state = ImportGraphState({
        "task_id": "test_task_import_milvus_001",
        "md_path": str(md_path),
        "item_name": "Brother HAK 180 烫金机",
    })

    print("正在执行 node_bge_embedding（生成向量）...")
    test_state = node_bge_embedding(test_state)
    print("向量生成完成，开始入库...")
    result_state = node_import_milvus(test_state)
    print("Milvus 导入完成")

import json
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from pymilvus import DataType

from common.config.milvus_config import milvus_config
from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState
from utils.clients.milvus_utils import get_milvus_client
from utils.lm.embedding_utils import generate_embeddings
from utils.lm.lm_utils import get_llm_client
from utils.load_prompt import load_prompt
from utils.task_utils import add_running_task, add_done_task

# 主体识别上下文切片数：取前 K 个切片用于 LLM 识别
ITEM_NAME_CONTEXT_CHUNK_K = 5
# 主体识别上下文总字符数上限：防止上下文过长导致大模型输入超限
ITEM_NAME_CONTEXT_TOTAL_MAX_CHARS = 2000


@step_log("step_1_validate_and_get_data")
def step_1_validate_and_get_data(state):
    # 从状态中获取chunks
    chunks = state.get("chunks")
    md_path = state.get("md_path")
    file_title = state.get("file_title")

    if not chunks:
        if (not md_path) or (not Path(md_path).is_file()):
            logger.error("chunks没有值,同时也没有读取到对应md_path,抛出异常!")
            raise ValueError("chunks没有值,同时也没有读取到对应md_path,抛出异常!")
        md_path_obj = Path(md_path)
        json_path_obj = md_path_obj.with_name(md_path_obj.stem + ".json")
        if not json_path_obj.is_file():
            logger.error("chunks没有值,同时也没有读取到对应json备份数据,抛出异常!")
            raise ValueError("chunks没有值,同时也没有读取到对应json备份数据,抛出异常!")

        chunks = json.loads(json_path_obj.read_text(encoding="utf-8"))
        state["chunks"] = chunks
        logger.warning("从备份文件中读取chunks")

    if not file_title:
        file_title = Path(md_path).stem
        state["file_title"] = file_title

    return chunks, file_title


@step_log("step_2_call_llm_return_item_name")
def step_2_call_llm_return_item_name(chunks, file_title):
    """调用大模型识别这篇文档讲的是什么产品"""
    # 获取模型对象
    llm_model = get_llm_client()
    # 准备提示词模版参数
    context: str = ""
    # 取前 K 个切片拼成上下文：标题 + 内容
    for chunk in chunks[:ITEM_NAME_CONTEXT_CHUNK_K]:
        context += f"标题: {chunk.get('parent_title')}, 内容: {chunk.get('content')} \n"
    # 如果拼接 context 长度超过了 2000 字符，截取
    context = context[:ITEM_NAME_CONTEXT_TOTAL_MAX_CHARS]

    # 拼接提示词
    prompt_text = load_prompt("item_name_recognition", file_title=file_title, context=context)

    # 封装 HumanMessage
    message = HumanMessage(content=prompt_text)

    # 封装调用链
    chain = llm_model | StrOutputParser()
    item_name = chain.invoke([message])

    # 识别失败 → 用文件名兜底
    if not item_name:
        item_name = file_title
        logger.warning(f"没有识别出item_name,使用file_title赋值:{item_name}")

    return item_name


@step_log("step_3_padding_item_name_to_chunks")
def step_3_padding_item_name_to_chunks(chunks, item_name):
    """把 item_name 回填到每个 chunk（就地修改）"""
    for chunk in chunks:
        chunk["item_name"] = item_name


@step_log("step_4_prepared_item_name_collection")
def step_4_prepared_item_name_collection():
    """在向量数据库 milvus 中提前创建集合"""
    milvus_client = get_milvus_client()

    has_collection = milvus_client.has_collection(collection_name=milvus_config.item_name_collection)
    if has_collection:
        logger.warning(f"集合{milvus_config.item_name_collection}已经存在，不需要创建")
        return

    logger.info(f"集合{milvus_config.item_name_collection}不存在，开始创建集合")
    schema = milvus_client.create_schema(
        auto_id=True,          # 主键由 milvus 自动生成
        enable_dynamic_field=True,
    )
    schema.add_field(field_name="pk", datatype=DataType.INT64, is_primary=True)
    schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=512)
    schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=512)
    schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024)
    schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)

    index_params = milvus_client.prepare_index_params()
    # 稠密向量索引：HNSW + COSINE
    index_params.add_index(
        field_name="dense_vector",
        index_type="HNSW",
        index_name="dense_vector_index",
        metric_type="COSINE",
        params={"M": 64, "efConstruction": 100}
    )
    # 稀疏向量索引：倒排索引 + IP（内积）
    index_params.add_index(
        field_name="sparse_vector",
        index_type="SPARSE_INVERTED_INDEX",
        index_name="sparse_vector_index",
        metric_type="IP",
        params={"inverted_index_algo": "DAAT_MAXSCORE"},
    )

    milvus_client.create_collection(
        collection_name=milvus_config.item_name_collection,
        schema=schema,
        index_params=index_params,
    )
    logger.info(f"集合{milvus_config.item_name_collection}创建成功~~~")


@step_log("step_5_insert_item_name_data")
def step_5_insert_item_name_data(item_name, file_title):
    """把 item_name 向量化后写入 kb_item_names 集合（先删同 file_title 的旧数据）"""
    # 给 item_name 生成稠密+稀疏向量
    # result: {"dense": [[1024], ...], "sparse": [{}, ...]}
    result = generate_embeddings([item_name])
    dense_vector = result.get("dense")[0]
    sparse_vector = result.get("sparse")[0]

    milvus_client = get_milvus_client()

    # 先删除：同一个 file_title 的旧数据（幂等）
    milvus_client.delete(
        collection_name=milvus_config.item_name_collection,
        # 注意：字符串要用引号，等值比较用 ==
        filter=f"file_title=='{file_title}'"
    )
    logger.info(f"从集合{milvus_config.item_name_collection}中删除数据成功")

    # 再插入
    milvus_client.insert(
        collection_name=milvus_config.item_name_collection,
        data={
            "file_title": file_title,
            "item_name": item_name,
            "dense_vector": dense_vector,
            "sparse_vector": sparse_vector,
        }
    )
    logger.info(f"向集合{milvus_config.item_name_collection}中插入数据成功")


@node_log("node_item_name_recognition")
def node_item_name_recognition(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 主体识别 (node_item_name_recognition)
    """
    # 1. 登记运行中
    add_running_task(state.get("task_id"), "node_item_name_recognition")
    # 2. 取数据并校验
    chunks, file_title = step_1_validate_and_get_data(state)
    # 3. 调用模型识别 item_name
    item_name: str = step_2_call_llm_return_item_name(chunks, file_title)
    # 4. 回填数据：给每个 chunk 加 item_name
    step_3_padding_item_name_to_chunks(chunks, item_name)
    # 5. 提前在 milvus 中创建集合
    step_4_prepared_item_name_collection()
    # 6. 向集合插入数据
    step_5_insert_item_name_data(item_name, file_title)
    # 7. 更新状态
    state["item_name"] = item_name
    # state["chunks"] = chunks    # 不用写回：chunks 是同一个 list，被就地改过了
    # 8. 登记完成
    add_done_task(state.get("task_id"), "node_item_name_recognition")
    return state


if __name__ == "__main__":
    # 测试：chunks 为空 → 从 _new.json 读（step_1 的兜底逻辑）
    from utils.path_util import PROJECT_ROOT

    md_path = str(PROJECT_ROOT / "output" / "hak180产品安全手册" / "hak180产品安全手册_new.md")

    mock_state = ImportGraphState({
        "task_id": "test_task_123456",
        "file_title": "hak180产品安全手册",
        "md_path": md_path,
    })

    result_state = node_item_name_recognition(mock_state)
    logger.info(f"item_name = {result_state.get('item_name')}")

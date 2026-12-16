import base64
import os
import re
from mimetypes import guess_type
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from minio.deleteobjects import DeleteObject

from common.config.lm_config import lm_config
from common.config.minio_config import minio_config
from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState
from utils.clients.minio_utils import get_minio_client
from utils.lm.lm_utils import get_llm_client
from utils.load_prompt import load_prompt
from utils.task_utils import add_running_task, add_done_task

# MinIO支持的图片格式集合（小写后缀，统一匹配标准）
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}


def is_supported_image(filename: str) -> bool:
    """
    判断文件是否为MinIO支持的图片格式（后缀不区分大小写）
    :param filename: 文件名（含后缀）
    :return: 支持返回True，否则False
    """
    return os.path.splitext(filename)[1].lower() in IMAGE_EXTENSIONS


@step_log("step_1_validate_and_get_data")
def step_1_validate_and_get_data(state):
    """读取 md 内容、定位 images 目录。返回 (md_content, md_path_obj, images_dir_obj)。"""
    md_path = state.get("md_path")

    if not md_path:
        logger.error("在状态中没有找到md_path，业务终止~")
        raise ValueError("在状态中没有找到md_path，业务终止~")

    md_path_obj = Path(md_path)

    if not md_path_obj.is_file():
        logger.error(f"{md_path}不存在或者不是一个文件，业务终止~")
        raise FileNotFoundError(f"{md_path}不存在或者不是一个文件，业务终止~")

    md_content = md_path_obj.read_text(encoding="utf-8")
    state["md_content"] = md_content

    md_images_dir_obj = md_path_obj.parent / "images"

    return md_content, md_path_obj, md_images_dir_obj


@step_log("step_2_scan_images")
def step_2_scan_images(md_content, md_images_dir_obj):
    """
    获取图片信息
    :param md_content:            md文档内容
    :param md_images_dir_obj:     md图片所在目录
    :return:                      [(图片名,图片路径,(上文,下文)),(图片名,图片路径,(上文,下文))...]
    """
    image_info_list: list[tuple[str, str, tuple[str, str]]] = []

    for image_file_obj_path in md_images_dir_obj.iterdir():
        image_name = image_file_obj_path.name
        image_path = str(image_file_obj_path)
        if not is_supported_image(image_name):
            logger.warning(f"跳过非图片文件：{image_name}")
            continue

        # 在 md 里找这个图片的引用：![...](...image_name...)
        rep = re.compile(r"!\[.*?\]\(.*?" + re.escape(image_name) + r".*?\)")
        search_match = rep.search(md_content)

        if not search_match:
            logger.warning(f"{image_name}没有被md_content引用引用,跳过,直接下一次!!")
            continue

        start = search_match.start()
        end = search_match.end()

        # 截取上下文各 100 字符（给视觉模型做参考）
        pre_content = md_content[max(0, start - 100):start]
        post_content = md_content[end: min(len(md_content), end + 100)]
        logger.debug(f"{image_name}在md_content被引用,位置:{start}:{end},上文:{pre_content} , 下文:{post_content}")

        image_info_list.append((image_name, image_path, (pre_content, post_content)))

    logger.info(f"所有图片的上下文信息已经识别完毕,数量为:{len(image_info_list)}")
    return image_info_list


@step_log("step_3_image_summary")
def step_3_image_summary(image_info_list, root_folder):
    """
    调用视觉模型，获取图片的摘要信息
    :return:     {图片名:当前图片摘要}
    """
    image_summary_dict: dict[str, str] = {}

    # 创建视觉模型客户端
    vl_model = get_llm_client(model=lm_config.vl_model)

    for image_name, image_path, image_content in image_info_list:
        # 1) 加载提示词（把文件名和上下文填进去）
        prompt_text = load_prompt("image_summary", root_folder=root_folder, image_content=image_content)

        # 2) HumanMessage 传图片不能传字节，要先转 base64 字符串
        image_path_obj = Path(image_path)
        image_data = base64.b64encode(image_path_obj.read_bytes()).decode("utf-8")

        # 3) 构造多模态消息：文字 + 图片
        message = HumanMessage(
            content=[
                {"type": "text", "text": prompt_text},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{guess_type(image_name)[0]};base64,{image_data}"},
                },
            ]
        )

        # 4) 调用链：模型 → 输出解析器（拿到字符串）
        chain = vl_model | StrOutputParser()
        image_summary = chain.invoke([message])

        image_summary_dict[image_name] = image_summary
        logger.debug(f"完成:{image_name}的视觉识别,对应的含义:{image_summary}")

    return image_summary_dict


@step_log("step_4_upload_images_get_url")
def step_4_upload_images_get_url(image_info_list, stem):
    """
    将本地图片上传到minio服务器上，并获取网络地址
    :return:     {图片名: 当前图片服务器上的网络地址}
    """
    image_url_dict: dict[str, str] = {}

    minio_client = get_minio_client()

    # 列出该文件之前上传过的图片，先删掉（幂等：重复导入不会堆旧图）
    objects = minio_client.list_objects(
        bucket_name=minio_config.bucket_name,
        # 注意：前缀不能以 / 开始
        prefix=f"{minio_config.minio_img_dir[1:]}/{stem}/",
        recursive=True,
    )

    delete_obj_list = [DeleteObject(obj.object_name) for obj in objects]
    errors = minio_client.remove_objects(
        bucket_name=minio_config.bucket_name,
        delete_object_list=delete_obj_list,
    )
    # remove_objects 是生成器，必须循环才会真正执行删除
    for error in errors:
        logger.error("删除失败", error)

    # 上传当前图片
    for image_name, image_path, _ in image_info_list:
        try:
            minio_client.fput_object(
                bucket_name=minio_config.bucket_name,
                object_name=minio_config.minio_img_dir + "/" + stem + "/" + image_name,
                file_path=image_path,
                content_type=guess_type(image_name)[0],
            )
            url = f"http://{minio_config.endpoint}/{minio_config.bucket_name}{minio_config.minio_img_dir}/{stem}/{image_name}"
            image_url_dict[image_name] = url
        except Exception as e:
            logger.warning(f"{image_name}上传失败,跳过,继续下一张图片传递!!")

    return image_url_dict


@step_log("step_5_md_content_image_replace")
def step_5_md_content_image_replace(md_content, image_summary_dict, image_url_dict):
    """
    将图片的摘要以及网络地址  替换到md文件中
    :return:                        md_content_new
    """
    for image_name, image_summary in image_summary_dict.items():
        image_url = image_url_dict.get(image_name)

        rep = re.compile(r"\!\[.*?\]\(.*?" + re.escape(image_name) + r".*?\)")
        # 注意：如果替换的内容中有 \1 这样的字符会被当作正则反向引用；
        # 用 lambda 可以避免这个问题。
        md_content = rep.sub(lambda _: f"![{image_summary}]({image_url})", md_content)
        logger.debug(f"已经完成:{image_name}图片的替换")

    return md_content


@step_log("step_6_backup_new_md_content")
def step_6_backup_new_md_content(md_content_new, md_path_obj):
    """
    替换内容的磁盘持久化处理
    :return:                 持久化到磁盘的路径
    """
    # with_name 只是生成一个新的路径对象
    md_path_new_obj: Path = md_path_obj.with_name(md_path_obj.stem + "_new.md")

    # 写出新的 md
    md_path_new_obj.write_text(md_content_new, encoding="utf-8")
    logger.info(f"已经将新的md_content内容备份到:{str(md_path_new_obj)}")
    return str(md_path_new_obj)


@node_log("node_md_img")
def node_md_img(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 图片处理 (node_md_img)
    """
    # 1. 登记运行中
    add_running_task(state.get("task_id"), "node_md_img")
    # 2. 从状态中获取数据并校验
    md_content, md_path_obj, md_images_dir_obj = step_1_validate_and_get_data(state)

    # 如果 md 里没有图片 → 直接结束
    if (not md_images_dir_obj.is_dir()) or len(list(md_images_dir_obj.iterdir())) == 0:
        logger.info(f"{md_path_obj}对应的md,没有图片内容,无需后续处理,直接跳出!!")
        add_done_task(state.get("task_id"), "node_md_img")
        return state

    # 3. 扫描图片、截上下文
    image_info_list = step_2_scan_images(md_content, md_images_dir_obj)

    # 4. 调视觉模型拿摘要
    image_summary_dict = step_3_image_summary(image_info_list, md_path_obj.stem)

    # 5. 上传图片到 MinIO 拿 URL
    image_url_dict = step_4_upload_images_get_url(image_info_list, md_path_obj.stem)

    # 6. 把摘要 + URL 替换进 md
    md_content_new = step_5_md_content_image_replace(md_content, image_summary_dict, image_url_dict)

    # 7. 写出新的 md 文件
    md_path_obj_new = step_6_backup_new_md_content(md_content_new, md_path_obj)

    # 8. 更新状态
    state["md_path"] = md_path_obj_new
    state["md_content"] = md_content_new

    # 9. 登记完成
    add_done_task(state.get("task_id"), "node_md_img")
    return state


if __name__ == "__main__":
    """本地测试入口：单独运行该文件时，执行MD图片处理全流程测试"""
    from utils.path_util import PROJECT_ROOT
    logger.info(f"本地测试 - 项目根目录：{PROJECT_ROOT}")

    test_md_name = os.path.join(r"output\hak180产品安全手册", "hak180产品安全手册.md")
    test_md_path = os.path.join(PROJECT_ROOT, test_md_name)

    if not os.path.exists(test_md_path):
        logger.error(f"本地测试 - 测试文件不存在：{test_md_path}")
    else:
        test_state = {
            "md_path": test_md_path,
            "task_id": "test_task_123456",
            "md_content": ""
        }
        logger.info("开始本地测试 - MD图片处理全流程")
        result_state = node_md_img(test_state)
        logger.info(f"本地测试完成 - 处理结果状态：{result_state}")

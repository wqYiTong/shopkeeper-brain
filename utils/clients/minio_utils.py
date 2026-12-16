import json

# 导入MinIO官方Python SDK核心类（用于MinIO对象存储的客户端操作）
from minio import Minio

# 导入项目内部配置与日志工具
from common.config.minio_config import minio_config
from common.logging.logger import logger

# 全局MinIO客户端实例（单例模式，避免重复创建连接，提升性能）
_minio_client = None


def _create_minio_client():
    client = Minio(
        minio_config.endpoint,
        access_key=minio_config.access_key,
        secret_key=minio_config.secret_key,
        secure=minio_config.minio_secure,  # https True  http False
    )
    return client


def _create_minio_bucket(client: Minio):
    """确保存储桶存在；不存在就创建并设置公开读权限。"""
    if not client.bucket_exists(minio_config.bucket_name):
        client.make_bucket(minio_config.bucket_name)
        policy = {
            "Version": "2012-10-17",
            "Statement": [
                {
                    "Effect": "Allow",
                    "Principal": {"AWS": "*"},
                    "Action": "s3:GetObject",
                    "Resource": f"arn:aws:s3:::{minio_config.bucket_name}/*",
                },
            ],
        }
        client.set_bucket_policy(minio_config.bucket_name, json.dumps(policy))
    else:
        logger.info(f"{minio_config.bucket_name}已经存在,无需再次创建!")


def get_minio_client():
    """获取单例 MinIO 客户端（第一次调用时创建连接和桶）。"""
    global _minio_client
    if not _minio_client:
        client = _create_minio_client()
        _create_minio_bucket(client)
        _minio_client = client
    return _minio_client

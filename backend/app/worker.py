"""Celery application stub. Task implementations land in M1."""

from celery import Celery

from .config import get_settings

settings = get_settings()

celery_app = Celery(
    "douyin_analysis",
    broker=settings.redis_url,
    backend=settings.redis_url,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="Asia/Shanghai",
    enable_utc=True,
)

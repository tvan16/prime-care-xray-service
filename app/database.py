"""Lazy database access: quick analysis works without storage configuration."""
from functools import lru_cache
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker
from fastapi import HTTPException
from app.config import get_settings

Base = declarative_base()

@lru_cache()
def session_factory():
    url = get_settings().xray_database_url
    if not url:
        raise HTTPException(503, "Chưa cấu hình XRAY_DATABASE_URL")
    engine = create_engine(url, pool_pre_ping=True)
    return sessionmaker(bind=engine, expire_on_commit=False)

def initialize():
    # Lấy metadata từ chính model: khi chạy `python -m app.database`, file này là module __main__,
    # khác với app.database mà models.py import, nên Base ở đây không chứa bảng nào.
    from app.models import XrayImage
    XrayImage.metadata.create_all(session_factory().kw['bind'])

if __name__ == '__main__':
    initialize()

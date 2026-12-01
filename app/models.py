from datetime import datetime, timezone
from sqlalchemy import Column, String, BigInteger, Integer, Date, DateTime, JSON, Text
from app.database import Base

def utcnow():
    return datetime.now(timezone.utc)

class XrayImage(Base):
    __tablename__ = 'xray_images'
    id = Column(String(36), primary_key=True)
    appointment_id = Column(BigInteger, nullable=False, index=True)
    save_request_id = Column(String(36), nullable=False, unique=True)
    request_hash = Column(String(64), nullable=False)
    storage_path = Column(String(255), nullable=False)
    captured_date = Column(Date, nullable=False)
    model = Column(String(40), nullable=False)
    image_width = Column(Integer, nullable=False)
    image_height = Column(Integer, nullable=False)
    score_threshold = Column(JSON, nullable=False)
    annotations = Column(JSON, nullable=False)
    doctor_note = Column(Text, nullable=False, default='')
    version = Column(Integer, nullable=False, default=1)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)

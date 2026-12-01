"""Bind an analysis to its file without persisting image or result."""
import hashlib
import jwt
from fastapi import HTTPException
from app.config import get_settings

def sign_analysis(data, model, width, height, threshold, user):
    return jwt.encode({'purpose': 'xray-analysis', 'sha256': hashlib.sha256(data).hexdigest(),
                       'model': model, 'width': width, 'height': height, 'threshold': threshold,
                       'actor': user.user_id}, get_settings().jwt_secret_key, algorithm='HS512')

def verify_analysis(token, data, user):
    try:
        payload = jwt.decode(token, get_settings().jwt_secret_key, algorithms=['HS512'])
        if (payload.get('purpose') != 'xray-analysis' or payload.get('actor') != user.user_id
                or payload.get('sha256') != hashlib.sha256(data).hexdigest()):
            raise ValueError()
        return payload
    except (jwt.PyJWTError, ValueError):
        raise HTTPException(400, 'Ảnh không khớp lần phân tích; vui lòng phân tích lại')

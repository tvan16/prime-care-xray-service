"""Kiểm tra ảnh phim do frontend tự tải lên Supabase (bucket công khai, khóa publishable).

Backend không giữ khóa Supabase nào. Trước khi lưu hồ sơ, nó chỉ:
  1. chấp nhận link ảnh công khai trong đúng bucket phim X-quang của Supabase (chặn link tới máy khác);
  2. tải ảnh về và so mã băm với ảnh đã phân tích, để không gắn kết quả AI vào một ảnh khác.
"""
import hashlib
from urllib.parse import urlparse

import httpx
from fastapi import HTTPException

from app.config import get_settings


def check_public_url(url):
    """Trả về URL nếu đúng dạng https://<dự án>.supabase.co/storage/v1/object/public/<bucket>/<thư mục x-ray>/..., ngược lại báo lỗi."""
    s = get_settings()
    try:
        parsed = urlparse(url)
    except ValueError:
        parsed = None
    expected_host = urlparse(s.supabase_url).hostname if s.supabase_url else None
    host_ok = parsed is not None and parsed.hostname is not None and (
        parsed.hostname == expected_host if expected_host else parsed.hostname.endswith('.supabase.co'))
    folder = s.supabase_xray_folder.strip('/')
    prefix = '/storage/v1/object/public/' + s.supabase_xray_bucket + '/' + (folder + '/' if folder else '')
    if (parsed is None or parsed.scheme != 'https' or not host_ok or not parsed.path.startswith(prefix)
            or len(parsed.path) <= len(prefix) or '..' in parsed.path or parsed.query or parsed.fragment
            or len(url) > 255):
        raise HTTPException(422, 'Link ảnh phim không hợp lệ; ảnh phải nằm trong ' + s.supabase_xray_bucket + '/' + folder)
    return url


def verify_public_image(url, data):
    """Tải ảnh từ link công khai và so với ảnh đã phân tích (cùng mã băm SHA-256)."""
    check_public_url(url)
    limit = int(get_settings().max_upload_mb * 1024 * 1024)
    digest = hashlib.sha256()
    size = 0
    try:
        with httpx.stream('GET', url, timeout=30, follow_redirects=False) as response:
            response.raise_for_status()
            for chunk in response.iter_bytes():
                size += len(chunk)
                if size > limit:
                    raise HTTPException(400, 'Ảnh trên Supabase vượt dung lượng cho phép')
                digest.update(chunk)
    except httpx.HTTPError:
        raise HTTPException(503, 'Chưa đọc được ảnh vừa tải lên Supabase; vui lòng thử lưu lại')
    if digest.hexdigest() != hashlib.sha256(data).hexdigest():
        raise HTTPException(400, 'Ảnh trên Supabase không khớp với ảnh đã phân tích; vui lòng tải lại phim')

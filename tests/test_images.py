import json
from uuid import uuid4
import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, select, func
from sqlalchemy.orm import sessionmaker
from app import image_routes, clinic_client
from app.database import Base
from app.models import XrayImage
from tests.conftest import auth, png_bytes

IMAGE_URL = 'https://abcd.supabase.co/storage/v1/object/public/dental-assets/x-ray/appointments/123/film.png'

@pytest.fixture
def film_store(tmp_path, monkeypatch):
    engine = create_engine('sqlite:///' + str(tmp_path / 'films.db'), connect_args={'check_same_thread': False})
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    monkeypatch.setattr(image_routes, 'session_factory', lambda: factory)
    state = {'status': 'EXAMINING', 'doctor': 1, 'uploads': []}
    def detail(appointment_id, authorization):
        return {'appointment': {'id': appointment_id, 'patientId': 45, 'status': state['status']},
                'session': {'doctorId': state['doctor'], 'examDate': '2026-11-30'}}
    monkeypatch.setattr(clinic_client, 'get_appointment_detail', detail)
    monkeypatch.setattr(image_routes, 'get_patient_xray_appointments', lambda p, a:
        [{'appointmentId': 123, 'doctorId': state['doctor'], 'doctorName': 'BS A', 'examDate': '2026-11-30'}] if p == 45 else [])
    # Ảnh do frontend tự tải lên Supabase; backend chỉ kiểm tra link + so mã băm (giả lập ở đây)
    monkeypatch.setattr(image_routes, 'verify_public_image', lambda url, data: state['uploads'].append(url))
    state['factory'] = factory
    yield state
    engine.dispose()

@pytest.fixture
def draft(client):
    data = png_bytes()
    result = client.post('/xray/analyze', headers=auth(), files={'file': ('film.png', data, 'image/png')}).json()['result']
    boxes = [{'id': 'ai-' + str(i), 'class_id': d['class_id'], 'bbox_xyxy': d['bbox_xyxy'],
              'score': d['score'], 'source': 'ai', 'excluded': False} for i, d in enumerate(result['detections'])]
    return data, {'appointmentId': '123', 'capturedDate': '2026-11-30', 'saveRequestId': str(uuid4()),
                  'analysisReceipt': result['analysis_receipt'], 'annotations': json.dumps(boxes), 'doctorNote': 'Ghi chú cuối',
                  'imageUrl': IMAGE_URL}

def save(client, draft):
    data, fields = draft
    return client.post('/xray/images', headers=auth(), data=fields, files={'file': ('film.png', data, 'image/png')})

def count_rows(state):
    with state['factory']() as db:
        return db.scalar(select(func.count()).select_from(XrayImage))

def test_analysis_does_not_save(client, film_store, draft):
    assert count_rows(film_store) == 0
    assert not film_store['uploads']

def test_save_retry_and_read_after_completed(client, film_store, draft):
    first = save(client, draft)
    assert first.status_code == 200, first.text
    image_id = first.json()['result']['id']
    film_store['status'] = 'COMPLETED'
    second = save(client, draft)
    assert second.status_code == 200
    assert second.json()['result']['id'] == image_id
    assert count_rows(film_store) == 1 and len(film_store['uploads']) == 1
    detail = client.get('/xray/patients/45/images/' + image_id, headers=auth()).json()['result']
    assert detail['canEdit'] and len(detail['annotations']) == 2 and detail['doctorNote'] == 'Ghi chú cuối'
    assert detail['imageUrl'] == IMAGE_URL
    assert client.get('/xray/patients/99/images/' + image_id, headers=auth()).status_code == 404
    assert len(client.get('/xray/patients/45/images', headers=auth()).json()['result']) == 1

@pytest.mark.parametrize('status', ['CONFIRMED', 'COMPLETED', 'CANCELLED', 'EXPIRED', 'PENDING_PAYMENT'])
def test_new_save_only_examining(client, film_store, draft, status):
    film_store['status'] = status
    assert save(client, draft).status_code == 409
    assert not film_store['uploads'] and count_rows(film_store) == 0

def test_wrong_doctor_cannot_save(client, film_store, draft):
    film_store['doctor'] = 2
    assert save(client, draft).status_code == 403
    assert not film_store['uploads']

def test_exam_date_and_image_must_match(client, film_store, draft):
    draft[1]['capturedDate'] = '2026-12-01'
    assert save(client, draft).status_code == 422
    draft[1]['capturedDate'] = '2026-11-30'
    assert save(client, (png_bytes(1000, 600), draft[1])).status_code == 400
    assert not film_store['uploads']

def test_update_completed_owner_only_and_version_conflict(client, film_store, draft):
    image_id = save(client, draft).json()['result']['id']
    film_store['status'] = 'COMPLETED'
    boxes = json.loads(draft[1]['annotations'])
    boxes[0]['excluded'] = True
    boxes.append({'id': 'manual', 'class_id': 1, 'bbox_xyxy': [10,20,60,80], 'source': 'doctor', 'score': None, 'excluded': False})
    body = {'version': 1, 'annotations': boxes, 'doctorNote': 'Đã sửa'}
    response = client.patch('/xray/images/' + image_id, headers=auth(), json=body)
    assert response.status_code == 200, response.text
    assert response.json()['result']['version'] == 2
    assert response.json()['result']['counts'][1] == 1
    assert len(film_store['uploads']) == 1
    assert client.patch('/xray/images/' + image_id, headers=auth(), json=body).status_code == 409
    film_store['doctor'] = 2
    assert client.patch('/xray/images/' + image_id, headers=auth(), json={**body, 'version': 2}).status_code == 403
    detail = client.get('/xray/patients/45/images/' + image_id, headers=auth()).json()['result']
    assert not detail['canEdit'] and detail['doctorNote'] == 'Đã sửa'

def test_image_check_failure_saves_nothing_and_retry_works(client, film_store, draft, monkeypatch):
    def fail(url, data):
        film_store['uploads'].append(url)
        raise HTTPException(503, 'supabase unavailable')
    monkeypatch.setattr(image_routes, 'verify_public_image', fail)
    assert save(client, draft).status_code == 503
    assert count_rows(film_store) == 0
    monkeypatch.setattr(image_routes, 'verify_public_image', lambda u, d: film_store['uploads'].append(u))
    assert save(client, draft).status_code == 200
    assert film_store['uploads'][0] == film_store['uploads'][1]
    assert count_rows(film_store) == 1

def test_clinic_unavailable_stops_save(client, film_store, draft, monkeypatch):
    def fail(*args, **kwargs):
        raise HTTPException(503, 'clinic unavailable')
    monkeypatch.setattr(clinic_client, 'get_appointment_detail', fail)
    assert save(client, draft).status_code == 503
    assert not film_store['uploads']

def test_invalid_boxes_and_reused_request_are_rejected(client, film_store, draft):
    boxes = json.loads(draft[1]['annotations'])
    boxes[0]['bbox_xyxy'] = [-1,0,10,10]
    valid = draft[1]['annotations']
    draft[1]['annotations'] = json.dumps(boxes)
    assert save(client, draft).status_code == 422
    draft[1]['annotations'] = valid
    assert save(client, draft).status_code == 200
    draft[1]['doctorNote'] = 'Khác'
    assert save(client, draft).status_code == 409

def test_database_commit_failure_after_upload_can_retry(client, film_store, draft, monkeypatch):
    from sqlalchemy.exc import OperationalError
    from sqlalchemy.orm import Session
    actual_commit = Session.commit
    attempts = []
    def fail_once(db):
        attempts.append(True)
        if len(attempts) == 1:
            raise OperationalError('commit', {}, Exception('disconnected'))
        return actual_commit(db)
    monkeypatch.setattr(Session, 'commit', fail_once)
    assert save(client, draft).status_code == 503
    assert count_rows(film_store) == 0
    assert save(client, draft).status_code == 200
    assert count_rows(film_store) == 1
    assert film_store['uploads'] == [IMAGE_URL, IMAGE_URL]  # thử lại dùng đúng link ảnh cũ

@pytest.mark.parametrize('role', ['PATIENT', 'USER'])
def test_patients_cannot_read_history(client, film_store, role):
    assert client.get('/xray/patients/45/images', headers=auth(role)).status_code == 403


def test_admin_reads_history_but_cannot_change(client, film_store, draft):
    image_id = save(client, draft).json()['result']['id']
    # Token admin trong test có id=1, trùng mã bác sĩ phụ trách: vẫn không được sửa vì không phải DOCTOR
    listed = client.get('/xray/patients/45/images', headers=auth('ADMIN'))
    assert listed.status_code == 200 and len(listed.json()['result']) == 1
    detail = client.get('/xray/patients/45/images/' + image_id, headers=auth('ADMIN')).json()['result']
    assert detail['doctorNote'] == 'Ghi chú cuối' and detail['imageUrl'] == IMAGE_URL and detail['canEdit'] is False
    body = {'version': 1, 'annotations': json.loads(draft[1]['annotations']), 'doctorNote': 'Admin sửa'}
    assert client.patch('/xray/images/' + image_id, headers=auth('ADMIN'), json=body).status_code == 403
    data, fields = draft
    fields = {**fields, 'saveRequestId': str(uuid4())}
    assert client.post('/xray/images', headers=auth('ADMIN'), data=fields, files={'file': ('film.png', data, 'image/png')}).status_code == 403
    assert client.post('/xray/analyze', headers=auth('ADMIN'), files={'file': ('film.png', data, 'image/png')}).status_code == 403

def test_numeric_doctor_claim_matches_clinic():
    from app.auth import decode_token
    from tests.conftest import make_token, TEST_SECRET
    user = decode_token(make_token(), TEST_SECRET)
    assert user.user_id == 'u-1' and user.numeric_id == 1


# ---------- Kiểm tra link ảnh frontend gửi lên ----------

import hashlib
from contextlib import contextmanager
import httpx
from app import storage


@pytest.mark.parametrize('url', [
    'http://abcd.supabase.co/storage/v1/object/public/dental-assets/x-ray/a.png',      # không phải https
    'https://evil.example.com/storage/v1/object/public/dental-assets/x-ray/a.png',     # không phải Supabase
    'https://abcd.supabase.co/storage/v1/object/public/dental-assets/avatars/a.png',   # ngoài thư mục x-ray
    'https://abcd.supabase.co/storage/v1/object/public/other-bucket/x-ray/a.png',      # sai bucket
    'https://abcd.supabase.co/storage/v1/object/sign/dental-assets/x-ray/a.png',       # không phải link công khai
    'https://abcd.supabase.co/storage/v1/object/public/dental-assets/x-ray/',          # thiếu tên file
    'https://abcd.supabase.co/storage/v1/object/public/dental-assets/x-ray/../avatars/a.png',
    'https://abcd.supabase.co/storage/v1/object/public/dental-assets/x-ray/a.png?download=1',
])
def test_reject_bad_image_urls(url):
    with pytest.raises(HTTPException) as e:
        storage.check_public_url(url)
    assert e.value.status_code == 422


def test_configured_project_only(monkeypatch):
    from app.config import get_settings
    monkeypatch.setattr(get_settings(), 'supabase_url', 'https://mine.supabase.co')
    assert storage.check_public_url('https://mine.supabase.co/storage/v1/object/public/dental-assets/x-ray/a.png')
    with pytest.raises(HTTPException):
        storage.check_public_url('https://other.supabase.co/storage/v1/object/public/dental-assets/x-ray/a.png')


def _fake_stream(body, status=200):
    @contextmanager
    def stream(method, url, **kwargs):
        request = httpx.Request(method, url)
        response = httpx.Response(status, request=request, content=body)
        yield response
    return stream


def test_downloaded_image_must_match_analyzed_bytes(monkeypatch):
    data = png_bytes()
    monkeypatch.setattr(storage.httpx, 'stream', _fake_stream(data))
    storage.verify_public_image(IMAGE_URL, data)  # khớp: không lỗi
    monkeypatch.setattr(storage.httpx, 'stream', _fake_stream(png_bytes(1000, 600)))
    with pytest.raises(HTTPException) as e:
        storage.verify_public_image(IMAGE_URL, data)
    assert e.value.status_code == 400


def test_missing_object_is_retryable(monkeypatch):
    monkeypatch.setattr(storage.httpx, 'stream', _fake_stream(b'', status=404))
    with pytest.raises(HTTPException) as e:
        storage.verify_public_image(IMAGE_URL, png_bytes())
    assert e.value.status_code == 503

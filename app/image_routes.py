import hashlib
import json
import math
from datetime import date
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, UploadFile
from pydantic import ValidationError
from sqlalchemy import select, update
from sqlalchemy.exc import SQLAlchemyError, IntegrityError

from app.auth import CurrentUser, require_doctor, require_doctor_or_admin
from app.analysis_receipt import verify_analysis
from app.clinic_client import require_owner, get_patient_xray_appointments
from app.config import get_settings
from app.database import session_factory
from app.models import XrayImage, utcnow
from app.schemas import Annotation, UpdateImageRequest
from app.storage import verify_public_image

router = APIRouter(prefix='/xray')

def db_session():
    db = None
    try:
        db = session_factory()()
        yield db
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, 'Yêu cầu đang được lưu; hãy thử lại với cùng mã yêu cầu')
    except SQLAlchemyError:
        if db is not None:
            db.rollback()
        raise HTTPException(503, 'Chưa xác nhận được kết quả lưu; vui lòng thử lại')
    finally:
        if db is not None:
            db.close()

def validate_annotations(items, width, height):
    if len({a.id for a in items}) != len(items):
        raise HTTPException(422, 'ID khung bị trùng')
    for a in items:
        x1, y1, x2, y2 = a.bbox_xyxy
        if not all(math.isfinite(v) for v in a.bbox_xyxy) or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise HTTPException(422, 'Khung tổn thương phải nằm trong ảnh và có diện tích dương')
        if a.source == 'doctor' and a.score is not None:
            raise HTTPException(422, 'Vùng bác sĩ bổ sung không có điểm tin cậy AI')
    return [a.model_dump() for a in items]

def serialize(row, context=None, user=None, detail=False):
    context = context or {}
    result = {'id': row.id, 'appointmentId': row.appointment_id,
              'capturedDate': row.captured_date.isoformat(), 'model': row.model,
              'doctorNote': row.doctor_note, 'version': row.version,
              'createdAt': row.created_at.isoformat(), 'updatedAt': row.updated_at.isoformat(),
              'imageUrl': row.storage_path,  # link công khai, dùng làm ảnh nhỏ trên thẻ phim
              'doctorName': context.get('doctorName'), 'doctorId': context.get('doctorId'),
              'canEdit': user is not None and user.role in get_settings().allowed_roles and user.numeric_id is not None and str(context.get('doctorId')) == str(user.numeric_id),
              'counts': [sum(1 for a in row.annotations if a['class_id'] == cid and not a['excluded']) for cid in range(9)]}
    if detail:
        # storage_path chứa link công khai do frontend tải lên bucket x-ray
        result.update({'imageUrl': row.storage_path, 'annotations': row.annotations,
                       'imageWidth': row.image_width, 'imageHeight': row.image_height,
                       'scoreThreshold': row.score_threshold})
    return result

@router.post('/images')
def save_image(file: UploadFile = File(...), appointmentId: int = Form(...),
               capturedDate: date = Form(...), saveRequestId: UUID = Form(...),
               analysisReceipt: str = Form(...), annotations: str = Form(...), imageUrl: str = Form(...),
               doctorNote: str = Form(default=''), authorization: str = Header(...),
               user: CurrentUser = Depends(require_doctor), db=Depends(db_session)):
    if appointmentId <= 0 or len(doctorNote) > 10000 or len(annotations) > 1000000:
        raise HTTPException(422, 'Dữ liệu lưu không hợp lệ')
    data = file.file.read(int(get_settings().max_upload_mb * 1024 * 1024) + 1)
    if not data or len(data) > get_settings().max_upload_mb * 1024 * 1024:
        raise HTTPException(413, 'Ảnh rỗng hoặc vượt dung lượng cho phép')
    receipt = verify_analysis(analysisReceipt, data, user)
    try:
        raw = json.loads(annotations)
        if not isinstance(raw, list) or len(raw) > 1000:
            raise ValueError()
        boxes = validate_annotations([Annotation.model_validate(a) for a in raw], receipt['width'], receipt['height'])
    except (ValidationError, ValueError, TypeError):
        raise HTTPException(422, 'Dữ liệu khung không hợp lệ')
    fingerprint = hashlib.sha256(json.dumps([appointmentId, capturedDate.isoformat(), receipt['sha256'],
                                           receipt['model'], boxes, doctorNote], sort_keys=True).encode()).hexdigest()
    existing = db.scalar(select(XrayImage).where(XrayImage.save_request_id == str(saveRequestId)))
    detail = require_owner(appointmentId, user, authorization, creating=existing is None)
    if str(detail['session'].get('examDate')) != capturedDate.isoformat():
        raise HTTPException(422, 'Ngày chụp phải bằng ngày khám')
    if existing:
        if existing.appointment_id != appointmentId or existing.request_hash != fingerprint:
            raise HTTPException(409, 'Mã lưu đã dùng cho nội dung khác; mở lại phim đã lưu trước khi chỉnh sửa')
        return {'code': 1000, 'result': serialize(existing)}
    # Frontend đã tự tải ảnh lên bucket x-ray. Chỉ nhận link đúng bucket và đúng ảnh đã phân tích
    # (analysis receipt gắn với mã băm của file), trước khi ghi bất cứ thứ gì vào database.
    verify_public_image(imageUrl, data)
    row = XrayImage(id=str(uuid4()), appointment_id=appointmentId, save_request_id=str(saveRequestId),
                    request_hash=fingerprint, storage_path=imageUrl, captured_date=capturedDate,
                    model=receipt['model'], image_width=receipt['width'], image_height=receipt['height'],
                    score_threshold=receipt['threshold'], annotations=boxes, doctor_note=doctorNote)
    db.add(row)
    db.commit()  # save_request_id là UNIQUE: hai lần lưu trùng đồng thời thì lần sau bị chặn (409)
    return {'code': 1000, 'result': serialize(row)}

@router.patch('/images/{image_id}')
def update_image(image_id: UUID, body: UpdateImageRequest, authorization: str = Header(...),
                 user: CurrentUser = Depends(require_doctor), db=Depends(db_session)):
    row = db.get(XrayImage, str(image_id))
    if row is None:
        raise HTTPException(404, 'Không tìm thấy phim')
    require_owner(row.appointment_id, user, authorization)
    boxes = validate_annotations(body.annotations, row.image_width, row.image_height)
    changed = db.execute(update(XrayImage).where(XrayImage.id == str(image_id), XrayImage.version == body.version)
                         .values(annotations=boxes, doctor_note=body.doctorNote,
                                 version=body.version + 1, updated_at=utcnow()))
    if changed.rowcount != 1:
        raise HTTPException(409, 'Phim đã thay đổi ở cửa sổ khác; mở lại trước khi cập nhật')
    db.commit()
    db.expire_all()
    return {'code': 1000, 'result': serialize(db.get(XrayImage, str(image_id)))}

def patient_context(patient_id, authorization):
    if patient_id <= 0:
        raise HTTPException(422, 'ID bệnh nhân không hợp lệ')
    return {a['appointmentId']: a for a in get_patient_xray_appointments(patient_id, authorization)}

@router.get('/patients/{patient_id}/images')
def list_patient_images(patient_id: int, authorization: str = Header(...),
                        user: CurrentUser = Depends(require_doctor_or_admin), db=Depends(db_session)):
    contexts = patient_context(patient_id, authorization)
    if not contexts:
        return {'code': 1000, 'result': []}
    rows = db.scalars(select(XrayImage).where(XrayImage.appointment_id.in_(list(contexts)))
                      .order_by(XrayImage.captured_date.desc(), XrayImage.created_at.desc())).all()
    return {'code': 1000, 'result': [serialize(r, contexts[r.appointment_id], user) for r in rows]}

@router.get('/patients/{patient_id}/images/{image_id}')
def get_image_detail(patient_id: int, image_id: UUID, authorization: str = Header(...),
                     user: CurrentUser = Depends(require_doctor_or_admin), db=Depends(db_session)):
    contexts = patient_context(patient_id, authorization)
    row = db.get(XrayImage, str(image_id))
    if row is None or row.appointment_id not in contexts:
        raise HTTPException(404, 'Không tìm thấy phim của bệnh nhân này')
    return {'code': 1000, 'result': serialize(row, contexts[row.appointment_id], user, detail=True)}

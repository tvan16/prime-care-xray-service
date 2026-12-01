import httpx
from fastapi import HTTPException
from app.config import get_settings

def clinic_get(path, authorization):
    try:
        response = httpx.get(get_settings().clinic_base_url.rstrip('/') + path,
                             headers={'Authorization': authorization}, timeout=15)
    except httpx.RequestError:
        raise HTTPException(503, 'Không kết nối được clinic-service; chưa thể xác nhận quyền')
    if response.status_code in (401, 403, 404):
        raise HTTPException(response.status_code, 'Không có quyền hoặc không tìm thấy lịch khám')
    if response.status_code != 200:
        raise HTTPException(503, 'Clinic-service chưa sẵn sàng')
    try:
        return response.json()['result']
    except (ValueError, KeyError):
        raise HTTPException(503, 'Phản hồi clinic-service không hợp lệ')

def get_appointment_detail(appointment_id, authorization):
    return clinic_get('/clinic/appointments/' + str(appointment_id), authorization)

def get_patient_xray_appointments(patient_id, authorization):
    return clinic_get('/clinic/patients/' + str(patient_id) + '/xray-appointments', authorization)

def require_owner(appointment_id, user, authorization, creating=False):
    detail = get_appointment_detail(appointment_id, authorization)
    appointment, session = detail['appointment'], detail['session']
    if user.numeric_id is None or str(session.get('doctorId')) != str(user.numeric_id):
        raise HTTPException(403, 'Chỉ bác sĩ phụ trách được lưu hoặc chỉnh sửa phim')
    if creating and appointment.get('status') != 'EXAMINING':
        raise HTTPException(409, 'Chỉ được lưu phim mới khi lịch khám đang khám')
    return detail

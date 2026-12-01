# PrimeCare X-ray Service

Phát hiện tổn thương trên phim X-quang răng toàn cảnh (9 lớp). Chỉ tài khoản **bác sĩ** được dùng.
FastAPI, cổng **9005**, đăng ký Eureka tên `xray-service`, gateway chuyển `/xray/**` tới đây.

## Chạy bằng Docker (khuyên dùng)

Không cần cài Python, PyTorch hay mmcv: tất cả nằm trong image. Chỉ cần Docker Desktop và driver NVIDIA.

1. **Trọng số** (không có trong git): tải `v4_lite.pth` và `v3_fast.pth`, chép vào
   `oralxrays9_detector/weights/`.
2. **Cấu hình:** chép `.env.example` thành `.env`.
3. **Thêm vào file docker compose** của dự án, trong mục `services:`. Ví dụ khi tất cả service cùng chạy
   trong Docker (đổi `service-registry` cho đúng tên service Eureka trong file của bạn):

   ```yaml
     xray-service:
       build: ./prime-care-xray-service
       container_name: datn-xray-service
       restart: unless-stopped
       ports:
         - "9005:9005"
       env_file:
         - path: ./prime-care-xray-service/.env
           required: false
       environment:
         EUREKA_URL: http://service-registry:8761/eureka/
         EUREKA_INSTANCE_HOST: xray-service
       volumes:
         - ./prime-care-xray-service/oralxrays9_detector/weights:/app/oralxrays9_detector/weights:ro
       deploy:
         resources:
           reservations:
             devices:
               - driver: nvidia
                 count: 1
                 capabilities: [gpu]
   ```

   Nếu các service Java chạy trên máy thật (không trong Docker): đặt
   `EUREKA_URL: http://host.docker.internal:8761/eureka/`, `EUREKA_INSTANCE_HOST: host.docker.internal`
   và thêm `extra_hosts: ["host.docker.internal:host-gateway"]`.

   **Máy không có GPU NVIDIA:** bỏ khối `deploy`, thêm vào `environment` hai dòng
   `DEVICE: cpu` và `MODELS: '["v3_fast"]'` (khoảng 1,5 giây/ảnh).
4. **Chạy:** `docker compose up -d --build xray-service`. Lần build đầu tải khoảng 2 GB.
   Xem log: `docker logs -f datn-xray-service`, phải có `Đã nạp v4_lite trên cuda:0`.

Gateway cần route `/xray/**` → `lb://xray-service` (đã có trong repo api-gateway).

## Cài đặt không dùng Docker (Linux hoặc WSL2, có GPU NVIDIA)

Trên Windows bật Smart App Control, PyTorch bị chặn nên phải chạy trong WSL2: dùng `run-wsl.sh`.

1. **Trọng số mô hình** (không có trong git vì mỗi file ~250 MB): chép `v4_lite.pth` và `v3_fast.pth` vào
   `oralxrays9_detector/weights/`.
2. **Môi trường** (bắt buộc Python 3.8):

   ```
   conda create -n primecare-xray python=3.8 -y
   conda activate primecare-xray
   pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
   pip install mmcv-full==1.7.0 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.11/index.html
   pip install -r requirements.txt
   ```

   - Không chạy `pip install mmdet`: service dùng bản mmdet đi kèm trong `oralxrays9_detector/`.
   - Nếu pip bắt đầu "Building wheel for mmcv-full" và chạy rất lâu, là sai phiên bản torch hoặc Python.
   - Máy không có GPU: thay `cu113` bằng `cpu` ở hai lệnh đầu và đặt `DEVICE=cpu` trong `.env`.
3. **Cấu hình:** chép `.env.example` thành `.env`. `JWT_SECRET_KEY` phải giống user-service.

## Kiểm tra mô hình

```
cd oralxrays9_detector
python infer.py samples/026330.jpg --model v4_lite
python infer.py samples/026330.jpg --model v3_fast
```

Đúng khi mỗi lệnh ra `"num_detections": 6`: 1 `Decay` (score ~0.87, bbox ~[620, 568, 695, 653]),
4 `Wisdom Tooth`, 1 `Porcelain Crown`.

## Chạy

```
conda activate primecare-xray
python -m app.main
```

Log phải có `Đã nạp v4_lite trên cuda:0` và `Đã nạp v3_fast trên cuda:0`.
Kiểm tra: `http://localhost:9005/xray/health` (mỗi mô hình `"loaded": true`).

## API (qua gateway, cần token của bác sĩ)

| Phương thức | Đường dẫn | Mô tả |
|---|---|---|
| GET | `/xray/models` | Danh sách mô hình, mô hình và ngưỡng mặc định |
| POST | `/xray/analyze` | multipart: `file` (JPG/PNG ≤ 10 MB), `model` (`v4_lite`/`v3_fast`, tùy chọn), `score_thr` (tùy chọn, mặc định 0.3) |
| GET | `/xray/health` | Trạng thái nạp mô hình, GPU hay CPU |

Token không phải của bác sĩ: 403. Ảnh không được lưu lại.

## Test

Không cần GPU hay PyTorch (dùng mô hình giả):

```
python -m pytest -q
```

## Lưu phim theo lịch khám

Phân tích nhanh vẫn không ghi database hoặc Supabase. Trong hồ sơ lịch khám, khi bác sĩ bấm Lưu: frontend tự tải ảnh lên thư mục x-ray của bucket công khai dental-assets (khóa publishable, giống ảnh đại diện và PDF), rồi gửi link ảnh cho backend. Backend kiểm tra bác sĩ phụ trách và trạng thái EXAMINING, chỉ nhận link trong đúng dental-assets/x-ray, tải ảnh về so mã băm với ảnh đã phân tích, rồi mới ghi kết quả bác sĩ đã chốt. Backend không giữ khóa Supabase nào. Ngày chụp phải bằng ngày khám. Bác sĩ phụ trách có thể sửa khung/nhận xét sau khi hoàn thành khám; bác sĩ khác chỉ xem. So sánh chỉ đọc.

### Cấu hình và khởi tạo

1. Tạo database PostgreSQL riêng tên xray_service (không dùng database của clinic-service).
2. Trên Supabase: dùng bucket công khai dental-assets sẵn có (đã cho frontend tải lên); phim nằm trong thư mục x-ray, không cần tạo trước. Trong .env của xray-service đặt XRAY_DATABASE_URL, CLINIC_BASE_URL; SUPABASE_XRAY_BUCKET=dental-assets, SUPABASE_XRAY_FOLDER=x-ray và SUPABASE_URL tùy chọn. Frontend dùng VITE_SUPABASE_URL, VITE_SUPABASE_ANON_KEY, VITE_SUPABASE_BUCKET sẵn có.
3. Cài requirements.txt vào môi trường Python của service. Chạy python -m app.database một lần để tạo bảng, hoặc chạy migrations/001_xray_images.sql. Không cần database để phân tích nhanh.
4. CLINIC_BASE_URL là http://localhost:9003 khi chạy cùng host, http://clinic-service:9003 trong Docker Compose đầy đủ. Nếu chạy WSL NAT, dùng địa chỉ Windows host cho clinic-service và PostgreSQL.
5. Khởi động lại clinic-service và xray-service, build frontend. Không thay đổi user-service.

### API

- POST /xray/analyze: giữ nguyên, thêm analysis_receipt ký bởi server gắn với ảnh, mô hình, kích thước và ngưỡng. Không lưu.
- POST /xray/images: multipart file, imageUrl (link công khai trong dental-assets/x-ray do frontend đã tải lên), appointmentId, capturedDate, saveRequestId (UUID), analysisReceipt, annotations (JSON), doctorNote. Chỉ bác sĩ phụ trách khi EXAMINING.
- PATCH /xray/images/{id}: JSON annotations, doctorNote, version. Chỉ bác sĩ phụ trách, không yêu cầu EXAMINING. Version sai trả 409; cần mở lại phim trước khi cập nhật.
- GET /xray/patients/{patientId}/images: danh sách phim của bệnh nhân.
- GET /xray/patients/{patientId}/images/{id}: chi tiết, quyền canEdit và link ảnh công khai.
- Clinic cung cấp GET /clinic/patients/{patientId}/xray-appointments, chỉ role DOCTOR, chỉ dữ liệu ca khám rút gọn.

Mỗi annotation gồm id, class_id (0..8), bbox_xyxy (tọa độ ảnh gốc), source (ai/doctor), score (null cho bác sĩ), excluded. Khung excluded không tính vào số lượng nhưng được giữ để khôi phục. Chỉ lưu trạng thái mới nhất, không có bảng lịch sử hiệu chỉnh. Không lưu patientId/doctorId trong bảng phim.

### Lưu lại sau lỗi

Frontend tải ảnh lên Supabase một lần và giữ nguyên link cùng saveRequestId khi bác sĩ bấm lưu lại. Database đặt saveRequestId là duy nhất: nếu lần trước đã ghi xong nhưng mất phản hồi, lưu lại trả về phim cũ kể cả khi lịch khám đã hoàn thành. Ảnh đã tải lên mà lưu hồ sơ thất bại (sai quyền, mất mạng) sẽ còn trong bucket mà không có hồ sơ đi kèm.

**Lưu ý bảo mật:** bucket dental-assets công khai nên ai có link đều xem được ảnh, và ai có khóa publishable đều tải file vào bucket được (giống ảnh đại diện và PDF hiện nay). Backend chỉ bảo đảm hồ sơ phim gắn đúng lịch khám, đúng bác sĩ và đúng ảnh đã phân tích.

### Kiểm tra

Chạy python -m pytest -q trong môi trường có dependencies. Test sử dụng mô hình giả, database SQLite tạm và giả lập việc tải ảnh từ Supabase; không gửi dữ liệu y tế ra ngoài, không cần GPU.

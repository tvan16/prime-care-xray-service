-- Run against the separate xray_service PostgreSQL database.
CREATE TABLE IF NOT EXISTS xray_images (
    id VARCHAR(36) PRIMARY KEY,
    appointment_id BIGINT NOT NULL,
    save_request_id VARCHAR(36) NOT NULL UNIQUE,
    request_hash VARCHAR(64) NOT NULL,
    storage_path VARCHAR(255) NOT NULL,
    captured_date DATE NOT NULL,
    model VARCHAR(40) NOT NULL,
    image_width INTEGER NOT NULL,
    image_height INTEGER NOT NULL,
    score_threshold JSON NOT NULL,
    annotations JSON NOT NULL,
    doctor_note TEXT NOT NULL DEFAULT '',
    version INTEGER NOT NULL DEFAULT 1,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_xray_images_appointment_id ON xray_images(appointment_id);

-- 002_transcription_job.sql
-- M1 引入转写任务与说话人分离标签。幂等，可重复执行。

BEGIN;

CREATE TABLE IF NOT EXISTS transcription_job (
    id              BIGSERIAL PRIMARY KEY,
    audio_source_id BIGINT NOT NULL REFERENCES audio_source (id) ON DELETE CASCADE,
    user_id         BIGINT NOT NULL REFERENCES app_user (id) ON DELETE CASCADE,
    status          TEXT NOT NULL DEFAULT 'pending',
    attempts        INTEGER NOT NULL DEFAULT 0,
    last_error      TEXT,
    started_at      TIMESTAMPTZ,
    finished_at     TIMESTAMPTZ,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT transcription_job_status
        CHECK (status IN ('pending', 'running', 'done', 'failed')),
    CONSTRAINT transcription_job_attempts_nonneg CHECK (attempts >= 0)
);

-- 一个音频源同时只允许一个任务；重转写走重置而不是新建
CREATE UNIQUE INDEX IF NOT EXISTS transcription_job_source
    ON transcription_job (audio_source_id);

CREATE INDEX IF NOT EXISTS transcription_job_ready
    ON transcription_job (created_at)
    WHERE status = 'pending';

-- 说话人分离标签（如 spk1）。M1 只落标签，M2 由声纹匹配解析为 speaker_id 后清空
ALTER TABLE stt_text ADD COLUMN IF NOT EXISTS speaker_label TEXT;

CREATE INDEX IF NOT EXISTS stt_text_speaker_label
    ON stt_text (audio_source_id, speaker_label);

COMMIT;

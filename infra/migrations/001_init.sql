-- 001_init.sql
-- 逻辑模型见 docs/database/rdb.md；物理命名统一 snake_case。
-- 幂等：全部使用 IF NOT EXISTS，重复执行无副作用。

BEGIN;

CREATE TABLE IF NOT EXISTS app_user (
    id           BIGSERIAL PRIMARY KEY,
    external_id  TEXT UNIQUE,
    display_name TEXT NOT NULL,
    timezone     TEXT NOT NULL DEFAULT 'UTC',
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS audio_source (
    id                      BIGSERIAL PRIMARY KEY,
    user_id                 BIGINT NOT NULL REFERENCES app_user (id) ON DELETE CASCADE,
    path                    TEXT NOT NULL,
    metadata                JSONB NOT NULL DEFAULT '{}'::jsonb,
    absolute_start_datetime TIMESTAMPTZ NOT NULL,
    absolute_end_datetime   TIMESTAMPTZ NOT NULL,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT audio_source_time_order
        CHECK (absolute_end_datetime >= absolute_start_datetime)
);

CREATE INDEX IF NOT EXISTS audio_source_user_time
    ON audio_source (user_id, absolute_start_datetime);

CREATE TABLE IF NOT EXISTS speaker_print (
    id              BIGSERIAL PRIMARY KEY,
    user_id         BIGINT NOT NULL REFERENCES app_user (id) ON DELETE CASCADE,
    name            TEXT NOT NULL,
    voiceprint_ref  TEXT NOT NULL,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS speaker_print_user ON speaker_print (user_id);

CREATE TABLE IF NOT EXISTS stt_text (
    id                      BIGSERIAL PRIMARY KEY,
    user_id                 BIGINT NOT NULL REFERENCES app_user (id) ON DELETE CASCADE,
    audio_source_id         BIGINT NOT NULL REFERENCES audio_source (id) ON DELETE CASCADE,
    text                    TEXT NOT NULL,
    absolute_start_datetime TIMESTAMPTZ NOT NULL,
    absolute_end_datetime   TIMESTAMPTZ NOT NULL,
    audio_start_offset      BIGINT NOT NULL,
    audio_end_offset        BIGINT NOT NULL,
    speaker_id              BIGINT REFERENCES speaker_print (id) ON DELETE SET NULL,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT stt_text_time_order
        CHECK (absolute_end_datetime >= absolute_start_datetime),
    CONSTRAINT stt_text_offset_order
        CHECK (audio_end_offset >= audio_start_offset),
    CONSTRAINT stt_text_offset_nonneg
        CHECK (audio_start_offset >= 0),
    -- 转写重放的幂等键：同一音频同一起点的结果只保留一份
    CONSTRAINT stt_text_replay_key
        UNIQUE (audio_source_id, audio_start_offset)
);

CREATE INDEX IF NOT EXISTS stt_text_user_time
    ON stt_text (user_id, absolute_start_datetime);
CREATE INDEX IF NOT EXISTS stt_text_speaker ON stt_text (speaker_id);

-- Speaker-Print.Choices 落在关联表，保留引用完整性
CREATE TABLE IF NOT EXISTS speaker_sample (
    speaker_id  BIGINT NOT NULL REFERENCES speaker_print (id) ON DELETE CASCADE,
    stt_text_id BIGINT NOT NULL REFERENCES stt_text (id) ON DELETE CASCADE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (speaker_id, stt_text_id)
);

CREATE INDEX IF NOT EXISTS speaker_sample_text ON speaker_sample (stt_text_id);

CREATE TABLE IF NOT EXISTS terminology (
    id          BIGSERIAL PRIMARY KEY,
    user_id     BIGINT NOT NULL REFERENCES app_user (id) ON DELETE CASCADE,
    vocab       TEXT NOT NULL,
    description TEXT,
    CONSTRAINT terminology_user_vocab UNIQUE (user_id, vocab)
);

CREATE TABLE IF NOT EXISTS tag (
    id                BIGSERIAL PRIMARY KEY,
    user_id           BIGINT NOT NULL REFERENCES app_user (id) ON DELETE CASCADE,
    name              TEXT NOT NULL,
    description       TEXT,
    absolute_datetime TIMESTAMPTZ NOT NULL,
    audio_source_id   BIGINT REFERENCES audio_source (id) ON DELETE SET NULL,
    audio_offset      BIGINT
);

CREATE INDEX IF NOT EXISTS tag_user_name ON tag (user_id, name);

COMMIT;

-- 004_purge_task.sql
-- M3：跨三库删除无法用事务保证，改为任务化 + 重试 + 对账。
-- 真相源是 PostgreSQL，向量库与图库的清理是最终一致。

BEGIN;

CREATE TABLE IF NOT EXISTS purge_task (
    id          BIGSERIAL PRIMARY KEY,
    user_id     BIGINT NOT NULL REFERENCES app_user (id) ON DELETE CASCADE,
    target_type TEXT NOT NULL,
    target_id   BIGINT NOT NULL,  -- 目标已从主库删除，故不设外键
    status      TEXT NOT NULL DEFAULT 'pending',
    attempts    INTEGER NOT NULL DEFAULT 0,
    last_error  TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT purge_task_type
        CHECK (target_type IN ('audio_source', 'stt_text', 'speaker')),
    CONSTRAINT purge_task_status
        CHECK (status IN ('pending', 'running', 'done', 'failed')),
    CONSTRAINT purge_task_attempts_nonneg CHECK (attempts >= 0)
);

-- 同一目标只留一条待办，重复删除请求不放大任务量
CREATE UNIQUE INDEX IF NOT EXISTS purge_task_target
    ON purge_task (target_type, target_id);

CREATE INDEX IF NOT EXISTS purge_task_ready
    ON purge_task (created_at)
    WHERE status = 'pending';

COMMIT;

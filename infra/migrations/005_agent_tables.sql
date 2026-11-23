-- 005_agent_tables.sql
-- M6：会话持久化、写操作确认、异步任务（导出与总结）。幂等，可重复执行。

BEGIN;

CREATE TABLE IF NOT EXISTS chat_session (
    id             UUID PRIMARY KEY,
    user_id        BIGINT NOT NULL REFERENCES app_user (id) ON DELETE CASCADE,
    title          TEXT,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_active_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS chat_session_user
    ON chat_session (user_id, last_active_at DESC);

CREATE TABLE IF NOT EXISTS chat_message (
    id          BIGSERIAL PRIMARY KEY,
    session_id  UUID NOT NULL REFERENCES chat_session (id) ON DELETE CASCADE,
    role        TEXT NOT NULL,
    content     TEXT NOT NULL,
    -- 引用：[{transcriptId, absoluteTime, speaker}]，渲染层据此生成跳转
    citations   JSONB,
    tool_name   TEXT,
    token_count INTEGER,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT chat_message_role
        CHECK (role IN ('user', 'assistant', 'tool'))
);

CREATE INDEX IF NOT EXISTS chat_message_session
    ON chat_message (session_id, id);

-- 写操作必须先提议、后确认，未确认不落库
CREATE TABLE IF NOT EXISTS pending_action (
    id           UUID PRIMARY KEY,
    user_id      BIGINT NOT NULL REFERENCES app_user (id) ON DELETE CASCADE,
    session_id   UUID REFERENCES chat_session (id) ON DELETE CASCADE,
    action_type  TEXT NOT NULL,
    payload      JSONB NOT NULL,
    preview      TEXT NOT NULL,  -- 给用户看的可读描述，如「把 3 条录音里的说话人改为张三」
    status       TEXT NOT NULL DEFAULT 'pending',
    expires_at   TIMESTAMPTZ NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    resolved_at  TIMESTAMPTZ,
    CONSTRAINT pending_action_type
        CHECK (action_type IN ('rename_speaker', 'add_tag')),
    CONSTRAINT pending_action_status
        CHECK (status IN ('pending', 'confirmed', 'cancelled', 'expired', 'done', 'failed'))
);

CREATE INDEX IF NOT EXISTS pending_action_ready
    ON pending_action (expires_at)
    WHERE status = 'pending';

-- 导出与超长范围总结共用一张异步任务表
CREATE TABLE IF NOT EXISTS async_job (
    id             UUID PRIMARY KEY,
    user_id        BIGINT NOT NULL REFERENCES app_user (id) ON DELETE CASCADE,
    job_type       TEXT NOT NULL,
    payload        JSONB NOT NULL,   -- 查询条件：时间范围 / 标签 / 说话人
    status         TEXT NOT NULL DEFAULT 'pending',
    progress       INTEGER NOT NULL DEFAULT 0,
    result_path    TEXT,             -- 导出产物在对象存储中的键
    result_payload JSONB,            -- 总结结果
    error          TEXT,
    expires_at     TIMESTAMPTZ,      -- 产物过期时间，过期即删
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    started_at     TIMESTAMPTZ,
    finished_at    TIMESTAMPTZ,
    CONSTRAINT async_job_type
        CHECK (job_type IN ('export', 'summarize')),
    CONSTRAINT async_job_status
        CHECK (status IN ('pending', 'running', 'done', 'failed')),
    CONSTRAINT async_job_progress
        CHECK (progress BETWEEN 0 AND 100)
);

CREATE INDEX IF NOT EXISTS async_job_user
    ON async_job (user_id, created_at DESC);

CREATE INDEX IF NOT EXISTS async_job_ready
    ON async_job (created_at)
    WHERE status = 'pending';

COMMIT;

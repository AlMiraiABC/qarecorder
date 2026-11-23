-- 009_export_expiry.sql
-- 导出产物 7 天过期（M6）。原先只写 expires_at 而没有清理任务，
-- 含全量原始音频的 zip 实际上永久留存，与隐私约束冲突。
-- 清理 worker 需要一个能标记「已回收」的状态，以及按过期时间扫描的索引。

BEGIN;

ALTER TABLE async_job DROP CONSTRAINT IF EXISTS async_job_status;

ALTER TABLE async_job ADD CONSTRAINT async_job_status
    CHECK (status IN ('pending', 'running', 'done', 'failed', 'expired'));

CREATE INDEX IF NOT EXISTS idx_async_job_expiry
    ON async_job (expires_at)
    WHERE status = 'done' AND expires_at IS NOT NULL;

COMMIT;

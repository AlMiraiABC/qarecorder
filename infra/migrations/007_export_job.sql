-- 007_export_job.sql
-- 契约里的 AsyncJob 有 sizeBytes，建表时漏了这一列。产物大小在下载前就要能显示，
-- 不能靠客户端拉一次才知道。

BEGIN;

ALTER TABLE async_job ADD COLUMN IF NOT EXISTS size_bytes BIGINT
    CHECK (size_bytes IS NULL OR size_bytes >= 0);

COMMIT;

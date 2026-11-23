-- 006_audio_upload.sql
-- M1：音频源的上传状态与内容校验信息。

BEGIN;

-- pending：元数据已建、分片未传完
-- ready：分片合并完成且 sha256 校验通过，可进入转写
-- failed：校验失败或被放弃
ALTER TABLE audio_source
    ADD COLUMN IF NOT EXISTS status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'ready', 'failed'));

ALTER TABLE audio_source ADD COLUMN IF NOT EXISTS size_bytes BIGINT
    CHECK (size_bytes IS NULL OR size_bytes >= 0);

ALTER TABLE audio_source ADD COLUMN IF NOT EXISTS sha256 TEXT;

-- 创建时还没有文件，path 在 complete 后才确定
ALTER TABLE audio_source ALTER COLUMN path DROP NOT NULL;

-- 未完成的音频源是少数，局部索引让「待清理的残留上传」查询走索引
CREATE INDEX IF NOT EXISTS audio_source_incomplete
    ON audio_source (user_id, created_at)
    WHERE status <> 'ready';

COMMIT;

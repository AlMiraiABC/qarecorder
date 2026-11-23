-- 008_speaker_voiceprint.sql
-- 占位说话人（聚类出来的未命名人）在用户命名前还没有声纹，voiceprint_ref 必须允许为空。
-- 原表建成了 NOT NULL，等于假设「说话人一定有声纹」，与 003 的占位机制矛盾。

BEGIN;

ALTER TABLE speaker_print ALTER COLUMN voiceprint_ref DROP NOT NULL;

COMMIT;

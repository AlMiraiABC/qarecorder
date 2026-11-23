-- 003_speaker_placeholder.sql
-- M2：未匹配到人员库的说话人先占位建档，由用户重命名后转正。

BEGIN;

ALTER TABLE speaker_print
    ADD COLUMN IF NOT EXISTS is_placeholder BOOLEAN NOT NULL DEFAULT false;

CREATE INDEX IF NOT EXISTS speaker_print_placeholder
    ON speaker_print (user_id)
    WHERE is_placeholder;

COMMIT;

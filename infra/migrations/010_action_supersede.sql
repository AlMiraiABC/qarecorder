-- 010_action_supersede.sql
-- M6 要求「同一会话最多保留 1 个待确认操作，新提议顶替旧的」。
-- 区分「用户取消」与「被新提议顶替」对客户端有意义：
-- 前者是用户意图，后者只是时序，不该在界面上说成「你取消了」。
-- 因此新增独立状态，而不是复用 cancelled。

BEGIN;

ALTER TABLE pending_action DROP CONSTRAINT IF EXISTS pending_action_status;

ALTER TABLE pending_action ADD CONSTRAINT pending_action_status
    CHECK (status IN ('pending', 'confirmed', 'cancelled', 'superseded', 'expired', 'done', 'failed'));

COMMIT;

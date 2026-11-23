"""待确认动作的执行器。

模型的提议在这里被真正执行。之所以要有这一层而不是让路由直接改数据：

- 执行结果必须回写到 `pending_action.status`（done / failed），否则「用户点了确认但
  没生效」这种情况无从发现
- 每种动作的 payload 校验集中在一处，路由只负责状态机
- 将来加动作类型只需在这里注册，状态机不用改

第一版支持两种（与 `pending_action.action_type` 的 CHECK 一致）：
`rename_speaker`、`add_tag`。删除刻意不在其中——它不可逆，不该由模型发起。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from qarecorder.repositories import PendingAction


class ActionFailed(Exception):
    """动作已确认但执行不下去（目标不存在、参数不合法等）。"""


class ActionExecutor:
    def __init__(self, *, speakers: Any = None, tags: Any = None) -> None:
        self._speakers = speakers
        self._tags = tags

    async def execute(self, *, user_id: int, action: PendingAction) -> str:
        """返回给用户看的结果说明；失败抛 ActionFailed。"""
        if action.action_type == "rename_speaker":
            return await self._rename_speaker(user_id=user_id, payload=action.payload)
        if action.action_type == "add_tag":
            return await self._add_tag(user_id=user_id, payload=action.payload)
        raise ActionFailed(f"未知的动作类型：{action.action_type}")

    async def _rename_speaker(self, *, user_id: int, payload: dict[str, Any]) -> str:
        if self._speakers is None:
            raise ActionFailed("说话人仓储未配置")
        speaker_id = payload.get("speakerId")
        name = payload.get("name")
        if not isinstance(speaker_id, int) or not isinstance(name, str) or not name.strip():
            raise ActionFailed("payload 缺少 speakerId 或 name")

        speaker = await self._speakers.rename(
            user_id=user_id, speaker_id=speaker_id, name=name.strip()
        )
        if speaker is None:
            raise ActionFailed(f"说话人 {speaker_id} 不存在")
        return f"已把说话人 {speaker_id} 改名为「{speaker.name}」"

    async def _add_tag(self, *, user_id: int, payload: dict[str, Any]) -> str:
        if self._tags is None:
            raise ActionFailed("标签仓储未配置")
        name = payload.get("name")
        at = payload.get("absoluteDateTime")
        if not isinstance(name, str) or not name.strip() or not at:
            raise ActionFailed("payload 缺少 name 或 absoluteDateTime")

        try:
            when = datetime.fromisoformat(str(at).replace("Z", "+00:00"))
        except ValueError as exc:
            raise ActionFailed(f"absoluteDateTime 格式不合法：{at}") from exc

        tag = await self._tags.create(
            user_id=user_id,
            name=name.strip(),
            absolute_datetime=when,
            description=payload.get("description"),
            audio_source_id=payload.get("audioSourceId"),
            audio_offset=payload.get("audioOffset"),
        )
        return f"已创建标签「{tag.name}」（#{tag.id}）"

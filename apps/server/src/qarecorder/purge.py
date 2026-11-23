"""跨库清理 worker。

主库删除在 API 的事务里完成，这个 worker 负责把对象存储与向量库的残留清干净。

为什么 S3 key 能重构而不是存进任务：对象键是确定性的 `{user_id}/{audio_id}/audio`
（见 api/audio.py 的 `_audio_object_key`）。把 key 抄进任务反而多一份可能过期的副本。

失败重试 3 次后置 failed 并保留 `last_error`：残留必须可见，不能静默吞掉。
"""

from __future__ import annotations

import asyncio
from typing import Any

from qarecorder.repositories import PurgeTask, PurgeTaskRepo
from qarecorder.retrieval import VectorIndex
from qarecorder.storage import AudioStore, audio_object_key, waveform_cache_key


class PurgeWorker:
    def __init__(
        self,
        *,
        tasks: PurgeTaskRepo,
        store: AudioStore,
        index: VectorIndex | None = None,
        max_attempts: int = 3,
        logger: Any = None,
        graph_purge: Any = None,
    ) -> None:
        self.tasks = tasks
        self.store = store
        self.index = index
        self.max_attempts = max_attempts
        self.logger = logger
        # 图库清理暂未实现（无 Neo4j）；留出挂载点，不要假装已经清过
        self.graph_purge = graph_purge

    def _log(self, message: str, **fields: Any) -> None:
        if self.logger is not None:
            self.logger.info(message, **fields)

    async def run_once(self) -> bool:
        task = await self.tasks.claim_next()
        if task is None:
            return False

        try:
            await self._purge(task)
            await self.tasks.mark_done(task_id=task.id)
            self._log("purge done", task_id=task.id, target=f"{task.target_type}:{task.target_id}")
        except Exception as exc:
            status = await self.tasks.mark_retry(
                task_id=task.id,
                error=f"{type(exc).__name__}: {exc}",
                max_attempts=self.max_attempts,
            )
            self._log("purge failed", task_id=task.id, status=status, error=str(exc))
        return True

    async def drain(self, *, max_rounds: int = 1000) -> int:
        """把当前待办一次跑完，返回处理条数。测试与本地演示用。"""
        handled = 0
        for _ in range(max_rounds):
            if not await self.run_once():
                break
            handled += 1
        return handled

    async def run_forever(self, *, poll_interval: float = 2.0) -> None:
        while True:
            worked = await self.run_once()
            if not worked:
                await asyncio.sleep(poll_interval)

    async def _purge(self, task: PurgeTask) -> None:
        if task.target_type == "audio_source":
            key = audio_object_key(task.user_id, task.target_id)
            await self.store.delete_object(key=key)
            await self.store.delete_parts(audio_id=task.target_id)
            # 波形包络是另存的对象（见 api/audio.py 的 cache_key），
            # 不一起删就会留下一份能还原整段音频形状的残留
            await self.store.delete_object(key=waveform_cache_key(task.target_id))
            if self.graph_purge is not None:
                await self.graph_purge(task)
            return

        if task.target_type == "stt_text":
            if self.index is not None:
                self.index.delete(user_id=task.user_id, stt_ids=[task.target_id])
            if self.graph_purge is not None:
                await self.graph_purge(task)
            return

        raise ValueError(f"未知的清理目标类型：{task.target_type}")

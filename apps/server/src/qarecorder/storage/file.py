"""本地文件系统实现，用于无 Docker 的持久化开发环境。

为什么需要它：`InMemoryStore` 进程退出即丢，`moto` 虽能提供 S3 语义但 backend 只在
进程内，重启同样丢。要把「重启不丢音频」做实，只能真正落盘。

语义与 `InMemoryStore` / `S3Store` 保持一致：
- 分片按序号覆盖（重传无需先判断是否已成功）
- `assemble` 按序拼接并增量算 sha256，分片不连续时抛 ValueError
- `get_object_range` 是**闭区间**，与 HTTP Range 的语义对齐

键里带 `/`（如 `waveforms/1.json`、`1/exports/{uuid}.zip`），所以落盘时按目录展开。
键由服务端生成，但仍要防路径穿越：一个写错的键不该能把文件写到根目录之外。
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import tempfile
from pathlib import Path, PurePosixPath

from .base import AssembleResult, PartInfo

PART_DIR = "parts"
OBJECT_DIR = "objects"


class FileStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self._parts_root = self.root / PART_DIR
        self._objects_root = self.root / OBJECT_DIR
        self._parts_root.mkdir(parents=True, exist_ok=True)
        self._objects_root.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- 路径

    def _part_path(self, audio_id: int, number: int) -> Path:
        return self._parts_root / str(audio_id) / f"{number:06d}.part"

    def _object_path(self, key: str) -> Path:
        if not key:
            raise ValueError("对象键不能为空")
        pure = PurePosixPath(key)
        if pure.is_absolute() or ".." in pure.parts:
            raise ValueError(f"非法的对象键：{key}")
        target = (self._objects_root / pure).resolve()
        # 解析符号链接后仍须落在根目录内，否则拒绝
        if not target.is_relative_to(self._objects_root.resolve()):
            raise ValueError(f"对象键越出存储根目录：{key}")
        return target

    # ---------------------------------------------------------------- 写入

    @staticmethod
    def _atomic_write(path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".part")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            os.replace(tmp, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise

    # ---------------------------------------------------------------- 分片

    async def put_part(self, *, audio_id: int, number: int, data: bytes) -> PartInfo:
        path = self._part_path(audio_id, number)
        await asyncio.to_thread(self._atomic_write, path, data)
        return PartInfo(number=number, size=len(data), etag=hashlib.md5(data).hexdigest())

    async def list_parts(self, *, audio_id: int) -> list[PartInfo]:
        folder = self._parts_root / str(audio_id)
        if not folder.is_dir():
            return []

        def _scan() -> list[PartInfo]:
            out: list[PartInfo] = []
            for path in sorted(folder.glob("*.part")):
                try:
                    number = int(path.stem)
                except ValueError:
                    continue
                out.append(
                    PartInfo(
                        number=number,
                        size=path.stat().st_size,
                        # etag 用内容摘要，与内存实现一致
                        etag=hashlib.md5(path.read_bytes()).hexdigest(),
                    )
                )
            return out

        parts = await asyncio.to_thread(_scan)
        return sorted(parts, key=lambda p: p.number)

    async def delete_parts(self, *, audio_id: int) -> None:
        folder = self._parts_root / str(audio_id)

        def _remove() -> None:
            if not folder.is_dir():
                return
            for path in folder.glob("*"):
                with contextlib.suppress(OSError):
                    path.unlink()
            with contextlib.suppress(OSError):
                folder.rmdir()

        await asyncio.to_thread(_remove)

    # ---------------------------------------------------------------- 对象

    async def put_object(self, *, key: str, data: bytes) -> None:
        path = self._object_path(key)
        await asyncio.to_thread(self._atomic_write, path, data)

    async def get_object_bytes(self, *, key: str) -> bytes | None:
        path = self._object_path(key)
        if not path.is_file():
            return None
        return await asyncio.to_thread(path.read_bytes)

    async def get_object_range(self, *, key: str, start: int, end: int) -> bytes | None:
        if start > end or start < 0:
            return None
        path = self._object_path(key)
        if not path.is_file():
            return None

        def _read() -> bytes:
            with path.open("rb") as fh:
                fh.seek(start)
                # end 是闭区间，所以读 end - start + 1 字节
                return fh.read(end - start + 1)

        return await asyncio.to_thread(_read)

    async def delete_object(self, *, key: str) -> None:
        path = self._object_path(key)

        def _remove() -> None:
            with contextlib.suppress(FileNotFoundError):
                path.unlink()
            # 顺手清掉因此变空的父目录，避免对象越删目录越多
            parent = path.parent
            while parent != self._objects_root and parent.is_dir():
                try:
                    parent.rmdir()
                except OSError:
                    break  # 目录非空，说明还有别的对象在用
                parent = parent.parent

        await asyncio.to_thread(_remove)

    # ---------------------------------------------------------------- 合并

    async def assemble(self, *, audio_id: int, total_parts: int, key: str) -> AssembleResult:
        parts = await self.list_parts(audio_id=audio_id)
        numbers = [p.number for p in parts]
        if numbers != list(range(1, total_parts + 1)):
            raise ValueError(f"分片不连续：已有 {numbers}，期望 1..{total_parts}")

        target = self._object_path(key)

        def _assemble() -> AssembleResult:
            digest = hashlib.sha256()
            size = 0
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".assemble-", suffix=".part")
            try:
                with os.fdopen(fd, "wb") as out:
                    for part in parts:
                        with self._part_path(audio_id, part.number).open("rb") as src:
                            # 逐块读：大文件不整体载入内存
                            for chunk in iter(lambda: src.read(1024 * 1024), b""):
                                digest.update(chunk)
                                out.write(chunk)
                                size += len(chunk)
                    out.flush()
                os.replace(tmp, target)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(tmp)
                raise
            return AssembleResult(size=size, sha256=digest.hexdigest())

        return await asyncio.to_thread(_assemble)

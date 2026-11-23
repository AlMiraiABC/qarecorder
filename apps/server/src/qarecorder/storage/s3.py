"""S3 兼容实现（MinIO / AWS S3）。

boto3 是同步库，所有调用都丢到线程池，避免阻塞事件循环。
合并分片时写临时文件而不是全部读进内存：单个音频源可能到 GB 级。
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import tempfile
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from .base import AssembleResult, PartInfo

PARTS_PREFIX = "parts"


def _parts_prefix(audio_id: int) -> str:
    return f"{PARTS_PREFIX}/{audio_id}/"


def _part_key(audio_id: int, number: int) -> str:
    return f"{_parts_prefix(audio_id)}{number:06d}"


class S3Store:
    def __init__(
        self,
        *,
        endpoint: str,
        access_key: str,
        secret_key: str,
        bucket: str,
        region: str = "us-east-1",
    ) -> None:
        self.bucket = bucket
        self._client = boto3.client(
            "s3",
            endpoint_url=endpoint,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name=region,
            config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
        )

    async def ensure_bucket(self) -> None:
        def _ensure() -> None:
            existing = {b["Name"] for b in self._client.list_buckets().get("Buckets", [])}
            if self.bucket not in existing:
                self._client.create_bucket(Bucket=self.bucket)

        await asyncio.to_thread(_ensure)

    async def put_part(self, *, audio_id: int, number: int, data: bytes) -> PartInfo:
        key = _part_key(audio_id, number)

        def _put() -> str:
            self._client.put_object(Bucket=self.bucket, Key=key, Body=data)
            head: dict[str, Any] = self._client.head_object(Bucket=self.bucket, Key=key)
            return str(head.get("ETag", "")).strip('"')

        etag = await asyncio.to_thread(_put)
        return PartInfo(number=number, size=len(data), etag=etag)

    async def list_parts(self, *, audio_id: int) -> list[PartInfo]:
        prefix = _parts_prefix(audio_id)

        def _list() -> list[PartInfo]:
            out: list[PartInfo] = []
            paginator = self._client.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
                for item in page.get("Contents", []):
                    raw = item["Key"].rsplit("/", 1)[-1]
                    try:
                        number = int(raw)
                    except ValueError:
                        continue
                    out.append(
                        PartInfo(
                            number=number,
                            size=int(item["Size"]),
                            etag=str(item.get("ETag", "")).strip('"'),
                        )
                    )
            out.sort(key=lambda p: p.number)
            return out

        return await asyncio.to_thread(_list)

    async def delete_parts(self, *, audio_id: int) -> None:
        prefix = _parts_prefix(audio_id)

        def _delete() -> None:
            paginator = self._client.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
                keys = [{"Key": item["Key"]} for item in page.get("Contents", [])]
                if keys:
                    self._client.delete_objects(Bucket=self.bucket, Delete={"Objects": keys})

        await asyncio.to_thread(_delete)

    async def delete_object(self, *, key: str) -> None:
        await asyncio.to_thread(
            lambda: self._client.delete_object(Bucket=self.bucket, Key=key)
        )

    async def put_object(self, *, key: str, data: bytes) -> None:
        await asyncio.to_thread(
            lambda: self._client.put_object(Bucket=self.bucket, Key=key, Body=data)
        )

    async def get_object_bytes(self, *, key: str) -> bytes | None:
        """整对象读取。回放端点会在此基础上加 Range 支持。"""

        def _get() -> bytes | None:
            try:
                body = self._client.get_object(Bucket=self.bucket, Key=key)["Body"]
                return bytes(body.read())
            except ClientError as exc:
                code = exc.response.get("Error", {}).get("Code", "")
                if code in ("NoSuchKey", "404", "NotFound"):
                    return None
                raise

        return await asyncio.to_thread(_get)

    async def get_object_range(self, *, key: str, start: int, end: int) -> bytes | None:
        if start > end:
            return None

        def _get() -> bytes | None:
            try:
                body = self._client.get_object(
                    Bucket=self.bucket, Key=key, Range=f"bytes={start}-{end}"
                )["Body"]
                return bytes(body.read())
            except ClientError as exc:
                code = exc.response.get("Error", {}).get("Code", "")
                if code in ("NoSuchKey", "404", "NotFound", "InvalidRange"):
                    return None
                raise

        return await asyncio.to_thread(_get)

    async def assemble(self, *, audio_id: int, total_parts: int, key: str) -> AssembleResult:
        parts = await self.list_parts(audio_id=audio_id)
        numbers = [p.number for p in parts]
        if numbers != list(range(1, total_parts + 1)):
            raise ValueError(f"分片不连续：已有 {numbers}，期望 1..{total_parts}")

        def _assemble() -> AssembleResult:
            digest = hashlib.sha256()
            size = 0
            fd, tmp_path = tempfile.mkstemp(prefix=f"assemble-{audio_id}-", suffix=".bin")
            try:
                with os.fdopen(fd, "wb") as fh:
                    for part in parts:
                        body = self._client.get_object(
                            Bucket=self.bucket, Key=_part_key(audio_id, part.number)
                        )["Body"]
                        for chunk in body.iter_chunks(chunk_size=1024 * 1024):
                            if not chunk:
                                continue
                            digest.update(chunk)
                            fh.write(chunk)
                            size += len(chunk)
                    fh.flush()
                self._client.upload_file(tmp_path, self.bucket, key)
            finally:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_path)
            return AssembleResult(size=size, sha256=digest.hexdigest())

        return await asyncio.to_thread(_assemble)

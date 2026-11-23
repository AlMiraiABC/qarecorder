"""健康检查。

/healthz 汇总四个依赖的连通性。任一不可用时整体降级为 degraded，但**仍返回 200**：
监控看的是 dependencies 字段，而不是 HTTP 状态；把 503 留给真正的不可服务状态。
"""

from __future__ import annotations

import asyncio
from typing import Any

import asyncpg
from fastapi import APIRouter, Request

from .deps import CurrentUserDep

router = APIRouter(tags=["basic"])

DEPENDENCIES = ("postgres", "qdrant", "neo4j", "minio")


async def _check_postgres(settings: Any, timeout: float) -> None:
    conn = await asyncio.wait_for(
        asyncpg.connect(
            host=settings.pg_host,
            port=settings.pg_port,
            user=settings.pg_user,
            password=settings.pg_password,
            database=settings.pg_db,
        ),
        timeout=timeout,
    )
    try:
        await asyncio.wait_for(conn.fetchval("SELECT 1"), timeout=timeout)
    finally:
        await conn.close()


async def _check_http(url: str, timeout: float) -> None:
    import httpx

    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.get(url)
        response.raise_for_status()


async def _probe(name: str, settings: Any, timeout: float) -> str:
    try:
        if name == "postgres":
            await _check_postgres(settings, timeout)
        elif name == "qdrant":
            await _check_http(f"{settings.qdrant_url}/collections", timeout)
        elif name == "neo4j":
            await _check_http(f"{settings.neo4j_url}/", timeout)
        elif name == "minio":
            await _check_http(f"{settings.minio_url}/minio/health/live", timeout)
        else:  # pragma: no cover - 只有新增依赖时才会走到
            return "down"
        return "ok"
    except Exception:
        return "down"


@router.get("/healthz")
async def healthz(request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    timeout = settings.health_timeout_seconds

    results = await asyncio.gather(
        *(_probe(name, settings, timeout) for name in DEPENDENCIES)
    )
    dependencies: dict[str, str] = dict(zip(DEPENDENCIES, results, strict=True))

    status = "ok" if all(v == "ok" for v in dependencies.values()) else "degraded"
    return {"status": status, "dependencies": dependencies}


@router.get("/v1/me")
async def me(user: CurrentUserDep, request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    return {"id": user.user_id, "displayName": user.display_name, "timezone": settings.timezone}

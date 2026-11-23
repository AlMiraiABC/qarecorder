"""健康检查与基础端点。"""

from __future__ import annotations

from httpx import AsyncClient

PROBLEM = "application/problem+json"


async def test_healthz_reports_degraded_without_services(client: AsyncClient) -> None:
    response = await client.get("/healthz")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert set(body["dependencies"]) == {"postgres", "qdrant", "neo4j", "minio"}
    assert all(v == "down" for v in body["dependencies"].values())


async def test_healthz_does_not_require_auth(client: AsyncClient) -> None:
    assert (await client.get("/healthz")).status_code == 200


async def test_me_requires_bearer(client: AsyncClient) -> None:
    response = await client.get("/v1/me")

    assert response.status_code == 401
    assert response.headers["content-type"].startswith(PROBLEM)
    body = response.json()
    assert body["status"] == 401
    assert body["title"]
    assert "type" in body


async def test_me_rejects_wrong_token(client: AsyncClient) -> None:
    response = await client.get("/v1/me", headers={"Authorization": "Bearer nope"})
    assert response.status_code == 401


async def test_me_rejects_malformed_scheme(client: AsyncClient, auth_headers: dict[str, str]) -> None:
    response = await client.get("/v1/me", headers={"Authorization": "Basic abc"})
    assert response.status_code == 401


async def test_me_returns_user(client: AsyncClient, auth_headers: dict[str, str]) -> None:
    response = await client.get("/v1/me", headers=auth_headers)

    assert response.status_code == 200
    assert response.json() == {"id": 1, "displayName": "default", "timezone": "Asia/Shanghai"}


async def test_unknown_path_returns_problem_json(client: AsyncClient) -> None:
    response = await client.get("/v1/does-not-exist")

    assert response.status_code == 404
    assert response.headers["content-type"].startswith(PROBLEM)
    assert response.json()["status"] == 404

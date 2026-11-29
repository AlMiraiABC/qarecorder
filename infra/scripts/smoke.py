"""检查四服务、迁移状态、Qdrant 集合与数据库级联语义。"""

import json
import sys
from urllib.request import urlopen

import psycopg
from _common import MIGRATIONS, TIMEOUT, connect, env, load_config


def http_json(url: str):
    with urlopen(url, timeout=TIMEOUT) as response:
        return json.load(response)


def postgres_check() -> str:
    with connect(statement_timeout=TIMEOUT * 1000) as client:
        row = client.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_schema='public'"
        ).fetchone()
        assert row is not None
    return f"{row[0]} 张表"


def collection_check(url: str) -> str:
    data = http_json(f"{url}/collections")
    names = {item["name"] for item in data.get("result", {}).get("collections", [])}
    expected = {"stt-text", "terminology", "noun", "voiceprint"}
    missing = expected - names
    if missing:
        raise RuntimeError(
            f"缺少集合：{', '.join(sorted(missing))}，请运行 infra/scripts/init_qdrant.py"
        )
    return f"{len(names)} 个集合，预期集合均存在"


def neo4j_check(url: str) -> str:
    data = http_json(url + "/")
    version = data.get("neo4j_version")
    return f"v{version}" if version else "reachable"


def minio_check(url: str) -> str:
    health_url = env("S3_HEALTH_URL", f"{url}/minio/health/live")
    with urlopen(health_url, timeout=TIMEOUT):
        return "healthy"


def migration_check(client) -> str:
    applied = {row[0] for row in client.execute("SELECT version FROM schema_migration")}
    expected = {file.name for file in MIGRATIONS.glob("*.sql")}
    missing = expected - applied
    if not expected or missing:
        raise RuntimeError(
            f"迁移未全部应用：{', '.join(sorted(missing)) or '没有迁移文件'}；"
            "请运行 uv run --directory infra python scripts/migrate.py"
        )
    return f"已应用全部 {len(expected)} 份迁移"


def cascade_check(client) -> str:
    with client.transaction(force_rollback=True):
        user_id = client.execute(
            "INSERT INTO app_user (display_name) VALUES ('smoke-test') RETURNING id"
        ).fetchone()[0]
        audio_id = client.execute(
            """INSERT INTO audio_source
               (user_id, path, absolute_start_datetime, absolute_end_datetime)
               VALUES (%s, 'smoke.ogg', now(), now()) RETURNING id""",
            (user_id,),
        ).fetchone()[0]
        text_id = client.execute(
            """INSERT INTO stt_text
               (user_id, audio_source_id, text, absolute_start_datetime,
                absolute_end_datetime, audio_start_offset, audio_end_offset)
               VALUES (%s, %s, '冒烟测试', now(), now(), 0, 100) RETURNING id""",
            (user_id, audio_id),
        ).fetchone()[0]
        client.execute("DELETE FROM audio_source WHERE id = %s", (audio_id,))
        left = client.execute(
            "SELECT count(*) FROM stt_text WHERE id = %s", (text_id,)
        ).fetchone()[0]
        if left:
            raise RuntimeError("级联删除未生效")
    return "删除音频源后转写同步消失（测试数据已回滚）"


def main() -> int:
    load_config()
    failures = []

    def check(name, action):
        try:
            detail = action()
            print(f"  ok    {name} — {detail}")
        except (
            psycopg.Error,
            OSError,
            ValueError,
            RuntimeError,
            KeyError,
            TypeError,
        ) as exc:
            print(f"  fail  {name} — {exc}")
            failures.append(name)

    qdrant = env("QDRANT_URL", "http://localhost:6333").rstrip("/")
    neo4j = env("NEO4J_URL", "http://localhost:7474").rstrip("/")
    minio = env("MINIO_URL", "http://localhost:9000").rstrip("/")
    print("连通性与 Qdrant 集合")
    check("postgres", postgres_check)
    check("qdrant", lambda: collection_check(qdrant))
    check("neo4j", lambda: neo4j_check(neo4j))
    check("minio", lambda: minio_check(minio))
    if "postgres" in failures:
        print("\n跳过数据校验（PostgreSQL 不可用）")
    else:
        print("\n数据校验")

        def data_check(action):
            with connect(statement_timeout=TIMEOUT * 1000) as client:
                return action(client)

        check("migration", lambda: data_check(migration_check))
        check("cascade", lambda: data_check(cascade_check))
    if failures:
        print(f"冒烟检查失败：{', '.join(failures)}", file=sys.stderr)
        return 1
    print("冒烟检查通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""按序应用迁移，每份迁移与执行记录在同一事务中提交。"""

import re
import sys
from pathlib import Path

import psycopg
from _common import MIGRATIONS, connect, load_config


def strip_transaction(sql: str) -> str:
    # 迁移允许在 BEGIN 前放置文件说明，不能让内层 COMMIT 提前提交。
    sql = re.sub(
        r"\A((?:\s|--[^\n]*(?:\n|$)|/\*.*?\*/)*)BEGIN\s*;",
        r"\1",
        sql,
        count=1,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return re.sub(r"\bCOMMIT\s*;\s*\Z", "", sql, flags=re.IGNORECASE).strip()


def apply_migrations(client, directory: Path) -> int:
    files = sorted(directory.glob("*.sql"))
    if not files:
        print(f"没有找到迁移文件：{directory}", file=sys.stderr)
        return 1
    client.execute("""
        CREATE TABLE IF NOT EXISTS schema_migration (
            version TEXT PRIMARY KEY,
            applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """)
    applied = {row[0] for row in client.execute("SELECT version FROM schema_migration")}
    ran = 0
    for file in files:
        if file.name in applied:
            print(f"skip   {file.name}")
            continue
        try:
            with client.transaction():
                client.execute(strip_transaction(file.read_text(encoding="utf-8")))
                client.execute(
                    "INSERT INTO schema_migration (version) VALUES (%s)", (file.name,)
                )
        except (psycopg.Error, OSError, ValueError) as exc:
            print(f"fail   {file.name}\n       {exc}", file=sys.stderr)
            return 1
        print(f"apply  {file.name}")
        ran += 1
    print("数据库已是最新" if ran == 0 else f"已应用 {ran} 份迁移")
    return 0


def main() -> int:
    load_config()
    try:
        with connect() as client:
            return apply_migrations(client, MIGRATIONS)
    except (psycopg.Error, OSError, ValueError) as exc:
        print(f"迁移失败：{exc}", file=sys.stderr)
        print(
            "请先启动 infra/docker-compose.yml，或检查 .env 中的 PG_* 配置。",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

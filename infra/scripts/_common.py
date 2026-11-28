"""基础设施工具共用的配置与连接。"""

import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
MIGRATIONS = ROOT / "infra" / "migrations"
TIMEOUT = 5


def load_config() -> None:
    for candidate in (ROOT / ".env", ROOT / "infra" / ".env"):
        if candidate.is_file():
            load_dotenv(candidate, override=False)
            break


def env(key: str, fallback: str) -> str:
    return os.environ.get(key) or fallback


def connect(*, statement_timeout: int = 0) -> psycopg.Connection:
    return psycopg.connect(
        host=env("PG_HOST", "localhost"),
        port=int(env("PG_PORT", "5432")),
        user=env("PG_USER", "qarecorder"),
        password=env("PG_PASSWORD", "qarecorder"),
        dbname=env("PG_DB", "qarecorder"),
        connect_timeout=TIMEOUT,
        options=f"-c statement_timeout={statement_timeout}",
        autocommit=True,
    )

"""基础设施工具的隔离测试，不连接配置中的服务。"""

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import _common
import migrate
import smoke


class MigrationTests(unittest.TestCase):
    def test_comment_prefixed_transaction_is_removed(self):
        sql = "-- migration\n/* description */\nBEGIN;\nSELECT 1;\nCOMMIT;\n"
        self.assertEqual(
            migrate.strip_transaction(sql),
            "-- migration\n/* description */\n\nSELECT 1;",
        )

    def test_skip_applied_and_record_new_in_same_transaction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "001.sql").write_text("BEGIN; SELECT 1; COMMIT;", encoding="utf-8")
            (root / "002.sql").write_text("BEGIN; SELECT 2; COMMIT;", encoding="utf-8")
            client = MagicMock()
            client.execute.return_value = [("001.sql",)]
            self.assertEqual(migrate.apply_migrations(client, root), 0)
            calls = client.execute.call_args_list
            self.assertEqual(calls[2].args, ("SELECT 2;",))
            self.assertEqual(calls[3].args[1], ("002.sql",))
            client.transaction.return_value.__exit__.assert_called_once_with(
                None, None, None
            )

    def test_failed_record_rolls_back_and_stops(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "001.sql").write_text("BEGIN; SELECT 1; COMMIT;", encoding="utf-8")
            (root / "002.sql").write_text("SELECT 2;", encoding="utf-8")
            client = MagicMock()
            client.execute.side_effect = [None, [], None, OSError("record failed")]
            self.assertEqual(migrate.apply_migrations(client, root), 1)
            self.assertEqual(client.execute.call_count, 4)
            self.assertIs(
                client.transaction.return_value.__exit__.call_args.args[0], OSError
            )


class SmokeTests(unittest.TestCase):
    def test_s3_health_uses_override_or_legacy_minio_endpoint(self):
        for config, expected in (
            ({}, "http://storage:9000/minio/health/live"),
            ({"S3_HEALTH_URL": "http://rustfs:9000/health/ready"},
             "http://rustfs:9000/health/ready"),
        ):
            with (
                self.subTest(config=config),
                patch.dict(os.environ, config, clear=True),
                patch.object(smoke, "urlopen") as request,
            ):
                self.assertEqual(smoke.minio_check("http://storage:9000"), "healthy")
                request.assert_called_once_with(expected, timeout=smoke.TIMEOUT)

    def test_s3_health_failure_is_not_hidden(self):
        with (
            patch.dict(os.environ, {"S3_HEALTH_URL": "http://rustfs:9000/health/ready"}),
            patch.object(smoke, "urlopen", side_effect=OSError("not ready")),
            self.assertRaisesRegex(OSError, "not ready"),
        ):
            smoke.minio_check("http://storage:9000")

    def test_missing_migration_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "001.sql").touch()
            (root / "002.sql").touch()
            client = MagicMock()
            client.execute.return_value = [("001.sql",)]
            with (
                patch.object(smoke, "MIGRATIONS", root),
                self.assertRaisesRegex(RuntimeError, "002.sql"),
            ):
                smoke.migration_check(client)

    def test_cascade_always_rolls_back_even_on_failure(self):
        for remaining in (0, 1):
            with self.subTest(remaining=remaining):
                client = MagicMock()
                client.execute.return_value.fetchone.side_effect = [
                    (1,),
                    (2,),
                    (3,),
                    (remaining,),
                ]
                if remaining:
                    with self.assertRaisesRegex(RuntimeError, "级联"):
                        smoke.cascade_check(client)
                else:
                    smoke.cascade_check(client)
                client.transaction.assert_called_once_with(force_rollback=True)
                client.transaction.return_value.__exit__.assert_called_once()

    def test_unavailable_services_return_failure_and_skip_data(self):
        with (
            patch.object(smoke, "load_config"),
            patch.object(smoke, "connect", side_effect=OSError("down")),
            patch.object(smoke, "http_json", side_effect=OSError("down")),
            patch.object(smoke, "urlopen", side_effect=OSError("down")),
        ):
            self.assertEqual(smoke.main(), 1)

    def test_collection_missing_is_reported(self):
        with (
            patch.object(
                smoke, "http_json", return_value={"result": {"collections": []}}
            ),
            self.assertRaisesRegex(RuntimeError, "voiceprint"),
        ):
            smoke.collection_check("http://unused")


class ConfigTests(unittest.TestCase):
    def test_root_env_precedes_infra_without_overriding_process(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "infra").mkdir()
            (root / ".env").write_text(
                "PG_HOST=root-host\nPG_USER=root-user\n", encoding="utf-8"
            )
            (root / "infra" / ".env").write_text(
                "PG_HOST=infra-host\n", encoding="utf-8"
            )
            with (
                patch.object(_common, "ROOT", root),
                patch.dict(os.environ, {"PG_USER": "process-user"}, clear=True),
            ):
                _common.load_config()
                self.assertEqual(os.environ["PG_HOST"], "root-host")
                self.assertEqual(os.environ["PG_USER"], "process-user")
                (root / ".env").unlink()
                del os.environ["PG_HOST"]
                _common.load_config()
                self.assertEqual(os.environ["PG_HOST"], "infra-host")


if __name__ == "__main__":
    with contextlib.redirect_stdout(io.StringIO()):
        unittest.main()

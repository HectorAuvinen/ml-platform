import os
import subprocess
from pathlib import Path


def test_migration_roundtrip(tmp_path):
    env = dict(os.environ)
    env["AGENT_DATABASE_URL"] = f"sqlite:///{tmp_path}/migrations.db"
    env["AGENT_API_KEY"] = "migration-test-key-at-least-32-characters"
    root = Path(__file__).resolve().parents[1]
    for args in [("upgrade", "head"), ("check",), ("downgrade", "base")]:
        subprocess.run(["alembic", *args], cwd=root, env=env, check=True, capture_output=True)

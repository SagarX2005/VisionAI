import pytest

from visionflow import db


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    monkeypatch.setenv("VISIONFLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    db.reset_engine()
    yield
    db.reset_engine()

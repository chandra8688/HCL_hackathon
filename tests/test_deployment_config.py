"""Cloud deployment configuration, path resolution, and credential safety tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from backend.auth import _DEFAULT_DEV_SECRET, _get_secret
from backend.main import create_app, verify_deployment_artifacts
from database.db import init_db, query_all
from frontend.api_client import DEFAULT_API_BASE_URL, get_api_base_url
from src.config import load_config


def test_api_base_url_resolution(monkeypatch) -> None:
    monkeypatch.delenv("API_BASE_URL", raising=False)
    monkeypatch.delenv("COLDCHAIN_API_URL", raising=False)
    assert get_api_base_url() == DEFAULT_API_BASE_URL

    monkeypatch.setenv("COLDCHAIN_API_URL", "https://legacy.example.com/")
    assert get_api_base_url() == "https://legacy.example.com"

    monkeypatch.setenv("API_BASE_URL", "https://api.example.com/")
    assert get_api_base_url() == "https://api.example.com"


def test_production_credentials_not_defaulted(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("COLDCHAIN_ENV", "production")
    monkeypatch.delenv("COLDCHAIN_SECRET_KEY", raising=False)
    monkeypatch.delenv("DEMO_OPERATOR_PASSWORD", raising=False)
    monkeypatch.delenv("DEMO_SUPERVISOR_PASSWORD", raising=False)
    monkeypatch.delenv("DEMO_QUALITY_PASSWORD", raising=False)

    assert _get_secret().decode("utf-8") != _DEFAULT_DEV_SECRET

    db_file = tmp_path / "prod_empty.db"
    init_db(db_file)
    assert query_all("SELECT username FROM users", db_path=db_file) == []

    monkeypatch.setenv("DEMO_SUPERVISOR_PASSWORD", "StrongPass!2026")
    init_db(db_file)
    rows = query_all("SELECT username FROM users", db_path=db_file)
    assert [r["username"] for r in rows] == ["supervisor1"]


def test_deployment_artifacts_and_root_endpoint(tmp_path: Path) -> None:
    cfg = load_config()
    verify_deployment_artifacts(cfg)

    db_file = tmp_path / "cloud_boot.db"
    app = create_app(db_path=db_file, enable_scheduler=False)
    with TestClient(app) as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert root_resp.json()["health"] == "/health"

        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"


def test_backend_startup_does_not_import_training_libraries() -> None:
    cmd = [
        sys.executable,
        "-c",
        (
            "import sys, backend.main; "
            "bad = {'xgboost', 'lightgbm', 'catboost'} & set(sys.modules); "
            "assert not bad, f'Unexpected training imports: {bad}'"
        ),
    ]
    subprocess.check_call(cmd)

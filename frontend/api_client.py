"""Lightweight HTTP client connecting the Streamlit frontend to the FastAPI backend."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import requests


def get_api_base_url() -> str:
    return os.environ.get("COLDCHAIN_API_URL", "http://127.0.0.1:8000").rstrip("/")


class ApiError(RuntimeError):
    """Raised when the FastAPI backend returns an error status."""


def api_request(
    method: str,
    path: str,
    token: Optional[str] = None,
    params: Optional[Dict[str, Any]] = None,
    json_body: Optional[Dict[str, Any]] = None,
    timeout: float = 15.0,
) -> Any:
    url = f"{get_api_base_url()}{path}"
    headers: Dict[str, str] = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    resp = requests.request(method, url, headers=headers, params=params, json=json_body, timeout=timeout)
    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            detail = resp.text
        raise ApiError(f"HTTP {resp.status_code}: {detail}")
    return resp.json()

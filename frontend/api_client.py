"""Lightweight HTTP client connecting the Streamlit frontend to the FastAPI backend."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import requests


DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"


def _read_streamlit_secret(key: str) -> Optional[str]:
    """Read an optional key from Streamlit secrets without failing outside Streamlit."""
    try:
        import streamlit as st

        val = st.secrets.get(key)
        return str(val).strip() if val else None
    except Exception:
        return None


def get_api_base_url() -> str:
    """Resolve FastAPI base URL from env vars or Streamlit secrets, defaulting to localhost."""
    for env_key in ("API_BASE_URL", "COLDCHAIN_API_URL"):
        env_val = os.environ.get(env_key, "").strip()
        if env_val:
            return env_val.rstrip("/")

    for secret_key in ("API_BASE_URL", "COLDCHAIN_API_URL"):
        secret_val = _read_streamlit_secret(secret_key)
        if secret_val:
            return secret_val.rstrip("/")

    return DEFAULT_API_BASE_URL


class ApiError(RuntimeError):
    """Raised when the FastAPI backend returns an error status or is unreachable."""


def api_request(
    method: str,
    path: str,
    token: Optional[str] = None,
    params: Optional[Dict[str, Any]] = None,
    json_body: Optional[Dict[str, Any]] = None,
    timeout: float = 45.0,
) -> Any:
    base_url = get_api_base_url()
    url = f"{base_url}{path}"
    headers: Dict[str, str] = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    try:
        resp = requests.request(method, url, headers=headers, params=params, json=json_body, timeout=timeout)
    except requests.Timeout as exc:
        raise ApiError(
            f"Backend request timed out after {timeout:.0f}s ({base_url}). "
            "If using Render free tier, the backend may be waking up—please retry in a few seconds."
        ) from exc
    except requests.ConnectionError as exc:
        raise ApiError(f"Could not connect to backend API at {base_url}. Verify the backend service is running.") from exc
    except requests.RequestException as exc:
        raise ApiError(f"Network error contacting backend API ({base_url}): {exc}") from exc

    if resp.status_code == 401:
        try:
            detail = resp.json().get("detail", "Invalid or expired credentials")
        except ValueError:
            detail = "Invalid or expired credentials"
        raise ApiError(f"Authentication error (401): {detail}")

    if resp.status_code == 403:
        try:
            detail = resp.json().get("detail", "Insufficient permissions")
        except ValueError:
            detail = "Insufficient permissions"
        raise ApiError(f"Access denied (403): {detail}")

    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text or resp.reason
        raise ApiError(f"Backend error (HTTP {resp.status_code}): {detail}")

    try:
        return resp.json()
    except ValueError as exc:
        raise ApiError(f"Invalid JSON response received from backend ({url}).") from exc

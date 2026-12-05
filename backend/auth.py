"""Simple token authentication and role-based authorization for FastAPI."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Any, Callable, Dict

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from database.db import is_production_env, query_one, verify_password


_DEFAULT_DEV_SECRET = "coldchain-local-dev-secret-change-me"
_EPHEMERAL_PROD_SECRET = secrets.token_hex(32)
security_scheme = HTTPBearer(auto_error=False)


def _get_secret() -> bytes:
    configured = os.environ.get("COLDCHAIN_SECRET_KEY", "").strip()
    if configured:
        return configured.encode("utf-8")
    if is_production_env():
        # Never sign production tokens with a known public default secret
        return _EPHEMERAL_PROD_SECRET.encode("utf-8")
    return _DEFAULT_DEV_SECRET.encode("utf-8")


def authenticate_user(username: str, password: str, db_path: str | None = None) -> Dict[str, Any] | None:
    """Validate username and password against hashed credentials in users table."""
    user = query_one(
        "SELECT user_id, username, password_hash, role, active FROM users WHERE username = ?",
        (username,),
        db_path=db_path,
    )
    if not user or not user["active"]:
        return None
    if not verify_password(password, user["password_hash"]):
        return None
    return {"user_id": user["user_id"], "username": user["username"], "role": user["role"]}


def create_access_token(username: str, role: str, ttl_seconds: int = 86_400) -> str:
    """Create a simple HMAC-SHA256 signed JSON token."""
    payload = {"sub": username, "role": role, "exp": int(time.time()) + ttl_seconds}
    b64 = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode("utf-8")).decode("ascii")
    sig = hmac.new(_get_secret(), b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{b64}.{sig}"


def decode_access_token(token: str) -> Dict[str, Any]:
    """Verify signature and expiration of a token."""
    try:
        b64, sig = token.split(".", 1)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Malformed token") from exc

    expected_sig = hmac.new(_get_secret(), b64.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token signature")

    payload = json.loads(base64.urlsafe_b64decode(b64.encode("ascii")).decode("utf-8"))
    if payload.get("exp", 0) < time.time():
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token expired")
    return payload


def get_current_user(
    creds: HTTPAuthorizationCredentials | None = Depends(security_scheme),
) -> Dict[str, Any]:
    """FastAPI dependency returning authenticated user dict from Bearer token."""
    if creds is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required")
    payload = decode_access_token(creds.credentials)
    return {"username": payload["sub"], "role": payload["role"]}


def require_roles(*allowed_roles: str) -> Callable[..., Dict[str, Any]]:
    """FastAPI dependency enforcing backend role authorization."""
    allowed = set(allowed_roles)

    def _checker(user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
        if user["role"] not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{user['role']}' is not authorized. Required: {sorted(allowed)}",
            )
        return user

    return _checker

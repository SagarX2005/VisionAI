"""Shared-secret API key auth.

If VISIONFLOW_API_KEY is set, every /projects and /jobs route requires an `X-API-Key` header.
If it is unset, auth is DISABLED (fine for local development, not for a public server).
This is a single shared key, not per-user accounts - per-user auth is future work.
"""

from __future__ import annotations

import hmac
import os

from fastapi import Header, HTTPException


def require_api_key(x_api_key: str | None = Header(default=None)) -> str:
    expected = os.environ.get("VISIONFLOW_API_KEY")
    if not expected:
        return "anonymous"
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(401, "Missing or invalid X-API-Key header.")
    return "api-key"

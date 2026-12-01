"""Async client for the AI Career Platform API. No AI logic lives in the chat app."""

import os
from typing import Any

import httpx

API_URL = os.getenv("CAREER_API_URL", "http://localhost:8000").rstrip("/")
# Sent only on admin calls, and only for a user who logged in as admin.
ADMIN_API_KEY = os.getenv("CAREER_ADMIN_API_KEY", "")
# Lets the API trust the user ID this app sends (CHAT_SERVICE_KEY on the API side).
SERVICE_KEY = os.getenv("CAREER_SERVICE_KEY", "")
TIMEOUT = httpx.Timeout(300.0, connect=5.0)


def _error_text(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail")
    except ValueError:
        detail = response.text[:300]
    return f"HTTP {response.status_code}: {detail}"


async def call(
    method: str, path: str, *, admin: bool = False, **kwargs: Any
) -> tuple[Any | None, str | None]:
    """Return (json, None) on success or (None, readable error)."""
    headers = {"X-API-Key": ADMIN_API_KEY} if admin and ADMIN_API_KEY else {}
    if SERVICE_KEY:
        headers["X-Service-Key"] = SERVICE_KEY
    try:
        async with httpx.AsyncClient(base_url=API_URL, timeout=TIMEOUT) as client:
            response = await client.request(method, path, headers=headers, **kwargs)
    except httpx.TimeoutException:
        return None, f"Hết thời gian chờ API ({path})."
    except httpx.HTTPError as error:
        return None, f"Không kết nối được API tại {API_URL}: {type(error).__name__}"
    if response.is_error:
        return None, _error_text(response)
    return (response.json() if response.content else {}), None


async def chat(
    message: str, history: list[dict], user_id: str | None = None
) -> tuple[Any | None, str | None]:
    body = {"message": message, "history": history, "user_id": user_id}
    return await call("POST", "/agent/chat", json=body)


async def save_cv(user_id: str, name: str, content: bytes):
    return await call(
        "POST",
        "/profile/cv",
        files={"file": (name, content, "application/pdf")},
        data={"user_id": user_id},
    )


async def get_profile(user_id: str):
    return await call("GET", f"/profile/{user_id}")


async def delete_profile(user_id: str):
    return await call("DELETE", f"/profile/{user_id}")

from __future__ import annotations

from typing import Any, Optional

from fastapi import Header, HTTPException

from database import execute, fetch_one, utc_now
from security import decode_token, hash_password


def get_current_user(authorization: Optional[str] = Header(default=None)) -> dict[str, Any]:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="缺少登录凭证。")
    token = authorization.split(" ", 1)[1]
    payload = decode_token(token)
    if not payload:
        raise HTTPException(status_code=401, detail="登录已过期，请重新登录。")
    user = fetch_one("SELECT id, username, full_name, role, created_at FROM users WHERE id = %s", (payload["sub"],))
    if not user:
        raise HTTPException(status_code=401, detail="用户不存在。")
    return user


def seed_default_admin() -> None:
    if fetch_one("SELECT id FROM users WHERE username = %s", ("admin",)):
        return
    execute(
        "INSERT INTO users (username, password_hash, full_name, role, created_at) VALUES (%s, %s, %s, %s, %s)",
        ("admin", hash_password("admin123"), "系统管理员", "admin", utc_now()),
    )

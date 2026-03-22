from __future__ import annotations

from database import execute, fetch_one, init_db, utc_now
from security import hash_password


def seed_default_admin() -> None:
    existing = fetch_one("SELECT id FROM users WHERE username = %s", ("admin",))
    if existing:
        return
    execute(
        "INSERT INTO users (username, password_hash, full_name, role, created_at) VALUES (%s, %s, %s, %s, %s)",
        ("admin", hash_password("admin123"), "系统管理员", "admin", utc_now()),
    )


if __name__ == "__main__":
    init_db()
    seed_default_admin()
    print("Database initialized at backend/app.db")

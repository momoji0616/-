from __future__ import annotations

import json
import pymysql
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

# MySQL configuration
MYSQL_CONFIG = {
    'host': 'localhost',
    'port': 3306,
    'user': 'root',
    'password': '123456',
    'database': 'lung_nodule_system',
    'charset': 'utf8mb4',
    'cursorclass': pymysql.cursors.DictCursor
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def get_connection() -> Iterator[pymysql.Connection]:
    connection = pymysql.connect(**MYSQL_CONFIG)
    try:
        yield connection
        connection.commit()
    finally:
        connection.close()


def init_db() -> None:
    """Initialize database - tables already exist in MySQL"""
    # Tables are already created by migration script
    # This function is kept for compatibility but does nothing
    pass


def fetch_one(query: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(query, params)
            return cursor.fetchone()


def fetch_all(query: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(query, params)
            return cursor.fetchall()


def execute(query: str, params: tuple[Any, ...] = ()) -> int:
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(query, params)
            return int(cursor.lastrowid)


def insert_json_record(table: str, payload: dict[str, Any]) -> int:
    columns = ", ".join(payload.keys())
    placeholders = ", ".join("%s" for _ in payload)
    values = tuple(json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value for value in payload.values())
    return execute(f"INSERT INTO {table} ({columns}) VALUES ({placeholders})", values)

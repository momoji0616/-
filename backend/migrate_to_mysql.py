#!/usr/bin/env python3
"""SQLite to MySQL migration script"""
import sqlite3
import pymysql
from pathlib import Path

# MySQL configuration
MYSQL_CONFIG = {
    'host': 'localhost',
    'port': 3306,
    'user': 'root',
    'password': '123456',
    'charset': 'utf8mb4'
}

DB_NAME = 'lung_nodule_system'
SQLITE_DB = Path(__file__).parent / 'app.db'

def create_mysql_database():
    """Create MySQL database and tables"""
    print("正在连接 MySQL...")
    conn = pymysql.connect(**MYSQL_CONFIG)
    cursor = conn.cursor()

    # Create database
    print(f"正在创建数据库 {DB_NAME}...")
    cursor.execute(f"DROP DATABASE IF EXISTS {DB_NAME}")
    cursor.execute(f"CREATE DATABASE {DB_NAME} CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
    cursor.execute(f"USE {DB_NAME}")

    # Create tables
    print("正在创建表结构...")
    cursor.execute("""
        CREATE TABLE users (
            id INT AUTO_INCREMENT PRIMARY KEY,
            username VARCHAR(255) NOT NULL UNIQUE,
            password_hash VARCHAR(255) NOT NULL,
            full_name VARCHAR(255) NOT NULL,
            role VARCHAR(50) NOT NULL DEFAULT 'user',
            created_at VARCHAR(255) NOT NULL,
            INDEX idx_username (username)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """)

    cursor.execute("""
        CREATE TABLE login_audit (
            id INT AUTO_INCREMENT PRIMARY KEY,
            user_id INT,
            username VARCHAR(255) NOT NULL,
            success TINYINT NOT NULL,
            created_at VARCHAR(255) NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL,
            INDEX idx_user_id (user_id),
            INDEX idx_created_at (created_at)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """)

    cursor.execute("""
        CREATE TABLE consult_messages (
            id INT AUTO_INCREMENT PRIMARY KEY,
            user_id INT NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            provider VARCHAR(255) NOT NULL,
            created_at VARCHAR(255) NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
            INDEX idx_user_id (user_id),
            INDEX idx_created_at (created_at)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """)

    cursor.execute("""
        CREATE TABLE clinical_predictions (
            id INT AUTO_INCREMENT PRIMARY KEY,
            user_id INT NOT NULL,
            payload_json TEXT NOT NULL,
            prediction_label VARCHAR(255) NOT NULL,
            probability DOUBLE NOT NULL,
            created_at VARCHAR(255) NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
            INDEX idx_user_id (user_id),
            INDEX idx_created_at (created_at)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """)

    cursor.execute("""
        CREATE TABLE image_predictions (
            id INT AUTO_INCREMENT PRIMARY KEY,
            user_id INT NOT NULL,
            file_name VARCHAR(255) NOT NULL,
            prediction_label VARCHAR(255) NOT NULL,
            probability DOUBLE NOT NULL,
            slice_index INT,
            metadata_json TEXT,
            created_at VARCHAR(255) NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
            INDEX idx_user_id (user_id),
            INDEX idx_created_at (created_at)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """)

    conn.commit()
    cursor.close()
    conn.close()
    print("数据库和表结构创建完成！")


def migrate_data():
    """Migrate data from SQLite to MySQL"""
    print("\n正在迁移数据...")

    # Connect to SQLite
    sqlite_conn = sqlite3.connect(SQLITE_DB)
    sqlite_conn.row_factory = sqlite3.Row
    sqlite_cursor = sqlite_conn.cursor()

    # Connect to MySQL
    mysql_conn = pymysql.connect(**MYSQL_CONFIG, database=DB_NAME)
    mysql_cursor = mysql_conn.cursor()

    # Tables to migrate
    tables = ['users', 'login_audit', 'consult_messages', 'clinical_predictions', 'image_predictions']

    for table in tables:
        print(f"正在迁移表 {table}...")

        # Get data from SQLite
        sqlite_cursor.execute(f"SELECT * FROM {table}")
        rows = sqlite_cursor.fetchall()

        if not rows:
            print(f"  表 {table} 没有数据")
            continue

        # Get column names
        columns = [description[0] for description in sqlite_cursor.description]
        columns_without_id = [col for col in columns if col != 'id']

        # Insert into MySQL
        placeholders = ', '.join(['%s'] * len(columns_without_id))
        column_names = ', '.join(columns_without_id)
        insert_sql = f"INSERT INTO {table} ({column_names}) VALUES ({placeholders})"

        for row in rows:
            values = [row[col] for col in columns_without_id]
            mysql_cursor.execute(insert_sql, values)

        mysql_conn.commit()
        print(f"  表 {table} 迁移完成，共 {len(rows)} 条记录")

    sqlite_cursor.close()
    sqlite_conn.close()
    mysql_cursor.close()
    mysql_conn.close()
    print("\n数据迁移完成！")


if __name__ == '__main__':
    try:
        create_mysql_database()
        migrate_data()
        print("\n✓ SQLite 到 MySQL 迁移成功完成！")
    except Exception as e:
        print(f"\n✗ 迁移失败: {e}")
        import traceback
        traceback.print_exc()

"""
Database migration: Add conversation sessions and medical knowledge base
"""
import pymysql

MYSQL_CONFIG = {
    'host': 'localhost',
    'port': 3306,
    'user': 'root',
    'password': '123456',
    'database': 'lung_nodule_system',
    'charset': 'utf8mb4'
}

def migrate():
    conn = pymysql.connect(**MYSQL_CONFIG)
    cursor = conn.cursor()

    print("创建会话表...")
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS conversation_sessions (
            id INT AUTO_INCREMENT PRIMARY KEY,
            user_id INT NOT NULL,
            session_id VARCHAR(255) NOT NULL UNIQUE,
            title VARCHAR(255),
            created_at VARCHAR(255) NOT NULL,
            updated_at VARCHAR(255) NOT NULL,
            is_active TINYINT DEFAULT 1,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
            INDEX idx_user_id (user_id),
            INDEX idx_session_id (session_id),
            INDEX idx_updated_at (updated_at)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """)

    print("修改咨询消息表，添加会话关联...")
    try:
        cursor.execute("""
            ALTER TABLE consult_messages
            ADD COLUMN session_id VARCHAR(255) AFTER user_id,
            ADD INDEX idx_session_id (session_id)
        """)
    except pymysql.err.OperationalError as e:
        if "Duplicate column name" in str(e):
            print("  列已存在，跳过")
        else:
            raise

    print("创建医学知识库表...")
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS medical_knowledge (
            id INT AUTO_INCREMENT PRIMARY KEY,
            category VARCHAR(100) NOT NULL,
            keyword VARCHAR(255) NOT NULL,
            content TEXT NOT NULL,
            reference VARCHAR(500),
            created_at VARCHAR(255) NOT NULL,
            INDEX idx_category (category),
            INDEX idx_keyword (keyword)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """)

    conn.commit()
    cursor.close()
    conn.close()
    print("迁移完成！")

if __name__ == '__main__':
    migrate()

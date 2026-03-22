"""
Database migration: Add multimodal prediction tables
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

    print("创建文本预测表...")
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS text_predictions (
            id INT AUTO_INCREMENT PRIMARY KEY,
            user_id INT NOT NULL,
            input_text TEXT NOT NULL,
            prediction_label VARCHAR(50) NOT NULL,
            probability DOUBLE NOT NULL,
            metadata_json JSON,
            created_at VARCHAR(255) NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
            INDEX idx_user_id (user_id),
            INDEX idx_created_at (created_at)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """)

    print("创建检测报告预测表...")
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS report_predictions (
            id INT AUTO_INCREMENT PRIMARY KEY,
            user_id INT NOT NULL,
            input_json JSON NOT NULL,
            prediction_label VARCHAR(50) NOT NULL,
            probability DOUBLE NOT NULL,
            metadata_json JSON,
            created_at VARCHAR(255) NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
            INDEX idx_user_id (user_id),
            INDEX idx_created_at (created_at)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """)

    print("创建多模态融合预测表...")
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS multimodal_predictions (
            id INT AUTO_INCREMENT PRIMARY KEY,
            user_id INT NOT NULL,
            text_used TINYINT DEFAULT 0,
            report_used TINYINT DEFAULT 0,
            image_used TINYINT DEFAULT 0,
            prediction_label VARCHAR(50) NOT NULL,
            probability DOUBLE NOT NULL,
            metadata_json JSON,
            created_at VARCHAR(255) NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
            INDEX idx_user_id (user_id),
            INDEX idx_created_at (created_at)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """)

    conn.commit()
    cursor.close()
    conn.close()
    print("多模态数据库迁移完成！")


if __name__ == '__main__':
    migrate()

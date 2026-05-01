"""
本地记忆存储（SQLite实现）

当百炼服务不可用时的降级方案，使用SQLite数据库本地存储记忆。
提供基本的CRUD操作和基于关键词的搜索功能。

特点：
- 完全本地化，不依赖外部服务
- 使用SQLite数据库持久化存储
- 支持TTL过期自动清理
- 自动创建数据库和表

依赖：
    pip install sqlite3 (Python内置)
"""

import json
import logging
import os
import sqlite3
import threading
import hashlib
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.memory.base import MemoryStore

logger = logging.getLogger(__name__)


class LocalMemoryStore(MemoryStore):
    """本地记忆存储（SQLite实现）
    
    当百炼不可用时的降级方案，使用SQLite数据库本地存储记忆。
    
    Args:
        db_path: SQLite数据库文件路径
        auto_cleanup_days: 自动清理过期记忆的天数
        
    Example:
        >>> store = LocalMemoryStore(db_path="./data/memory.db")
        >>> store.save("user123", "query_1", {"query": "电池技术", "result": {...}})
        >>> results = store.search("user123", "电池")
    """
    
    _local = threading.local()
    
    def __init__(
        self, 
        db_path: str = "./data/memory.db",
        auto_cleanup_days: int = 30,
        **kwargs
    ):
        self.db_path = db_path
        self.auto_cleanup_days = auto_cleanup_days
        
        # 确保数据库目录存在
        db_dir = os.path.dirname(db_path)
        if db_dir and not os.path.exists(db_dir):
            os.makedirs(db_dir, exist_ok=True)
        
        # 初始化数据库
        self._init_db()
        self._available = True
    
    def _get_connection(self) -> sqlite3.Connection:
        """获取线程安全的数据库连接"""
        if not hasattr(self._local, 'connection') or self._local.connection is None:
            self._local.connection = sqlite3.connect(
                self.db_path,
                check_same_thread=False,
                timeout=10.0
            )
            # 启用外键约束
            self._local.connection.execute("PRAGMA foreign_keys = ON")
        return self._local.connection
    
    def _init_db(self):
        """初始化数据库表"""
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            # 创建记忆表
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    expires_at TIMESTAMP,
                    access_count INTEGER DEFAULT 0,
                    last_access_at TIMESTAMP,
                    UNIQUE(user_id, key)
                )
            """)
            
            # 创建索引加速查询
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_memories_user_id 
                ON memories(user_id)
            """)
            
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_memories_expires_at 
                ON memories(expires_at)
            """)
            
            # 创建搜索向量表（用于关键词搜索）
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS memory_search (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    memory_id INTEGER NOT NULL,
                    keyword TEXT NOT NULL,
                    FOREIGN KEY (memory_id) REFERENCES memories(id) ON DELETE CASCADE,
                    UNIQUE(memory_id, keyword)
                )
            """)
            
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_memory_search_keyword 
                ON memory_search(keyword)
            """)
            
            conn.commit()
            logger.info(f"本地记忆库初始化成功: {self.db_path}")
            
        except Exception as e:
            logger.error(f"本地记忆库初始化失败: {e}")
            self._available = False
    
    @property
    def available(self) -> bool:
        """检查本地存储是否可用"""
        return self._available
    
    def save(
        self, 
        user_id: str, 
        key: str, 
        value: Any, 
        ttl: Optional[int] = None
    ) -> bool:
        """保存记忆到本地数据库
        
        Args:
            user_id: 用户ID
            key: 记忆键名
            value: 记忆值
            ttl: 存活时间（秒）
            
        Returns:
            是否保存成功
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            # 序列化值
            value_json = json.dumps(value, ensure_ascii=False, default=str)
            
            # 计算过期时间
            expires_at = None
            if ttl:
                expires_at = datetime.now() + timedelta(seconds=ttl)
            
            # 插入或更新记录
            cursor.execute("""
                INSERT INTO memories (user_id, key, value, expires_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(user_id, key) DO UPDATE SET
                    value = excluded.value,
                    expires_at = excluded.expires_at,
                    created_at = CASE 
                        WHEN excluded.value != memories.value 
                        THEN CURRENT_TIMESTAMP 
                        ELSE memories.created_at 
                    END,
                    access_count = 0
            """, (user_id, key, value_json, expires_at))
            
            conn.commit()
            
            # 提取关键词并存储
            self._update_keywords(user_id, key, value)
            
            logger.debug(f"记忆保存成功: {user_id}/{key}")
            return True
            
        except Exception as e:
            logger.error(f"保存记忆时出错: {e}")
            return False
    
    def _update_keywords(self, user_id: str, key: str, value: Any):
        """从值中提取关键词并存储"""
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            # 获取memory_id
            cursor.execute(
                "SELECT id FROM memories WHERE user_id = ? AND key = ?",
                (user_id, key)
            )
            row = cursor.fetchone()
            if not row:
                return
            
            memory_id = row[0]
            
            # 删除旧关键词
            cursor.execute(
                "DELETE FROM memory_search WHERE memory_id = ?",
                (memory_id,)
            )
            
            # 提取关键词（简单实现：提取字符串中的词汇）
            text = json.dumps(value, ensure_ascii=False)
            keywords = self._extract_keywords(text)
            
            # 插入新关键词
            for kw in keywords:
                cursor.execute("""
                    INSERT OR IGNORE INTO memory_search (memory_id, keyword)
                    VALUES (?, ?)
                """, (memory_id, kw))
            
            conn.commit()
            
        except Exception as e:
            logger.error(f"更新关键词时出错: {e}")
    
    def _extract_keywords(self, text: str) -> List[str]:
        """从文本中提取关键词（简单实现）"""
        import re
        
        # 移除特殊字符，分割词汇
        words = re.findall(r'[\w]+', text.lower())
        
        # 过滤停用词和短词
        stop_words = {'的', '了', '和', '是', '在', '有', '与', '或', '等', 'a', 'an', 'the'}
        keywords = [w for w in words if len(w) >= 2 and w not in stop_words]
        
        # 去重
        return list(set(keywords))
    
    def get(
        self, 
        user_id: str, 
        key: str
    ) -> Optional[Any]:
        """从本地数据库获取记忆
        
        Args:
            user_id: 用户ID
            key: 记忆键名
            
        Returns:
            记忆值，如果不存在则返回None
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            # 查询记录（忽略已过期的）
            cursor.execute("""
                SELECT value FROM memories 
                WHERE user_id = ? AND key = ?
                AND (expires_at IS NULL OR expires_at > CURRENT_TIMESTAMP)
            """, (user_id, key))
            
            row = cursor.fetchone()
            if row:
                # 更新访问统计
                cursor.execute("""
                    UPDATE memories 
                    SET access_count = access_count + 1,
                        last_access_at = CURRENT_TIMESTAMP
                    WHERE user_id = ? AND key = ?
                """, (user_id, key))
                conn.commit()
                
                return json.loads(row[0])
            
            return None
            
        except Exception as e:
            logger.error(f"获取记忆时出错: {e}")
            return None
    
    def search(
        self, 
        user_id: str, 
        query: str, 
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """搜索记忆（基于关键词匹配）
        
        Args:
            user_id: 用户ID
            query: 搜索查询
            top_k: 返回的最大结果数
            
        Returns:
            匹配的记忆列表
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            # 提取查询关键词
            keywords = self._extract_keywords(query)
            
            if not keywords:
                # 如果没有关键词，使用LIKE搜索
                cursor.execute("""
                    SELECT m.key, m.value, m.created_at
                    FROM memories m
                    WHERE m.user_id = ?
                    AND (m.expires_at IS NULL OR m.expires_at > CURRENT_TIMESTAMP)
                    AND m.value LIKE ?
                    ORDER BY m.access_count DESC, m.created_at DESC
                    LIMIT ?
                """, (user_id, f"%{query}%", top_k))
            else:
                # 使用关键词匹配
                placeholders = ','.join(['?' for _ in keywords])
                cursor.execute(f"""
                    SELECT m.key, m.value, m.created_at, COUNT(DISTINCT s.keyword) as match_count
                    FROM memories m
                    LEFT JOIN memory_search s ON m.id = s.memory_id 
                        AND s.keyword IN ({placeholders})
                    WHERE m.user_id = ?
                    AND (m.expires_at IS NULL OR m.expires_at > CURRENT_TIMESTAMP)
                    GROUP BY m.id
                    ORDER BY match_count DESC, m.access_count DESC
                    LIMIT ?
                """, keywords + [user_id, top_k])
            
            rows = cursor.fetchall()
            
            results = []
            for row in rows:
                key, value, created_at = row[0], row[1], row[2]
                
                # 计算简单的相似度分数
                value_text = value.lower()
                query_text = query.lower()
                
                # 字符级相似度
                similarity = self._calculate_similarity(query_text, value_text)
                
                results.append({
                    "key": key,
                    "value": json.loads(value),
                    "similarity": similarity,
                    "created_at": created_at
                })
            
            return results
            
        except Exception as e:
            logger.error(f"搜索记忆时出错: {e}")
            return []
    
    def _calculate_similarity(self, query: str, text: str) -> float:
        """计算查询与文本的相似度（简单实现）"""
        query_words = set(query.split())
        text_words = set(text.split())
        
        if not query_words or not text_words:
            return 0.0
        
        # Jaccard相似度
        intersection = len(query_words & text_words)
        union = len(query_words | text_words)
        
        return intersection / union if union > 0 else 0.0
    
    def delete(
        self, 
        user_id: str, 
        key: str
    ) -> bool:
        """从本地数据库删除记忆
        
        Args:
            user_id: 用户ID
            key: 记忆键名
            
        Returns:
            是否删除成功
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            cursor.execute("""
                DELETE FROM memories WHERE user_id = ? AND key = ?
            """, (user_id, key))
            
            conn.commit()
            
            return cursor.rowcount > 0
            
        except Exception as e:
            logger.error(f"删除记忆时出错: {e}")
            return False
    
    def list_keys(
        self, 
        user_id: str
    ) -> List[str]:
        """列出用户的所有记忆键
        
        Args:
            user_id: 用户ID
            
        Returns:
            记忆键列表
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT key FROM memories 
                WHERE user_id = ?
                AND (expires_at IS NULL OR expires_at > CURRENT_TIMESTAMP)
                ORDER BY last_access_at DESC, created_at DESC
            """, (user_id,))
            
            return [row[0] for row in cursor.fetchall()]
            
        except Exception as e:
            logger.error(f"列出记忆键时出错: {e}")
            return []
    
    def cleanup_expired(self) -> int:
        """清理过期的记忆
        
        Returns:
            删除的记忆数量
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            cursor.execute("""
                DELETE FROM memories 
                WHERE expires_at IS NOT NULL AND expires_at <= CURRENT_TIMESTAMP
            """)
            
            deleted = cursor.rowcount
            conn.commit()
            
            if deleted > 0:
                logger.info(f"清理了 {deleted} 条过期记忆")
            
            return deleted
            
        except Exception as e:
            logger.error(f"清理过期记忆时出错: {e}")
            return 0
    
    def get_stats(self, user_id: str) -> Dict[str, Any]:
        """获取用户记忆统计信息
        
        Args:
            user_id: 用户ID
            
        Returns:
            统计信息字典
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            # 总数
            cursor.execute("""
                SELECT COUNT(*) FROM memories 
                WHERE user_id = ?
                AND (expires_at IS NULL OR expires_at > CURRENT_TIMESTAMP)
            """, (user_id,))
            total = cursor.fetchone()[0]
            
            # 总访问次数
            cursor.execute("""
                SELECT SUM(access_count) FROM memories 
                WHERE user_id = ?
            """, (user_id,))
            total_access = cursor.fetchone()[0] or 0
            
            return {
                "total_memories": total,
                "total_accesses": total_access,
                "db_path": self.db_path
            }
            
        except Exception as e:
            logger.error(f"获取统计信息时出错: {e}")
            return {"total_memories": 0, "total_accesses": 0, "error": str(e)}

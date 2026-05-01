"""
记忆存储抽象接口

定义统一的记忆存储接口，所有存储后端都需要实现此接口
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class MemoryStore(ABC):
    """记忆存储抽象接口
    
    定义记忆存储的基本操作，所有存储后端（百炼、本地等）都需要实现此接口。
    
    Attributes:
        available: 存储后端是否可用
    """
    
    @property
    def available(self) -> bool:
        """存储后端是否可用"""
        return True
    
    @abstractmethod
    def save(
        self, 
        user_id: str, 
        key: str, 
        value: Any, 
        ttl: Optional[int] = None
    ) -> bool:
        """保存记忆
        
        Args:
            user_id: 用户ID
            key: 记忆键名
            value: 记忆值（支持任意可序列化对象）
            ttl: 存活时间（秒），None表示永久保存
            
        Returns:
            是否保存成功
        """
        pass
    
    @abstractmethod
    def get(
        self, 
        user_id: str, 
        key: str
    ) -> Optional[Any]:
        """获取记忆
        
        Args:
            user_id: 用户ID
            key: 记忆键名
            
        Returns:
            记忆值，如果不存在则返回None
        """
        pass
    
    @abstractmethod
    def search(
        self, 
        user_id: str, 
        query: str, 
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """语义搜索记忆
        
        Args:
            user_id: 用户ID
            query: 搜索查询
            top_k: 返回的最大结果数
            
        Returns:
            匹配的的记忆列表，每项包含:
            - key: 记忆键名
            - value: 记忆值
            - similarity: 相似度分数
        """
        pass
    
    @abstractmethod
    def delete(
        self, 
        user_id: str, 
        key: str
    ) -> bool:
        """删除记忆
        
        Args:
            user_id: 用户ID
            key: 记忆键名
            
        Returns:
            是否删除成功
        """
        pass
    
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
        return []
    
    def clear(
        self, 
        user_id: str
    ) -> int:
        """清除用户的所有记忆
        
        Args:
            user_id: 用户ID
            
        Returns:
            删除的记忆数量
        """
        keys = self.list_keys(user_id)
        count = 0
        for key in keys:
            if self.delete(user_id, key):
                count += 1
        return count

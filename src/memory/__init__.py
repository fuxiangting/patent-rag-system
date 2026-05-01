"""
记忆存储模块

提供多级记忆存储功能：
- 百炼记忆库（BailianMemoryStore）- 阿里云百炼记忆库适配器
- 本地记忆存储（LocalMemoryStore）- SQLite本地存储，降级方案

使用方式：
    from src.memory import MemoryManager, MemoryStore
    
    # 初始化记忆管理器
    manager = MemoryManager(config)
    
    # 记住查询
    manager.remember_query(user_id, query, result)
    
    # 回忆相似查询
    similar = manager.recall_similar(user_id, query)
"""

from src.memory.base import MemoryStore
from src.memory.bailian_memory import BailianMemoryStore
from src.memory.local_memory import LocalMemoryStore
from src.memory.manager import MemoryManager

__all__ = [
    "MemoryStore",
    "BailianMemoryStore",
    "LocalMemoryStore",
    "MemoryManager",
]

"""
记忆管理器 - 统一入口

管理不同后端的记忆存储，提供统一的记忆功能接口。
支持百炼记忆库和本地SQLite存储两种后端。

功能：
- 记住用户的查询和结果
- 回忆相似的历史查询
- 获取和设置用户偏好
- 自动降级（百炼不可用时使用本地存储）

使用方式：
    from src.core.config import Config
    from src.memory.manager import MemoryManager
    
    # 从配置初始化
    config = Config.load()
    manager = MemoryManager(config)
    
    # 记住查询
    manager.remember_query(user_id, query, result)
    
    # 回忆相似查询
    similar = manager.recall_similar(user_id, query)
    
    # 获取用户偏好
    prefs = manager.get_user_preferences(user_id)
"""

import logging
import hashlib
import json
from typing import Any, Dict, List, Optional
from datetime import datetime

from src.memory.base import MemoryStore
from src.memory.bailian_memory import BailianMemoryStore
from src.memory.local_memory import LocalMemoryStore

logger = logging.getLogger(__name__)


class MemoryManager:
    """记忆管理器 - 统一入口
    
    根据配置选择存储后端，提供统一的记忆功能接口。
    
    Attributes:
        enabled: 是否启用了记忆功能
        store: 当前使用的存储后端
        ttl_days: 记忆保留天数
    """
    
    # 记忆键名前缀
    PREFIX_QUERY = "query"
    PREFIX_PREFERENCE = "pref"
    PREFIX_CONTEXT = "ctx"
    
    # 相似度阈值
    DEFAULT_SIMILARITY_THRESHOLD = 0.85
    
    def __init__(self, config: Optional[Any] = None, **kwargs):
        """
        初始化记忆管理器
        
        Args:
            config: 配置对象，需要包含 memory 配置项
            **kwargs: 直接传递的配置参数（优先级高于config）
        """
        self.enabled = False
        self.store: Optional[MemoryStore] = None
        self.ttl_days = 30
        
        # 从配置或kwargs初始化
        if config and hasattr(config, 'memory'):
            memory_config = config.memory
            self._init_from_config(memory_config)
        else:
            # 从kwargs初始化
            backend = kwargs.get('backend', 'none')
            if backend != 'none':
                # 移除backend，只传递bailian和local配置
                init_kwargs = {k: v for k, v in kwargs.items() if k in ('bailian', 'local')}
                self._init_backend(backend, **init_kwargs)
                self.enabled = True
    
    def _init_from_config(self, memory_config):
        """从配置对象初始化"""
        self.enabled = getattr(memory_config, 'enabled', False)
        
        if not self.enabled:
            logger.info("记忆功能已禁用")
            return
        
        self.ttl_days = getattr(memory_config, 'ttl_days', 30)
        backend = getattr(memory_config, 'backend', 'bailian')
        
        # 获取后端配置
        bailian_config = getattr(memory_config, 'bailian', {})
        local_config = getattr(memory_config, 'local', {})
        
        self._init_backend(backend, bailian=bailian_config, local=local_config)
    
    def _init_backend(self, backend: str, **kwargs):
        """初始化存储后端"""
        if backend == "bailian":
            # 尝试使用百炼
            try:
                bailian_cfg = kwargs.get('bailian', {})
                self.store = BailianMemoryStore(
                    api_key=bailian_cfg.get('api_key'),
                    endpoint=bailian_cfg.get('endpoint', 'https://bailian.aliyuncs.com'),
                    namespace=bailian_cfg.get('namespace', 'patent-rag')
                )
                
                if self.store.available:
                    logger.info("记忆后端：百炼记忆库")
                    return
                else:
                    logger.warning("百炼记忆库不可用，尝试降级到本地存储")
            except Exception as e:
                logger.warning(f"百炼记忆库初始化失败: {e}，尝试降级到本地存储")
            
            # 降级到本地存储
            fallback = kwargs.get('local', {})
            self.store = LocalMemoryStore(
                db_path=fallback.get('db_path', './data/memory.db')
            )
            logger.info("记忆后端：本地SQLite存储（降级）")
            
        elif backend == "local":
            local_cfg = kwargs.get('local', {})
            self.store = LocalMemoryStore(
                db_path=local_cfg.get('db_path', './data/memory.db')
            )
            logger.info("记忆后端：本地SQLite存储")
        
        else:
            logger.info("记忆后端：未配置（功能禁用）")
            self.store = None
    
    @property
    def is_available(self) -> bool:
        """检查记忆功能是否可用"""
        return self.enabled and self.store is not None and self.store.available
    
    def remember_query(
        self, 
        user_id: str, 
        query: str, 
        result: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        记住用户的查询和结果
        
        将查询和结果存储到记忆库中，用于后续相似查询的快速返回。
        
        Args:
            user_id: 用户ID
            query: 用户查询
            result: 查询结果
            metadata: 额外的元数据（如查询时间、领域等）
            
        Returns:
            是否保存成功
        """
        if not self.is_available:
            return False
        
        try:
            # 生成记忆键
            key = self._generate_query_key(query)
            
            # 构建记忆内容
            memory_value = {
                "query": query,
                "result": result,
                "metadata": metadata or {},
                "remembered_at": datetime.now().isoformat()
            }
            
            # 计算TTL（秒）
            ttl = self.ttl_days * 24 * 3600
            
            # 保存记忆
            success = self.store.save(
                user_id=user_id,
                key=f"{self.PREFIX_QUERY}:{key}",
                value=memory_value,
                ttl=ttl
            )
            
            if success:
                logger.debug(f"记忆保存成功: user={user_id}, query={query[:50]}...")
            else:
                logger.warning(f"记忆保存失败: user={user_id}")
            
            return success
            
        except Exception as e:
            logger.error(f"记住查询时出错: {e}")
            return False
    
    def recall_similar(
        self, 
        user_id: str, 
        query: str, 
        top_k: int = 5,
        min_similarity: float = None
    ) -> List[Dict[str, Any]]:
        """
        回忆相似的历史查询
        
        在记忆库中搜索与当前查询语义相似的历史查询。
        
        Args:
            user_id: 用户ID
            query: 当前查询
            top_k: 返回的最大结果数
            min_similarity: 最小相似度阈值
            
        Returns:
            相似查询列表，每项包含:
            - query: 历史查询
            - result: 历史结果
            - similarity: 相似度分数
            - metadata: 元数据
        """
        if not self.is_available:
            return []
        
        try:
            threshold = min_similarity or self.DEFAULT_SIMILARITY_THRESHOLD
            
            # 搜索记忆
            results = self.store.search(
                user_id=user_id,
                query=query,
                top_k=top_k
            )
            
            # 过滤并格式化结果
            similar = []
            for item in results:
                value = item.get("value", {})
                similarity = item.get("similarity", 0)
                
                # 过滤低相似度
                if similarity < threshold:
                    continue
                
                similar.append({
                    "query": value.get("query"),
                    "result": value.get("result"),
                    "similarity": similarity,
                    "metadata": value.get("metadata", {}),
                    "remembered_at": value.get("remembered_at")
                })
            
            # 按相似度排序
            similar.sort(key=lambda x: x["similarity"], reverse=True)
            
            if similar:
                logger.debug(
                    f"找到 {len(similar)} 条相似记忆，"
                    f"最高相似度: {similar[0]['similarity']:.2f}"
                )
            
            return similar
            
        except Exception as e:
            logger.error(f"回忆相似查询时出错: {e}")
            return []
    
    def get_user_preferences(
        self, 
        user_id: str,
        key: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        获取用户偏好设置
        
        Args:
            user_id: 用户ID
            key: 偏好键名，如果为None则返回所有偏好
            
        Returns:
            偏好设置字典
        """
        if not self.is_available:
            return {}
        
        try:
            if key:
                # 获取单个偏好
                value = self.store.get(
                    user_id=user_id,
                    key=f"{self.PREFIX_PREFERENCE}:{key}"
                )
                return value if value else {}
            else:
                # 获取所有偏好
                keys = self.store.list_keys(user_id)
                prefs = {}
                
                for k in keys:
                    if k.startswith(f"{self.PREFIX_PREFERENCE}:"):
                        pref_key = k.split(":", 1)[1]
                        value = self.store.get(user_id, k)
                        if value is not None:
                            prefs[pref_key] = value
                
                return prefs
                
        except Exception as e:
            logger.error(f"获取用户偏好时出错: {e}")
            return {}
    
    def set_user_preference(
        self, 
        user_id: str, 
        key: str, 
        value: Any,
        ttl: Optional[int] = None
    ) -> bool:
        """
        设置用户偏好
        
        Args:
            user_id: 用户ID
            key: 偏好键名
            value: 偏好值
            ttl: 存活时间（秒），默认永久
            
        Returns:
            是否保存成功
        """
        if not self.is_available:
            return False
        
        try:
            return self.store.save(
                user_id=user_id,
                key=f"{self.PREFIX_PREFERENCE}:{key}",
                value=value,
                ttl=ttl
            )
        except Exception as e:
            logger.error(f"设置用户偏好时出错: {e}")
            return False
    
    def save_context(
        self,
        user_id: str,
        context_key: str,
        context_data: Dict[str, Any],
        ttl: int = 3600
    ) -> bool:
        """
        保存会话上下文
        
        用于在多轮对话中保存上下文信息。
        
        Args:
            user_id: 用户ID
            context_key: 上下文键名
            context_data: 上下文数据
            ttl: 存活时间（秒），默认1小时
            
        Returns:
            是否保存成功
        """
        if not self.is_available:
            return False
        
        try:
            return self.store.save(
                user_id=user_id,
                key=f"{self.PREFIX_CONTEXT}:{context_key}",
                value=context_data,
                ttl=ttl
            )
        except Exception as e:
            logger.error(f"保存上下文时出错: {e}")
            return False
    
    def get_context(
        self,
        user_id: str,
        context_key: str
    ) -> Optional[Dict[str, Any]]:
        """
        获取会话上下文
        
        Args:
            user_id: 用户ID
            context_key: 上下文键名
            
        Returns:
            上下文数据，如果不存在则返回None
        """
        if not self.is_available:
            return None
        
        try:
            return self.store.get(
                user_id=user_id,
                key=f"{self.PREFIX_CONTEXT}:{context_key}"
            )
        except Exception as e:
            logger.error(f"获取上下文时出错: {e}")
            return None
    
    def clear_user_memory(
        self, 
        user_id: str
    ) -> int:
        """
        清除用户的所有记忆
        
        Args:
            user_id: 用户ID
            
        Returns:
            删除的记忆数量
        """
        if not self.is_available:
            return 0
        
        try:
            return self.store.clear(user_id)
        except Exception as e:
            logger.error(f"清除用户记忆时出错: {e}")
            return 0
    
    def get_memory_stats(
        self, 
        user_id: str
    ) -> Dict[str, Any]:
        """
        获取用户记忆统计
        
        Args:
            user_id: 用户ID
            
        Returns:
            统计信息
        """
        if not self.is_available:
            return {"enabled": False}
        
        try:
            if hasattr(self.store, 'get_stats'):
                return self.store.get_stats(user_id)
            else:
                keys = self.store.list_keys(user_id)
                return {
                    "total_memories": len(keys),
                    "enabled": True
                }
        except Exception as e:
            logger.error(f"获取记忆统计时出错: {e}")
            return {"error": str(e)}
    
    @staticmethod
    def _generate_query_key(query: str) -> str:
        """生成查询记忆的唯一键（基于查询内容的哈希）"""
        # 规范化查询（去除多余空格、转小写）
        normalized = " ".join(query.lower().split())
        # 生成短哈希
        hash_obj = hashlib.md5(normalized.encode('utf-8'))
        return hash_obj.hexdigest()[:16]

"""
阿里云百炼记忆库适配器

集成阿里云百炼"记忆库"功能，提供跨会话记忆持久化和语义搜索能力。

功能特性：
- 存储用户查询历史
- 存储用户偏好设置
- 跨会话记忆持久化
- 语义相似度搜索

依赖：
    pip install dashscope

环境变量：
    BAILIAN_API_KEY - 阿里云百炼API密钥
"""

import json
import logging
import os
from typing import Any, Dict, List, Optional
from datetime import datetime, timedelta

from src.memory.base import MemoryStore

logger = logging.getLogger(__name__)


class BailianMemoryStore(MemoryStore):
    """阿里云百炼记忆库适配器
    
    作为MemoryStore接口的一个实现，集成阿里云百炼的记忆库服务。
    与现有的Redis/Memory缓存平级，可通过配置开关启用/禁用。
    
    Args:
        api_key: 阿里云百炼API密钥
        endpoint: 百炼服务地址
        namespace: 记忆库命名空间，用于隔离不同应用的数据
        
    Example:
        >>> store = BailianMemoryStore(
        ...     api_key=os.getenv("BAILIAN_API_KEY"),
        ...     endpoint="https://bailian.aliyuncs.com",
        ...     namespace="patent-rag"
        ... )
        >>> store.save("user123", "query_1", {"query": "电池技术", "result": {...}})
        >>> results = store.search("user123", "锂电池专利")
    """
    
    def __init__(
        self, 
        api_key: Optional[str] = None,
        endpoint: str = "https://bailian.aliyuncs.com",
        namespace: str = "patent-rag",
        **kwargs
    ):
        self.api_key = api_key or os.getenv("BAILIAN_API_KEY")
        self.endpoint = endpoint
        self.namespace = namespace
        self._client = None
        self._available = False
        
        # 初始化百炼SDK客户端
        self._init_client()
    
    def _init_client(self):
        """初始化百炼SDK客户端"""
        if not self.api_key:
            logger.warning("未配置BAILIAN_API_KEY，百炼记忆库功能不可用")
            self._available = False
            return
        
        try:
            import dashscope
            dashscope.api_key = self.api_key
            self._client = dashscope
            self._available = True
            logger.info("百炼记忆库客户端初始化成功")
        except ImportError:
            logger.warning("未安装dashscope库，百炼记忆库功能不可用。请运行: pip install dashscope")
            self._available = False
        except Exception as e:
            logger.error(f"百炼记忆库客户端初始化失败: {e}")
            self._available = False
    
    @property
    def available(self) -> bool:
        """检查百炼服务是否可用"""
        return self._available
    
    def save(
        self, 
        user_id: str, 
        key: str, 
        value: Any, 
        ttl: Optional[int] = None
    ) -> bool:
        """保存记忆到百炼记忆库
        
        Args:
            user_id: 用户ID
            key: 记忆键名
            value: 记忆值
            ttl: 存活时间（秒）
            
        Returns:
            是否保存成功
        """
        if not self._available:
            logger.debug("百炼服务不可用，跳过保存")
            return False
        
        try:
            from dashscope import Memory
            
            # 构建记忆ID
            memory_id = f"{self.namespace}:{user_id}:{key}"
            
            # 构建记忆内容
            memory_content = {
                "user_id": user_id,
                "key": key,
                "value": value,
                "created_at": datetime.now().isoformat(),
            }
            
            if ttl:
                memory_content["expires_at"] = (
                    datetime.now() + timedelta(seconds=ttl)
                ).isoformat()
            
            # 调用百炼记忆库API
            response = Memory.put(
                memory_id=memory_id,
                memory_content=json.dumps(memory_content, ensure_ascii=False),
                namespace=self.namespace
            )
            
            if response.status_code == 200:
                logger.debug(f"记忆保存成功: {memory_id}")
                return True
            else:
                logger.warning(f"记忆保存失败: {response.message}")
                return False
                
        except Exception as e:
            logger.error(f"保存记忆时出错: {e}")
            return False
    
    def get(
        self, 
        user_id: str, 
        key: str
    ) -> Optional[Any]:
        """从百炼记忆库获取记忆
        
        Args:
            user_id: 用户ID
            key: 记忆键名
            
        Returns:
            记忆值，如果不存在则返回None
        """
        if not self._available:
            return None
        
        try:
            from dashscope import Memory
            
            memory_id = f"{self.namespace}:{user_id}:{key}"
            
            response = Memory.get(
                memory_id=memory_id,
                namespace=self.namespace
            )
            
            if response.status_code == 200:
                content = json.loads(response.output.memory_content)
                return content.get("value")
            else:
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
        """语义搜索百炼记忆库
        
        这是百炼的核心能力，支持基于语义相似度的搜索。
        
        Args:
            user_id: 用户ID
            query: 搜索查询
            top_k: 返回的最大结果数
            
        Returns:
            匹配的记住列表，每项包含:
            - key: 记忆键名
            - value: 记忆值
            - similarity: 相似度分数
        """
        if not self._available:
            return []
        
        try:
            from dashscope import Memory
            
            # 构建搜索查询（搜索该用户的所有记忆）
            search_query = f"user:{user_id} {query}"
            
            response = Memory.search(
                query=search_query,
                namespace=self.namespace,
                top_k=top_k
            )
            
            if response.status_code == 200:
                results = []
                for item in response.output.memories:
                    content = json.loads(item.memory_content)
                    # 只返回属于该用户的记忆
                    if content.get("user_id") == user_id:
                        results.append({
                            "key": content.get("key"),
                            "value": content.get("value"),
                            "similarity": getattr(item, 'score', 0.0),
                            "created_at": content.get("created_at")
                        })
                return results
            else:
                logger.warning(f"记忆搜索失败: {response.message}")
                return []
                
        except Exception as e:
            logger.error(f"搜索记忆时出错: {e}")
            return []
    
    def delete(
        self, 
        user_id: str, 
        key: str
    ) -> bool:
        """从百炼记忆库删除记忆
        
        Args:
            user_id: 用户ID
            key: 记忆键名
            
        Returns:
            是否删除成功
        """
        if not self._available:
            return False
        
        try:
            from dashscope import Memory
            
            memory_id = f"{self.namespace}:{user_id}:{key}"
            
            response = Memory.delete(
                memory_id=memory_id,
                namespace=self.namespace
            )
            
            return response.status_code == 200
            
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
        if not self._available:
            return []
        
        try:
            from dashscope import Memory
            
            # 搜索该用户的所有记忆
            search_query = f"user:{user_id}"
            
            response = Memory.search(
                query=search_query,
                namespace=self.namespace,
                top_k=100  # 假设用户记忆不会超过100条
            )
            
            if response.status_code == 200:
                keys = []
                for item in response.output.memories:
                    content = json.loads(item.memory_content)
                    if content.get("user_id") == user_id:
                        key = content.get("key")
                        if key:
                            keys.append(key)
                return keys
            else:
                return []
                
        except Exception as e:
            logger.error(f"列出记忆键时出错: {e}")
            return []


# 百炼API调用示例（备用实现，不依赖SDK）
class BailianMemoryStoreV2(MemoryStore):
    """百炼记忆库适配器（HTTP API版本）
    
    如果dashscope SDK不可用，可以使用此实现通过HTTP直接调用百炼API。
    """
    
    def __init__(
        self, 
        api_key: Optional[str] = None,
        endpoint: str = "https://bailian.aliyuncs.com",
        namespace: str = "patent-rag"
    ):
        self.api_key = api_key or os.getenv("BAILIAN_API_KEY")
        self.endpoint = endpoint
        self.namespace = namespace
        self._available = bool(self.api_key)
    
    @property
    def available(self) -> bool:
        return self._available
    
    def _make_request(self, method: str, path: str, data: dict = None) -> dict:
        """发送HTTP请求到百炼API"""
        import requests
        
        url = f"{self.endpoint}{path}"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        try:
            if method.upper() == "GET":
                response = requests.get(url, headers=headers, timeout=10)
            elif method.upper() == "POST":
                response = requests.post(url, headers=headers, json=data, timeout=10)
            elif method.upper() == "DELETE":
                response = requests.delete(url, headers=headers, timeout=10)
            else:
                return {"status_code": 400, "message": "不支持的HTTP方法"}
            
            return {
                "status_code": response.status_code,
                "data": response.json() if response.content else None
            }
        except Exception as e:
            logger.error(f"HTTP请求失败: {e}")
            return {"status_code": 500, "message": str(e)}
    
    def save(self, user_id: str, key: str, value: Any, ttl: int = None) -> bool:
        """保存记忆"""
        memory_id = f"{self.namespace}:{user_id}:{key}"
        content = {
            "user_id": user_id,
            "key": key,
            "value": value,
            "created_at": datetime.now().isoformat()
        }
        
        result = self._make_request("POST", "/v1/memory", {
            "memory_id": memory_id,
            "namespace": self.namespace,
            "content": json.dumps(content, ensure_ascii=False)
        })
        
        return result.get("status_code") == 200
    
    def get(self, user_id: str, key: str) -> Optional[Any]:
        """获取记忆"""
        memory_id = f"{self.namespace}:{user_id}:{key}"
        result = self._make_request("GET", f"/v1/memory/{memory_id}")
        
        if result.get("status_code") == 200:
            data = result.get("data", {})
            content = json.loads(data.get("content", "{}"))
            return content.get("value")
        return None
    
    def search(self, user_id: str, query: str, top_k: int = 10) -> List[Dict]:
        """语义搜索记忆"""
        result = self._make_request("POST", "/v1/memory/search", {
            "query": f"user:{user_id} {query}",
            "namespace": self.namespace,
            "top_k": top_k
        })
        
        if result.get("status_code") == 200:
            memories = result.get("data", {}).get("memories", [])
            return [
                {
                    "key": json.loads(m.get("content", "{}")).get("key"),
                    "value": json.loads(m.get("content", "{}")).get("value"),
                    "similarity": m.get("score", 0.0)
                }
                for m in memories
                if json.loads(m.get("content", "{}")).get("user_id") == user_id
            ]
        return []
    
    def delete(self, user_id: str, key: str) -> bool:
        """删除记忆"""
        memory_id = f"{self.namespace}:{user_id}:{key}"
        result = self._make_request("DELETE", f"/v1/memory/{memory_id}")
        return result.get("status_code") == 200

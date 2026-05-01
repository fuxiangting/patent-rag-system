"""
Milvus向量存储实现
适用于大规模专利数据的向量检索
"""
import logging
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass
import numpy as np

try:
    from pymilvus import (
        connections,
        Collection,
        CollectionSchema,
        FieldSchema,
        DataType,
        utility
    )
    MILVUS_AVAILABLE = True
except ImportError:
    MILVUS_AVAILABLE = False
    logging.warning("pymilvus未安装，请运行: pip install pymilvus")

logger = logging.getLogger(__name__)


@dataclass
class MilvusConfig:
    """Milvus配置"""
    host: str = "localhost"
    port: int = 19530
    collection_name: str = "patents"
    alias: str = "default"
    dim: int = 1024  # bge-large-zh-v1.5向量维度
    
    # 索引配置
    metric_type: str = "IP"
    index_type: str = "IVF_FLAT"
    nlist: int = 4096
    
    # 搜索配置
    nprobe: int = 64
    
    # 分片配置
    shards_num: int = 2
    consistency_level: str = "Strong"


class MilvusVectorStore:
    """Milvus向量存储"""
    
    def __init__(self, config: MilvusConfig):
        """
        初始化Milvus向量存储
        
        Args:
            config: Milvus配置
        """
        if not MILVUS_AVAILABLE:
            raise ImportError("pymilvus未安装，请运行: pip install pymilvus")
        
        self.config = config
        self.collection: Optional[Collection] = None
        self._connected = False
        
        # 连接Milvus
        self._connect()
        
        # 创建或加载集合
        self._init_collection()
        
        logger.info(f"Milvus向量存储初始化完成: {config.collection_name}")
    
    def _connect(self):
        """连接Milvus服务器"""
        try:
            connections.connect(
                alias=self.config.alias,
                host=self.config.host,
                port=self.config.port
            )
            self._connected = True
            logger.info(f"成功连接Milvus: {self.config.host}:{self.config.port}")
        except Exception as e:
            logger.error(f"连接Milvus失败: {e}")
            raise
    
    def _init_collection(self):
        """初始化集合"""
        collection_name = self.config.collection_name
        
        # 检查集合是否存在
        if utility.has_collection(collection_name):
            logger.info(f"加载已存在的集合: {collection_name}")
            self.collection = Collection(collection_name)
        else:
            logger.info(f"创建新集合: {collection_name}")
            self._create_collection()
        
        # 加载集合到内存
        self.collection.load()
        logger.info(f"集合已加载到内存，向量数量: {self.collection.num_entities}")
    
    def _create_collection(self):
        """创建集合"""
        # 定义字段
        fields = [
            FieldSchema(name="id", dtype=DataType.VARCHAR, max_length=64, is_primary=True, auto_id=False),
            FieldSchema(name="patent_id", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="chunk_id", dtype=DataType.INT64),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.config.dim),
            FieldSchema(name="ipc_class", dtype=DataType.VARCHAR, max_length=20),
            FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=512),
            FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name="applicant", dtype=DataType.VARCHAR, max_length=256),
            FieldSchema(name="filing_date", dtype=DataType.INT64),  # 时间戳
        ]
        
        # 创建schema
        schema = CollectionSchema(
            fields=fields,
            description="专利向量索引集合",
            enable_dynamic_field=True
        )
        
        # 创建集合
        self.collection = Collection(
            name=self.config.collection_name,
            schema=schema,
            shards_num=self.config.shards_num,
            consistency_level=self.config.consistency_level
        )
        
        # 创建索引
        self._create_index()
        
        logger.info(f"集合创建成功: {self.config.collection_name}")
    
    def _create_index(self):
        """创建向量索引"""
        index_params = {
            "metric_type": self.config.metric_type,
            "index_type": self.config.index_type,
            "params": {"nlist": self.config.nlist}
        }
        
        self.collection.create_index(
            field_name="embedding",
            index_params=index_params
        )
        
        logger.info(f"索引创建成功: {self.config.index_type}, nlist={self.config.nlist}")
    
    def insert(
        self,
        ids: List[str],
        patent_ids: List[str],
        chunk_ids: List[int],
        embeddings: np.ndarray,
        metadata: List[Dict[str, Any]]
    ) -> int:
        """
        插入向量数据
        
        Args:
            ids: 文档ID列表
            patent_ids: 专利ID列表
            chunk_ids: 块ID列表
            embeddings: 向量数组 (n, dim)
            metadata: 元数据列表
            
        Returns:
            插入数量
        """
        if len(ids) == 0:
            return 0
        
        # 准备数据
        data = [
            ids,
            patent_ids,
            chunk_ids,
            embeddings.tolist(),
            [m.get("ipc_class", "") for m in metadata],
            [m.get("title", "")[:512] for m in metadata],
            [m.get("content", "")[:65535] for m in metadata],
            [m.get("applicant", "")[:256] for m in metadata],
            [m.get("filing_date", 0) for m in metadata],
        ]
        
        # 插入数据
        try:
            result = self.collection.insert(data)
            self.collection.flush()
            logger.info(f"成功插入 {len(ids)} 条向量数据")
            return len(ids)
        except Exception as e:
            logger.error(f"插入数据失败: {e}")
            raise
    
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        ipc_filter: Optional[str] = None,
        nprobe: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        向量检索
        
        Args:
            query_embedding: 查询向量 (dim,)
            top_k: 返回数量
            ipc_filter: IPC分类过滤（如 "H01M"）
            nprobe: 搜索的聚类数量
            
        Returns:
            检索结果列表
        """
        if not self._connected or self.collection is None:
            raise RuntimeError("Milvus未连接")
        
        # 搜索参数
        search_params = {
            "metric_type": self.config.metric_type,
            "params": {"nprobe": nprobe or self.config.nprobe}
        }
        
        # 构建过滤表达式
        expr = None
        if ipc_filter:
            expr = f'ipc_class like "{ipc_filter}%"'
        
        # 执行搜索
        results = self.collection.search(
            data=[query_embedding.tolist()],
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            expr=expr,
            output_fields=["patent_id", "chunk_id", "ipc_class", "title", "content", "applicant", "filing_date"]
        )
        
        # 解析结果
        search_results = []
        for hits in results:
            for hit in hits:
                search_results.append({
                    "id": hit.id,
                    "distance": hit.distance,
                    "patent_id": hit.entity.get("patent_id"),
                    "chunk_id": hit.entity.get("chunk_id"),
                    "ipc_class": hit.entity.get("ipc_class"),
                    "title": hit.entity.get("title"),
                    "content": hit.entity.get("content"),
                    "applicant": hit.entity.get("applicant"),
                    "filing_date": hit.entity.get("filing_date"),
                })
        
        return search_results
    
    def batch_search(
        self,
        query_embeddings: np.ndarray,
        top_k: int = 10,
        ipc_filter: Optional[str] = None
    ) -> List[List[Dict[str, Any]]]:
        """
        批量向量检索
        
        Args:
            query_embeddings: 查询向量数组 (n, dim)
            top_k: 返回数量
            ipc_filter: IPC分类过滤
            
        Returns:
            检索结果列表的列表
        """
        if not self._connected or self.collection is None:
            raise RuntimeError("Milvus未连接")
        
        # 搜索参数
        search_params = {
            "metric_type": self.config.metric_type,
            "params": {"nprobe": self.config.nprobe}
        }
        
        # 构建过滤表达式
        expr = None
        if ipc_filter:
            expr = f'ipc_class like "{ipc_filter}%"'
        
        # 执行搜索
        results = self.collection.search(
            data=query_embeddings.tolist(),
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            expr=expr,
            output_fields=["patent_id", "chunk_id", "ipc_class", "title", "content"]
        )
        
        # 解析结果
        all_results = []
        for hits in results:
            batch_results = []
            for hit in hits:
                batch_results.append({
                    "id": hit.id,
                    "distance": hit.distance,
                    "patent_id": hit.entity.get("patent_id"),
                    "chunk_id": hit.entity.get("chunk_id"),
                    "ipc_class": hit.entity.get("ipc_class"),
                    "title": hit.entity.get("title"),
                    "content": hit.entity.get("content"),
                })
            all_results.append(batch_results)
        
        return all_results
    
    def delete(self, ids: List[str]) -> int:
        """
        删除向量数据
        
        Args:
            ids: 要删除的ID列表
            
        Returns:
            删除数量
        """
        if len(ids) == 0:
            return 0
        
        # 构建删除表达式
        expr = f'id in {ids}'
        
        try:
            result = self.collection.delete(expr)
            self.collection.flush()
            logger.info(f"成功删除 {len(ids)} 条向量数据")
            return len(ids)
        except Exception as e:
            logger.error(f"删除数据失败: {e}")
            raise
    
    def delete_by_patent(self, patent_id: str) -> int:
        """
        删除指定专利的所有向量
        
        Args:
            patent_id: 专利ID
            
        Returns:
            删除数量
        """
        expr = f'patent_id == "{patent_id}"'
        
        try:
            # 先获取数量
            count = self.collection.query(expr=expr, output_fields=["id"])
            num = len(count)
            
            # 删除
            self.collection.delete(expr)
            self.collection.flush()
            
            logger.info(f"成功删除专利 {patent_id} 的 {num} 条向量数据")
            return num
        except Exception as e:
            logger.error(f"删除专利数据失败: {e}")
            raise
    
    def get_stats(self) -> Dict[str, Any]:
        """
        获取统计信息
        
        Returns:
            统计信息字典
        """
        if not self._connected or self.collection is None:
            return {}
        
        return {
            "collection_name": self.config.collection_name,
            "num_entities": self.collection.num_entities,
            "index_type": self.config.index_type,
            "metric_type": self.config.metric_type,
        }
    
    def drop(self):
        """删除集合"""
        if utility.has_collection(self.config.collection_name):
            utility.drop_collection(self.config.collection_name)
            logger.info(f"集合已删除: {self.config.collection_name}")
    
    def close(self):
        """关闭连接"""
        if self._connected:
            connections.disconnect(self.config.alias)
            self._connected = False
            logger.info("Milvus连接已关闭")


class MilvusShardedStore:
    """
    分片Milvus存储
    按IPC分类创建多个集合，支持大规模数据
    """
    
    def __init__(self, config: MilvusConfig, ipc_classes: List[str]):
        """
        初始化分片存储
        
        Args:
            config: Milvus配置
            ipc_classes: IPC分类列表
        """
        self.config = config
        self.ipc_classes = ipc_classes
        
        # 为每个IPC分类创建一个存储实例
        self.shards: Dict[str, MilvusVectorStore] = {}
        
        # 默认存储（未分类数据）
        self.default_store = MilvusVectorStore(config)
        
        logger.info(f"分片存储初始化完成，IPC分类: {ipc_classes}")
    
    def _get_shard_name(self, ipc_class: str) -> str:
        """获取分片集合名称"""
        # 提取IPC主分类（如 H01M -> H01）
        main_class = ipc_class[:3] if len(ipc_class) >= 3 else ipc_class
        return f"{self.config.collection_name}_{main_class}"
    
    def _get_or_create_shard(self, ipc_class: str) -> MilvusVectorStore:
        """获取或创建分片"""
        shard_name = self._get_shard_name(ipc_class)
        
        if shard_name not in self.shards:
            # 创建新的分片配置
            shard_config = MilvusConfig(
                host=self.config.host,
                port=self.config.port,
                collection_name=shard_name,
                dim=self.config.dim,
                metric_type=self.config.metric_type,
                index_type=self.config.index_type,
                nlist=self.config.nlist,
                nprobe=self.config.nprobe,
            )
            self.shards[shard_name] = MilvusVectorStore(shard_config)
        
        return self.shards[shard_name]
    
    def insert(
        self,
        ids: List[str],
        patent_ids: List[str],
        chunk_ids: List[int],
        embeddings: np.ndarray,
        metadata: List[Dict[str, Any]]
    ) -> int:
        """
        插入数据到对应分片
        
        Args:
            同MilvusVectorStore.insert
            
        Returns:
            插入数量
        """
        total_inserted = 0
        
        # 按IPC分类分组
        ipc_groups: Dict[str, Dict] = {}
        
        for i, m in enumerate(metadata):
            ipc = m.get("ipc_class", "")
            shard_name = self._get_shard_name(ipc) if ipc else "default"
            
            if shard_name not in ipc_groups:
                ipc_groups[shard_name] = {
                    "ids": [],
                    "patent_ids": [],
                    "chunk_ids": [],
                    "embeddings": [],
                    "metadata": [],
                }
            
            ipc_groups[shard_name]["ids"].append(ids[i])
            ipc_groups[shard_name]["patent_ids"].append(patent_ids[i])
            ipc_groups[shard_name]["chunk_ids"].append(chunk_ids[i])
            ipc_groups[shard_name]["embeddings"].append(embeddings[i])
            ipc_groups[shard_name]["metadata"].append(m)
        
        # 插入到各分片
        for shard_name, group_data in ipc_groups.items():
            if shard_name == "default":
                store = self.default_store
            else:
                store = self._get_or_create_shard(group_data["metadata"][0].get("ipc_class", ""))
            
            inserted = store.insert(
                ids=group_data["ids"],
                patent_ids=group_data["patent_ids"],
                chunk_ids=group_data["chunk_ids"],
                embeddings=np.array(group_data["embeddings"]),
                metadata=group_data["metadata"]
            )
            total_inserted += inserted
        
        return total_inserted
    
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        ipc_classes: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        在指定IPC分片中检索
        
        Args:
            query_embedding: 查询向量
            top_k: 返回数量
            ipc_classes: IPC分类列表（指定要搜索的分片）
            
        Returns:
            检索结果
        """
        all_results = []
        
        if ipc_classes is None or len(ipc_classes) == 0:
            # 搜索所有分片
            # 先搜索默认存储
            all_results.extend(self.default_store.search(query_embedding, top_k * 2))
            
            # 搜索所有已知分片
            for shard in self.shards.values():
                all_results.extend(shard.search(query_embedding, top_k))
        else:
            # 只搜索指定IPC分片
            for ipc in ipc_classes:
                shard_name = self._get_shard_name(ipc)
                if shard_name in self.shards:
                    all_results.extend(self.shards[shard_name].search(query_embedding, top_k))
                else:
                    # 在默认存储中搜索
                    all_results.extend(self.default_store.search(
                        query_embedding, top_k, ipc_filter=ipc
                    ))
        
        # 按距离排序，返回top_k
        all_results.sort(key=lambda x: x["distance"], reverse=True)
        return all_results[:top_k]
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        stats = {
            "default": self.default_store.get_stats(),
            "shards": {}
        }
        
        for name, shard in self.shards.items():
            stats["shards"][name] = shard.get_stats()
        
        return stats
    
    def close(self):
        """关闭所有连接"""
        self.default_store.close()
        for shard in self.shards.values():
            shard.close()
        
        logger.info("所有Milvus连接已关闭")

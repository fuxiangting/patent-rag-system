"""
配置管理模块
"""
import os
import yaml
from pathlib import Path
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
from dotenv import load_dotenv


@dataclass
class ServerConfig:
    """服务配置"""
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 4
    timeout: int = 60
    cors_origins: List[str] = field(default_factory=lambda: ["*"])
    debug: bool = False


@dataclass
class EmbeddingConfig:
    """嵌入模型配置"""
    model: str = "BAAI/bge-large-zh-v1.5"
    device: str = "cuda"
    batch_size: int = 32
    max_length: int = 512
    cache_enabled: bool = True
    cache_size: int = 10000
    normalize: bool = True


@dataclass
class RetrievalConfig:
    """检索配置"""
    dense_weight: float = 0.7
    sparse_weight: float = 0.3
    top_k: int = 50
    rerank_top_n: int = 10
    query_cache_size: int = 1000
    result_cache_ttl: int = 3600


@dataclass
class RerankerConfig:
    """重排序配置"""
    model: str = "BAAI/bge-reranker-v2-m3"
    device: str = "cuda"
    batch_size: int = 16
    top_n: int = 10


@dataclass
class GraphConfig:
    """工作流配置"""
    max_retries: int = 3
    relevance_threshold: float = 0.7
    hallucination_threshold: float = 0.8
    enable_ipc_routing: bool = True
    enable_rerank: bool = True
    enable_relevance_check: bool = True
    enable_hallucination_check: bool = True
    timeout: int = 30


@dataclass
class VectorStoreConfig:
    """向量库配置"""
    type: str = "faiss"
    index_path: str = "./data/indexes"


@dataclass
class LLMConfig:
    """LLM配置"""
    provider: str = "openai"
    model: str = "gpt-3.5-turbo"
    temperature: float = 0.7
    max_tokens: int = 2000
    api_key: Optional[str] = None
    base_url: Optional[str] = None


@dataclass
class LoggingConfig:
    """日志配置"""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file: Optional[str] = None
    max_size: int = 100  # MB
    backup_count: int = 5
    console: bool = True


@dataclass
class MonitoringConfig:
    """监控配置"""
    enabled: bool = True
    prometheus_port: int = 9090
    metrics_prefix: str = "patent_rag"


@dataclass
class MemoryConfig:
    """记忆存储配置
    
    提供跨会话记忆持久化功能，支持：
    - 百炼记忆库（阿里云百炼服务）
    - 本地SQLite存储（降级方案）
    
    默认关闭，需要用户主动开启。
    """
    # 开关
    enabled: bool = False
    
    # 存储后端：bailian / local / none
    backend: str = "none"
    
    # 百炼配置
    bailian: Dict = field(default_factory=lambda: {
        "api_key": None,
        "endpoint": "https://bailian.aliyuncs.com",
        "namespace": "patent-rag"
    })
    
    # 本地存储配置
    local: Dict = field(default_factory=lambda: {
        "db_path": "./data/memory.db"
    })
    
    # 记忆保留天数
    ttl_days: int = 30
    
    # 相似度阈值（用于判断是否直接返回缓存结果）
    similarity_threshold: float = 0.9


@dataclass
class CacheConfig:
    """多级缓存配置"""
    # 开关
    enabled: bool = True
    
    # L1内存缓存配置
    l1_enabled: bool = True
    l1_max_size: int = 1000
    l1_ttl: int = 300  # 5分钟
    
    # L2 Redis缓存配置
    l2_enabled: bool = True
    l2_host: str = "localhost"
    l2_port: int = 6379
    l2_db: int = 0
    l2_password: Optional[str] = None
    l2_ttl: int = 3600  # 1小时
    l2_timeout: int = 5  # 连接超时(秒)
    
    # L3磁盘缓存配置
    l3_enabled: bool = True
    l3_cache_dir: str = "./data/cache"
    l3_max_size_mb: int = 500
    l3_ttl: int = 86400  # 24小时
    
    # 语义缓存配置（可选）
    semantic_cache_enabled: bool = False
    semantic_similarity_threshold: float = 0.95
    
    # 统计开关
    stats_enabled: bool = True


@dataclass
class DomainConfig:
    """领域配置"""
    domain: str
    name: str
    description: str
    keywords: List[str] = field(default_factory=list)
    ipc_classes: Dict[str, str] = field(default_factory=dict)
    term_weights: Dict[str, float] = field(default_factory=dict)
    synonyms: Dict[str, List[str]] = field(default_factory=dict)
    formula_patterns: List[str] = field(default_factory=list)


@dataclass
class Config:
    """主配置类"""
    server: ServerConfig = field(default_factory=ServerConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    reranker: RerankerConfig = field(default_factory=RerankerConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    vector_store: VectorStoreConfig = field(default_factory=VectorStoreConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    monitoring: MonitoringConfig = field(default_factory=MonitoringConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    domains: Dict[str, DomainConfig] = field(default_factory=dict)
    
    @classmethod
    def load(cls, config_path: str = "config/default.yaml") -> "Config":
        """加载配置文件"""
        # 加载环境变量
        load_dotenv()
        
        # 读取YAML配置
        config_file = Path(config_path)
        if not config_file.exists():
            print(f"⚠️  配置文件不存在: {config_path}，使用默认配置")
            return cls()
        
        with open(config_file, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f) or {}
        
        # 解析配置
        config = cls()
        
        # 服务配置
        if 'server' in config_dict:
            config.server = ServerConfig(**config_dict['server'])
        
        # 嵌入配置
        if 'embedding' in config_dict:
            emb_dict = config_dict['embedding']
            # 从环境变量读取device
            if 'device' not in emb_dict:
                emb_dict['device'] = os.getenv('EMBEDDING_DEVICE', 'cuda')
            config.embedding = EmbeddingConfig(**emb_dict)
        
        # 检索配置
        if 'retrieval' in config_dict:
            retrieval_dict = config_dict['retrieval'].copy()
            # 移除嵌套配置（如bm25）
            retrieval_dict = {k: v for k, v in retrieval_dict.items()
                            if not isinstance(v, dict)}
            config.retrieval = RetrievalConfig(**retrieval_dict)
        
        # 重排序配置
        if 'reranker' in config_dict:
            config.reranker = RerankerConfig(**config_dict['reranker'])
        
        # 工作流配置
        if 'graph' in config_dict:
            config.graph = GraphConfig(**config_dict['graph'])
        
        # 向量库配置
        if 'vector_store' in config_dict:
            vs_dict = config_dict['vector_store'].copy()
            # 移除嵌套配置
            vs_dict = {k: v for k, v in vs_dict.items() 
                      if not isinstance(v, dict)}
            config.vector_store = VectorStoreConfig(**vs_dict)
        
        # LLM配置
        if 'llm' in config_dict:
            llm_dict = config_dict['llm'].copy()
            # 从环境变量读取API密钥
            if 'api_key' in llm_dict and str(llm_dict.get('api_key', '')).startswith('${'):
                llm_dict['api_key'] = os.getenv('OPENAI_API_KEY')
            # 移除嵌套配置（如local）
            llm_dict = {k: v for k, v in llm_dict.items()
                       if not isinstance(v, dict)}
            config.llm = LLMConfig(**llm_dict)
        
        # 日志配置
        if 'logging' in config_dict:
            logging_dict = config_dict['logging'].copy()
            # 移除嵌套配置
            logging_dict = {k: v for k, v in logging_dict.items()
                          if not isinstance(v, dict)}
            config.logging = LoggingConfig(**logging_dict)
        
        # 监控配置
        if 'monitoring' in config_dict:
            config.monitoring = MonitoringConfig(**config_dict['monitoring'])
        
        # 缓存配置
        if 'cache' in config_dict:
            cache_dict = config_dict['cache'].copy()
            # 从环境变量读取Redis密码
            if cache_dict.get('l2_password', '').startswith('${'):
                cache_dict['l2_password'] = os.getenv('REDIS_PASSWORD')
            config.cache = CacheConfig(**cache_dict)
        
        # 记忆配置
        if 'memory' in config_dict:
            memory_dict = config_dict['memory'].copy()
            
            # 处理百炼配置
            if 'bailian' in memory_dict:
                bailian_dict = memory_dict['bailian'].copy()
                # 从环境变量读取API Key
                if bailian_dict.get('api_key', '').startswith('${'):
                    bailian_dict['api_key'] = os.getenv('BAILIAN_API_KEY')
                memory_dict['bailian'] = bailian_dict
            
            config.memory = MemoryConfig(**memory_dict)
        
        # 加载领域配置
        if 'domains' in config_dict:
            for domain_info in config_dict['domains']:
                if domain_info.get('enabled', True):
                    domain_path = domain_info.get('config')
                    if domain_path and Path(domain_path).exists():
                        domain_config = cls._load_domain_config(domain_path)
                        if domain_config:
                            config.domains[domain_config.domain] = domain_config
        
        return config
    
    @staticmethod
    def _load_domain_config(path: str) -> Optional[DomainConfig]:
        """加载领域配置"""
        try:
            with open(path, 'r', encoding='utf-8') as f:
                domain_dict = yaml.safe_load(f)
            
            return DomainConfig(
                domain=domain_dict.get('domain', ''),
                name=domain_dict.get('name', ''),
                description=domain_dict.get('description', ''),
                keywords=domain_dict.get('keywords', []),
                ipc_classes=domain_dict.get('ipc_classes', {}),
                term_weights=domain_dict.get('term_weights', {}),
                synonyms=domain_dict.get('synonyms', {}),
                formula_patterns=domain_dict.get('formula_patterns', [])
            )
        except Exception as e:
            print(f"⚠️  加载领域配置失败 {path}: {e}")
            return None
    
    def get_domain_config(self, domain_name: str) -> Optional[DomainConfig]:
        """获取指定领域配置"""
        return self.domains.get(domain_name)

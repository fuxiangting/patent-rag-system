"""
FastAPI服务端点
"""
import logging
import time
from typing import List, Optional
from pathlib import Path

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.core.config import Config
from src.core.rag_system import PatentRAG

logger = logging.getLogger(__name__)

# 全局变量
rag_system: Optional[PatentRAG] = None
app_config: Optional[Config] = None


# ================================
# 请求/响应模型
# ================================

class SearchRequest(BaseModel):
    """检索请求"""
    query: str = Field(..., description="查询文本", min_length=1)
    top_k: int = Field(10, description="返回数量", ge=1, le=100)
    domain: Optional[str] = Field(None, description="领域: new_energy/new_material/biomed")
    ipc_classes: Optional[List[str]] = Field(None, description="IPC分类过滤")
    date_from: Optional[str] = Field(None, description="起始日期 YYYY-MM-DD")
    date_to: Optional[str] = Field(None, description="结束日期 YYYY-MM-DD")
    applicants: Optional[List[str]] = Field(None, description="申请人过滤")
    use_rerank: bool = Field(True, description="启用重排序")
    check_relevance: bool = Field(True, description="相关性校验")
    check_hallucination: bool = Field(True, description="幻觉检测")


class PatentResponse(BaseModel):
    """专利信息"""
    id: str
    title: str
    relevance: float
    snippet: str = ""
    ipc_class: str = ""
    applicant: str = ""
    date: str = ""


class SearchResponse(BaseModel):
    """检索响应"""
    answer: str
    patents: List[PatentResponse]
    metadata: dict


class IngestRequest(BaseModel):
    """导入请求"""
    file_path: str
    metadata: Optional[dict] = None


class BatchIngestRequest(BaseModel):
    """批量导入请求"""
    directory: str
    batch_size: int = 1000
    num_workers: int = 8


class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str
    version: str
    models_loaded: bool
    index_count: int


# ================================
# FastAPI应用
# ================================

def create_app(config: Config) -> FastAPI:
    """创建FastAPI应用"""
    app = FastAPI(
        title="专利智能检索RAG系统",
        description="专为新能源、新材料、生物医药领域打造的专利智能检索系统",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc"
    )
    
    # CORS中间件
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.server.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # 注册路由
    register_routes(app, config)
    
    return app


def register_routes(app: FastAPI, config: Config):
    """注册路由"""
    
    @app.on_event("startup")
    async def startup_event():
        """启动事件"""
        global rag_system, app_config
        
        logger.info("正在初始化系统...")
        
        app_config = config
        rag_system = PatentRAG(config=config)
        
        logger.info("系统初始化完成")
    
    @app.get("/", tags=["Root"])
    async def root():
        """根路径"""
        return {
            "name": "专利智能检索RAG系统",
            "version": "1.0.0",
            "docs": "/docs"
        }
    
    @app.get("/health", response_model=HealthResponse, tags=["System"])
    async def health_check():
        """健康检查"""
        if not rag_system:
            raise HTTPException(status_code=503, detail="系统未初始化")
        
        health = rag_system.health_check()
        stats = rag_system.get_stats()
        
        return HealthResponse(
            status="healthy",
            version="1.0.0",
            models_loaded=health["components"]["retriever"] == "healthy",
            index_count=stats["total_patents"]
        )
    
    @app.post("/api/search", response_model=SearchResponse, tags=["Search"])
    async def search(request: SearchRequest):
        """
        专利检索
        
        执行混合检索，返回相关专利和答案
        """
        if not rag_system:
            raise HTTPException(status_code=503, detail="系统未初始化")
        
        try:
            result = rag_system.search(
                query=request.query,
                top_k=request.top_k,
                domain=request.domain,
                ipc_classes=request.ipc_classes,
                date_from=request.date_from,
                date_to=request.date_to,
                applicants=request.applicants,
                use_rerank=request.use_rerank,
                check_relevance=request.check_relevance,
                check_hallucination=request.check_hallucination
            )
            
            patents = [
                PatentResponse(
                    id=p.id,
                    title=p.title,
                    relevance=p.relevance,
                    snippet=p.snippet,
                    ipc_class=p.ipc_class,
                    applicant=p.applicant,
                    date=p.date
                )
                for p in result.patents
            ]
            
            return SearchResponse(
                answer=result.answer,
                patents=patents,
                metadata=result.metadata
            )
            
        except Exception as e:
            logger.error(f"检索失败: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.post("/api/ingest", tags=["Ingest"])
    async def ingest(request: IngestRequest):
        """
        导入单个专利
        """
        if not rag_system:
            raise HTTPException(status_code=503, detail="系统未初始化")
        
        try:
            result = rag_system.ingest_file(
                file_path=request.file_path,
                metadata=request.metadata
            )
            
            return {
                "status": "success",
                "patent_id": result.get("id"),
                "vector_generated": True
            }
            
        except Exception as e:
            logger.error(f"导入失败: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.post("/api/batch/ingest", tags=["Ingest"])
    async def batch_ingest(request: BatchIngestRequest, background_tasks: BackgroundTasks):
        """
        批量导入专利
        """
        if not rag_system:
            raise HTTPException(status_code=503, detail="系统未初始化")
        
        # 后台执行
        task_id = f"ingest_{int(time.time())}"
        
        background_tasks.add_task(
            rag_system.ingest_directory,
            directory=request.directory,
            batch_size=request.batch_size,
            num_workers=request.num_workers
        )
        
        return {
            "task_id": task_id,
            "status": "running",
            "message": "批量导入任务已启动"
        }
    
    @app.get("/api/stats", tags=["System"])
    async def get_stats():
        """获取统计信息"""
        if not rag_system:
            raise HTTPException(status_code=503, detail="系统未初始化")
        
        return rag_system.get_stats()
    
    @app.exception_handler(HTTPException)
    async def http_exception_handler(request, exc):
        """HTTP异常处理"""
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.status_code,
                    "message": exc.detail
                }
            }
        )
    
    @app.exception_handler(Exception)
    async def general_exception_handler(request, exc):
        """通用异常处理"""
        logger.error(f"未处理的异常: {exc}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "INTERNAL_ERROR",
                    "message": "内部服务器错误"
                }
            }
        )


def start_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    workers: int = 4,
    config: Config = None,
    debug: bool = False
):
    """启动服务器"""
    import uvicorn
    
    app = create_app(config or Config())
    
    if debug:
        # 开发模式
        uvicorn.run(
            app,
            host=host,
            port=port,
            log_level="debug"
        )
    else:
        # 生产模式
        uvicorn.run(
            "src.api.server:app",
            host=host,
            port=port,
            workers=workers,
            log_level="info"
        )


# 创建模块级app对象供uvicorn使用
try:
    import os
    config_path = os.getenv("CONFIG_PATH", "config/default.yaml")
    _config = Config.load(config_path)
except Exception:
    _config = Config()

app = create_app(_config)

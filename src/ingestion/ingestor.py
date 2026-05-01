"""
专利数据导入器
"""
import os
import json
import logging
import time
from pathlib import Path
from typing import Dict, Any, List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

from src.core.config import Config
from src.core.rag_system import IngestStats

logger = logging.getLogger(__name__)


class PatentIngestor:
    """专利数据导入器"""
    
    def __init__(self, config: Config = None):
        self.config = config or Config.load()
        
        # 支持的文件格式
        self.supported_formats = {
            '.pdf': self._parse_pdf,
            '.xml': self._parse_xml,
            '.json': self._parse_json,
            '.txt': self._parse_txt
        }
        
        logger.info("专利导入器初始化完成")
    
    def ingest_file(
        self,
        file_path: str,
        metadata: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        导入单个专利文件
        
        Args:
            file_path: 文件路径
            metadata: 额外元数据
            
        Returns:
            导入结果
        """
        path = Path(file_path)
        
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        # 获取解析器
        ext = path.suffix.lower()
        if ext not in self.supported_formats:
            raise ValueError(f"不支持的文件格式: {ext}")
        
        parser = self.supported_formats[ext]
        
        # 解析文件
        logger.info(f"正在解析文件: {file_path}")
        patent_data = parser(path)
        
        # 合并元数据
        if metadata:
            patent_data.update(metadata)
        
        # 生成ID
        if not patent_data.get("id"):
            patent_data["id"] = path.stem
        
        logger.info(f"专利导入成功: {patent_data.get('id')}")
        
        return patent_data
    
    def ingest_directory(
        self,
        directory: str,
        batch_size: int = 1000,
        num_workers: int = 8
    ) -> IngestStats:
        """
        批量导入目录
        
        Args:
            directory: 目录路径
            batch_size: 批次大小
            num_workers: 并行进程数
            
        Returns:
            导入统计
        """
        start_time = time.time()
        stats = IngestStats()
        
        # 获取所有文件
        all_files = []
        for ext in self.supported_formats.keys():
            all_files.extend(Path(directory).rglob(f"*{ext}"))
        
        if not all_files:
            logger.warning(f"目录中没有找到支持的文件: {directory}")
            return stats
        
        logger.info(f"找到 {len(all_files)} 个文件，开始导入...")
        
        # 并行处理
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = {
                executor.submit(self.ingest_file, str(f)): f
                for f in all_files
            }
            
            for future in as_completed(futures):
                try:
                    result = future.result()
                    stats.success += 1
                except Exception as e:
                    logger.error(f"导入失败: {e}")
                    stats.failed += 1
        
        stats.time = time.time() - start_time
        
        logger.info(
            f"导入完成: 成功={stats.success}, 失败={stats.failed}, "
            f"耗时={stats.time:.2f}s"
        )
        
        return stats
    
    def _parse_pdf(self, path: Path) -> Dict[str, Any]:
        """解析PDF文件"""
        try:
            import fitz  # PyMuPDF
            
            doc = fitz.open(str(path))
            
            text = ""
            for page in doc:
                text += page.get_text()
            
            doc.close()
            
            return {
                "content": text,
                "source": str(path)
            }
            
        except Exception as e:
            logger.error(f"PDF解析失败: {e}")
            raise
    
    def _parse_xml(self, path: Path) -> Dict[str, Any]:
        """解析XML文件"""
        try:
            from lxml import etree
            
            tree = etree.parse(str(path))
            root = tree.getroot()
            
            # 提取基本信息（需要根据具体XML格式调整）
            def get_text(xpath):
                elem = root.find(xpath)
                return elem.text if elem is not None else ""
            
            return {
                "id": get_text(".//patent-number") or path.stem,
                "title": get_text(".//title"),
                "abstract": get_text(".//abstract"),
                "content": get_text(".//description"),
                "source": str(path)
            }
            
        except Exception as e:
            logger.error(f"XML解析失败: {e}")
            raise
    
    def _parse_json(self, path: Path) -> Dict[str, Any]:
        """解析JSON文件"""
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            return {
                "id": data.get("id", path.stem),
                "title": data.get("title", ""),
                "abstract": data.get("abstract", ""),
                "content": data.get("content", "") or data.get("description", ""),
                "ipc_class": data.get("ipc_class", ""),
                "applicant": data.get("applicant", ""),
                "date": data.get("date", ""),
                "source": str(path)
            }
            
        except Exception as e:
            logger.error(f"JSON解析失败: {e}")
            raise
    
    def _parse_txt(self, path: Path) -> Dict[str, Any]:
        """解析文本文件"""
        try:
            with open(path, 'r', encoding='utf-8') as f:
                text = f.read()
            
            # 简单的文本解析
            lines = text.split('\n')
            
            title = ""
            content = text
            
            # 尝试提取标题（第一行）
            if lines:
                title = lines[0].strip()
            
            return {
                "id": path.stem,
                "title": title,
                "content": content,
                "source": str(path)
            }
            
        except Exception as e:
            logger.error(f"文本解析失败: {e}")
            raise

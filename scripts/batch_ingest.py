#!/usr/bin/env python3
"""
批量导入脚本（支持断点续传）
"""
import argparse
import json
import sys
import time
from pathlib import Path
from tqdm import tqdm

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.config import Config
from src.ingestion.ingestor import PatentIngestor
from src.utils.logger import setup_logger


class BatchIngestor:
    """批量导入器（支持断点续传）"""
    
    def __init__(self, config: Config, checkpoint_dir: str = "./data/checkpoints"):
        self.config = config
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.progress_file = self.checkpoint_dir / "progress.json"
        self.progress = self._load_progress()
    
    def _load_progress(self) -> dict:
        """加载进度"""
        if self.progress_file.exists():
            with open(self.progress_file, 'r') as f:
                return json.load(f)
        return {
            "processed": [],
            "success": 0,
            "failed": 0
        }
    
    def _save_progress(self):
        """保存进度"""
        with open(self.progress_file, 'w') as f:
            json.dump(self.progress, f, indent=2)
    
    def ingest(
        self,
        data_dir: str,
        batch_size: int = 1000,
        num_workers: int = 8,
        resume: bool = True
    ):
        """
        批量导入
        
        Args:
            data_dir: 数据目录
            batch_size: 批次大小
            num_workers: 并行数
            resume: 是否断点续传
        """
        ingestor = PatentIngestor(self.config)
        
        # 获取所有文件
        all_files = []
        for ext in ['.pdf', '.xml', '.json', '.txt']:
            all_files.extend(Path(data_dir).rglob(f"*{ext}"))
        
        # 过滤已处理的文件
        if resume:
            processed_set = set(self.progress["processed"])
            files_to_process = [f for f in all_files if str(f) not in processed_set]
        else:
            files_to_process = all_files
        
        total = len(files_to_process)
        
        if total == 0:
            print("没有需要处理的文件")
            return
        
        print(f"\n总文件数: {len(all_files)}")
        print(f"已处理: {len(self.progress['processed'])}")
        print(f"待处理: {total}")
        print(f"\n开始导入...\n")
        
        # 处理文件
        with tqdm(total=total, desc="导入进度") as pbar:
            for i in range(0, len(files_to_process), batch_size):
                batch = files_to_process[i:i+batch_size]
                
                for file_path in batch:
                    try:
                        ingestor.ingest_file(str(file_path))
                        self.progress["success"] += 1
                        self.progress["processed"].append(str(file_path))
                    except Exception as e:
                        self.progress["failed"] += 1
                        print(f"\n失败: {file_path} - {e}")
                    
                    pbar.update(1)
                
                # 保存进度
                self._save_progress()
        
        # 输出统计
        print("\n" + "="*60)
        print("导入完成")
        print("="*60)
        print(f"成功: {self.progress['success']}")
        print(f"失败: {self.progress['failed']}")
        print("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(description="批量专利导入工具")
    
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="专利数据目录"
    )
    
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="配置文件路径"
    )
    
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1000,
        help="批次大小"
    )
    
    parser.add_argument(
        "--num_workers",
        type=int,
        default=8,
        help="并行进程数"
    )
    
    parser.add_argument(
        "--resume",
        action="store_true",
        help="断点续传"
    )
    
    args = parser.parse_args()
    
    # 设置日志
    setup_logger(level="INFO")
    
    # 加载配置
    config = Config.load(args.config)
    
    # 批量导入
    batch_ingestor = BatchIngestor(config)
    batch_ingestor.ingest(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        resume=args.resume
    )


if __name__ == "__main__":
    main()

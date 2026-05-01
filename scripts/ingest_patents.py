#!/usr/bin/env python3
"""
专利数据导入脚本
"""
import argparse
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.config import Config
from src.ingestion.ingestor import PatentIngestor
from src.utils.logger import setup_logger


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="专利数据导入工具")
    
    parser.add_argument(
        "--data_dir",
        type=str,
        default="./data/sample_patents",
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
    
    args = parser.parse_args()
    
    # 设置日志
    setup_logger(level="INFO")
    
    # 加载配置
    config = Config.load(args.config)
    
    # 创建导入器
    ingestor = PatentIngestor(config)
    
    # 导入数据
    print(f"\n正在导入专利数据: {args.data_dir}")
    print(f"批次大小: {args.batch_size}, 并行进程数: {args.num_workers}\n")
    
    stats = ingestor.ingest_directory(
        directory=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    # 输出统计
    print("\n" + "="*60)
    print("导入完成")
    print("="*60)
    print(f"成功: {stats.success}")
    print(f"失败: {stats.failed}")
    print(f"总耗时: {stats.time:.2f}s")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()

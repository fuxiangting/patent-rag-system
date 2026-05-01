"""
专利智能检索RAG系统 - 主入口
"""
import os
import sys
import argparse
import logging
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.api.server import start_server
from src.core.config import Config
from src.core.rag_system import PatentRAG
from src.utils.logger import setup_logger

logger = logging.getLogger(__name__)


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='专利智能检索RAG系统',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 启动API服务
  python -m src.main --mode server --port 8000
  
  # 启动CLI交互模式
  python -m src.main --mode cli
  
  # 导入专利数据
  python -m src.main --mode ingest --data_dir ./data/patents
        """
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        default='server',
        choices=['server', 'cli', 'ingest'],
        help='运行模式: server(API服务), cli(命令行交互), ingest(数据导入)'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config/default.yaml',
        help='配置文件路径'
    )
    
    parser.add_argument(
        '--host',
        type=str,
        default='0.0.0.0',
        help='API服务主机地址'
    )
    
    parser.add_argument(
        '--port',
        type=int,
        default=8000,
        help='API服务端口'
    )
    
    parser.add_argument(
        '--workers',
        type=int,
        default=4,
        help='API服务工作进程数'
    )
    
    parser.add_argument(
        '--data_dir',
        type=str,
        help='数据目录（ingest模式）'
    )
    
    parser.add_argument(
        '--debug',
        action='store_true',
        help='开启调试模式'
    )
    
    return parser.parse_args()


def run_server(config: Config, args):
    """启动API服务"""
    logger.info("正在启动API服务...")
    logger.info(f"服务地址: http://{args.host}:{args.port}")
    logger.info(f"API文档: http://{args.host}:{args.port}/docs")
    
    start_server(
        host=args.host,
        port=args.port,
        workers=args.workers,
        config=config,
        debug=args.debug
    )


def run_cli(config: Config):
    """启动命令行交互模式"""
    logger.info("正在启动CLI模式...")
    
    print("\n" + "="*50)
    print("   专利智能检索RAG系统 v1.0.0")
    print("="*50)
    print("\n请输入查询（输入 'quit' 或 'exit' 退出）:\n")
    
    # 初始化RAG系统
    rag = PatentRAG(config=config)
    
    while True:
        try:
            query = input(">>> ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("\n感谢使用！")
                break
            
            if not query:
                continue
            
            print("\n🔍 正在检索...")
            
            # 执行检索
            result = rag.search(query)
            
            # 显示结果
            print(f"\n📋 答案:\n{result.answer}\n")
            
            print("📚 引用专利:")
            for i, patent in enumerate(result.patents, 1):
                print(f"  {i}. [{patent.id}] {patent.title}")
                print(f"     相关度: {patent.relevance:.2f}")
                if patent.applicant:
                    print(f"     申请人: {patent.applicant}")
                print()
            
            print("-" * 50 + "\n")
            
        except KeyboardInterrupt:
            print("\n\n感谢使用！")
            break
        except Exception as e:
            logger.error(f"查询出错: {e}", exc_info=True)
            print(f"\n❌ 错误: {str(e)}\n")


def run_ingest(config: Config, args):
    """运行数据导入"""
    if not args.data_dir:
        print("❌ 错误: 请指定 --data_dir 参数")
        return
    
    logger.info(f"正在导入数据: {args.data_dir}")
    
    from src.ingestion.ingestor import PatentIngestor
    
    ingestor = PatentIngestor(config=config)
    stats = ingestor.ingest_directory(args.data_dir)
    
    print(f"\n✅ 导入完成!")
    print(f"  成功: {stats.success}")
    print(f"  失败: {stats.failed}")
    print(f"  总耗时: {stats.time:.2f}s")


def main():
    """主函数"""
    args = parse_args()
    
    # 加载配置
    config = Config.load(args.config)
    
    # 设置日志
    setup_logger(
        level=config.logging.level,
        log_file=config.logging.file if hasattr(config.logging, 'file') else None
    )
    
    # 根据模式运行
    if args.mode == 'server':
        run_server(config, args)
    elif args.mode == 'cli':
        run_cli(config)
    elif args.mode == 'ingest':
        run_ingest(config, args)


if __name__ == '__main__':
    main()

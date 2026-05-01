#!/usr/bin/env python3
"""
专利RAG系统验证脚本
"""
import sys
import os
import time
import json
from pathlib import Path

# 添加项目路径
sys.path.insert(0, './用户上传/patent-rag-system-v3')

# 验证报告
report = {
    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    "steps": [],
    "results": {},
    "issues": [],
    "status": "running"
}

def log_step(name, status, details=""):
    """记录步骤结果"""
    step = {
        "name": name,
        "status": status,
        "details": details,
        "time": time.strftime("%H:%M:%S")
    }
    report["steps"].append(step)
    symbol = "✓" if status == "success" else "✗"
    print(f"[{symbol}] {name}: {details}")

def main():
    print("="*60)
    print("专利RAG系统验证")
    print("="*60)
    
    project_dir = Path("./用户上传/patent-rag-system-v3")
    
    # ========== 步骤1: 检查项目结构 ==========
    log_step("检查项目结构", "running")
    try:
        required_files = [
            "src/core/rag_system.py",
            "src/retrieval/hybrid_retriever.py",
            "src/ingestion/document_processor.py",
            "config/default.yaml",
            "data/real_patents"
        ]
        
        missing = []
        for f in required_files:
            if not (project_dir / f).exists():
                missing.append(f)
        
        if missing:
            log_step("检查项目结构", "failed", f"缺少文件: {missing}")
            report["issues"].append(f"缺少文件: {missing}")
        else:
            log_step("检查项目结构", "success", "所有核心文件存在")
    except Exception as e:
        log_step("检查项目结构", "failed", str(e))
        report["issues"].append(str(e))
    
    # ========== 步骤2: 检查数据文件 ==========
    log_step("检查专利数据", "running")
    try:
        data_dir = project_dir / "data/real_patents"
        json_files = list(data_dir.glob("*.json"))
        log_step("检查专利数据", "success", f"找到 {len(json_files)} 个专利文件")
        report["results"]["patent_count"] = len(json_files)
        
        # 读取一个样本
        sample_file = json_files[0]
        with open(sample_file, 'r', encoding='utf-8') as f:
            sample = json.load(f)
        log_step("读取样本专利", "success", f"专利ID: {sample.get('patent_id')}")
    except Exception as e:
        log_step("检查专利数据", "failed", str(e))
        report["issues"].append(str(e))
    
    # ========== 步骤3: 检查配置 ==========
    log_step("检查配置文件", "running")
    try:
        import yaml
        config_path = project_dir / "config/default.yaml"
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        log_step("检查配置文件", "success", 
                 f"嵌入模型: {config.get('embedding', {}).get('model', 'N/A')}")
        report["results"]["config"] = {
            "vector_store": config.get('vector_store', {}).get('type', 'N/A'),
            "embedding_model": config.get('embedding', {}).get('model', 'N/A'),
            "embedding_device": config.get('embedding', {}).get('device', 'N/A')
        }
    except Exception as e:
        log_step("检查配置文件", "failed", str(e))
        report["issues"].append(str(e))
    
    # ========== 步骤4: 检查依赖 ==========
    log_step("检查Python依赖", "running")
    dependencies = {
        "fastapi": "fastapi",
        "uvicorn": "uvicorn",
        "langchain": "langchain",
        "faiss": "faiss",
        "rank_bm25": "rank_bm25",
        "pydantic": "pydantic"
    }
    
    missing_deps = []
    for name, import_name in dependencies.items():
        try:
            __import__(import_name)
        except ImportError:
            missing_deps.append(name)
    
    if missing_deps:
        log_step("检查Python依赖", "partial", f"缺少: {missing_deps}")
        report["issues"].append(f"缺少依赖: {missing_deps}")
    else:
        log_step("检查Python依赖", "success", "所有核心依赖已安装")
    
    # 检查可选依赖
    optional_deps = {
        "sentence_transformers": "sentence-transformers",
        "transformers": "transformers",
        "torch": "torch"
    }
    
    optional_missing = []
    for name, import_name in optional_deps.items():
        try:
            __import__(import_name)
        except ImportError:
            optional_missing.append(name)
    
    if optional_missing:
        log_step("检查可选依赖", "warning", f"未安装: {optional_missing}")
        report["issues"].append(f"可选依赖未安装: {optional_missing}")
        report["results"]["optional_deps_missing"] = optional_missing
    else:
        log_step("检查可选依赖", "success", "所有可选依赖已安装")
    
    # ========== 步骤5: 尝试初始化核心组件 ==========
    log_step("初始化RAG系统", "running")
    try:
        from src.core.config import Config
        from src.core.rag_system import PatentRAG
        
        config = Config.load(str(project_dir / "config/default.yaml"))
        rag = PatentRAG(config=config)
        
        log_step("初始化RAG系统", "success", "RAG系统已初始化")
        report["results"]["rag_initialized"] = True
    except Exception as e:
        log_step("初始化RAG系统", "failed", str(e))
        report["issues"].append(f"RAG初始化失败: {str(e)}")
        report["results"]["rag_initialized"] = False
    
    # ========== 步骤6: 检查索引文件 ==========
    log_step("检查向量索引", "running")
    try:
        index_dir = project_dir / "data/indices"
        if index_dir.exists():
            index_files = list(index_dir.glob("*"))
            log_step("检查向量索引", "success", f"索引目录存在，包含 {len(index_files)} 个文件")
            report["results"]["index_files"] = [f.name for f in index_files[:5]]
        else:
            log_step("检查向量索引", "warning", "索引目录不存在，需要导入数据")
    except Exception as e:
        log_step("检查向量索引", "failed", str(e))
        report["issues"].append(str(e))
    
    # ========== 步骤7: 检查测试文件 ==========
    log_step("检查测试文件", "running")
    try:
        test_script = project_dir / "scripts/test_queries.py"
        if test_script.exists():
            log_step("检查测试文件", "success", "测试脚本存在")
            report["results"]["test_script_exists"] = True
        else:
            log_step("检查测试文件", "failed", "测试脚本不存在")
            report["issues"].append("测试脚本不存在")
    except Exception as e:
        log_step("检查测试文件", "failed", str(e))
        report["issues"].append(str(e))
    
    # ========== 生成报告 ==========
    print("\n" + "="*60)
    print("验证报告摘要")
    print("="*60)
    
    success_count = sum(1 for s in report["steps"] if s["status"] == "success")
    failed_count = sum(1 for s in report["steps"] if s["status"] == "failed")
    warning_count = sum(1 for s in report["steps"] if s["status"] in ["warning", "partial"])
    
    print(f"成功: {success_count}")
    print(f"失败: {failed_count}")
    print(f"警告: {warning_count}")
    
    if report["issues"]:
        print("\n发现的问题:")
        for i, issue in enumerate(report["issues"], 1):
            print(f"  {i}. {issue}")
    
    # 保存报告
    report_file = project_dir / "验证报告/VALIDATION_REPORT.md"
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(f"# 专利RAG系统验证报告\n\n")
        f.write(f"**验证时间**: {report['timestamp']}\n\n")
        f.write(f"## 执行摘要\n\n")
        f.write(f"- 成功步骤: {success_count}\n")
        f.write(f"- 失败步骤: {failed_count}\n")
        f.write(f"- 警告步骤: {warning_count}\n\n")
        
        f.write(f"## 数据概况\n\n")
        f.write(f"- 专利数据: {report['results'].get('patent_count', 'N/A')} 个文件\n")
        f.write(f"- 配置加载: {'成功' if 'config' in report['results'] else '失败'}\n\n")
        
        f.write(f"## 详细步骤\n\n")
        f.write("| 步骤 | 状态 | 详情 | 时间 |\n")
        f.write("|------|------|------|------|\n")
        for step in report["steps"]:
            f.write(f"| {step['name']} | {step['status']} | {step['details']} | {step['time']} |\n")
        
        if report["issues"]:
            f.write(f"\n## 发现的问题\n\n")
            for i, issue in enumerate(report["issues"], 1):
                f.write(f"{i}. {issue}\n")
    
    print(f"\n报告已保存: {report_file}")
    
    report["status"] = "completed"
    return 0 if failed_count == 0 else 1

if __name__ == "__main__":
    sys.exit(main())

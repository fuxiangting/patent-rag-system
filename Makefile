.PHONY: help install run test docker-build docker-run clean

help:
	@echo "专利智能检索RAG系统 - 命令帮助"
	@echo ""
	@echo "安装与运行："
	@echo "  make install       安装依赖"
	@echo "  make download      下载模型"
	@echo "  make run           启动服务"
	@echo "  make run-cli       启动CLI模式"
	@echo ""
	@echo "数据管理："
	@echo "  make ingest        导入示例数据"
	@echo "  make ingest-dir DIR=/path/to/patents  导入指定目录"
	@echo ""
	@echo "Docker："
	@echo "  make docker-build  构建Docker镜像"
	@echo "  make docker-run    运行Docker容器"
	@echo "  make docker-stop   停止容器"
	@echo ""
	@echo "开发："
	@echo "  make test          运行测试"
	@echo "  make lint          代码检查"
	@echo "  make format        代码格式化"
	@echo ""
	@echo "清理："
	@echo "  make clean         清理临时文件"
	@echo "  make clean-all     清理所有生成文件"

install:
	pip install -r requirements.txt

download:
	python scripts/download_models.py

run:
	python -m src.main --mode server

run-cli:
	python -m src.main --mode cli

ingest:
	python scripts/ingest_patents.py --data_dir ./data/sample_patents

ingest-dir:
	python scripts/ingest_patents.py --data_dir $(DIR)

docker-build:
	docker build -t patent-rag:latest .

docker-run:
	docker-compose up -d

docker-stop:
	docker-compose down

test:
	pytest tests/ -v

lint:
	flake8 src/ tests/

format:
	black src/ tests/

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf .pytest_cache/
	rm -rf .coverage

clean-all: clean
	rm -rf data/indexes/*
	rm -rf logs/*
	rm -rf .env

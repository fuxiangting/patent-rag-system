# 大规模部署指南

本文档说明如何在生产环境中部署和扩展专利智能检索系统。

## 系统要求

### 最低配置

- CPU: 4核
- 内存: 16GB
- 磁盘: 100GB SSD
- 网络: 100Mbps

### 推荐配置

- CPU: 8核+
- 内存: 32GB+
- 磁盘: 500GB NVMe SSD
- GPU: NVIDIA V100/A100
- 网络: 1Gbps

## Docker部署

### 单机部署

```bash
# 构建镜像
docker build -t patent-rag:latest .

# 运行容器
docker run -d \
  --name patent-rag \
  -p 8000:8000 \
  -e OPENAI_API_KEY=sk-xxx \
  -v ./data:/app/data \
  --gpus all \
  patent-rag:latest
```

### Docker Compose

```yaml
version: '3.8'

services:
  patent-rag:
    image: patent-rag:latest
    ports:
      - "8000:8000"
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - EMBEDDING_DEVICE=cuda
    volumes:
      - ./data:/app/data
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
```

## Kubernetes部署

### 1. 创建命名空间

```yaml
apiVersion: v1
kind: Namespace
metadata:
  name: patent-rag
```

### 2. 创建Secret

```yaml
apiVersion: v1
kind: Secret
metadata:
  name: patent-rag-secrets
  namespace: patent-rag
type: Opaque
stringData:
  openai-api-key: sk-xxxxxxxxxxxx
```

### 3. 创建Deployment

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: patent-rag
  namespace: patent-rag
spec:
  replicas: 3
  selector:
    matchLabels:
      app: patent-rag
  template:
    metadata:
      labels:
        app: patent-rag
    spec:
      containers:
      - name: patent-rag
        image: patent-rag:latest
        ports:
        - containerPort: 8000
        resources:
          requests:
            memory: "8Gi"
            cpu: "4"
          limits:
            memory: "16Gi"
            cpu: "8"
        env:
        - name: OPENAI_API_KEY
          valueFrom:
            secretKeyRef:
              name: patent-rag-secrets
              key: openai-api-key
        - name: EMBEDDING_DEVICE
          value: "cpu"
        volumeMounts:
        - name: data
          mountPath: /app/data
      volumes:
      - name: data
        persistentVolumeClaim:
          claimName: patent-rag-pvc
```

### 4. 创建Service

```yaml
apiVersion: v1
kind: Service
metadata:
  name: patent-rag-service
  namespace: patent-rag
spec:
  selector:
    app: patent-rag
  ports:
  - port: 80
    targetPort: 8000
  type: LoadBalancer
```

### 5. 创建HPA

```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: patent-rag-hpa
  namespace: patent-rag
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: patent-rag
  minReplicas: 2
  maxReplicas: 10
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
  - type: Resource
    resource:
      name: memory
      target:
        type: Utilization
        averageUtilization: 80
```

### 6. 部署

```bash
# 应用配置
kubectl apply -f kubernetes/

# 查看状态
kubectl get pods -n patent-rag

# 查看日志
kubectl logs -f deployment/patent-rag -n patent-rag
```

## 向量数据库部署

### Milvus集群部署

```yaml
# docker-compose-milvus.yml
version: '3.8'

services:
  etcd:
    image: quay.io/coreos/etcd:v3.5.5
    environment:
      - ETCD_AUTO_COMPACTION_MODE=revision
      - ETCD_AUTO_COMPACTION_RETENTION=1000
    volumes:
      - etcd-data:/etcd
    command: etcd -advertise-client-urls=http://127.0.0.1:2379 -listen-client-urls http://0.0.0.0:2379 --data-dir /etcd

  minio:
    image: minio/minio:RELEASE.2023-03-20T20-16-18Z
    environment:
      MINIO_ACCESS_KEY: minioadmin
      MINIO_SECRET_KEY: minioadmin
    volumes:
      - minio-data:/minio_data
    command: minio server /minio_data

  milvus:
    image: milvusdb/milvus:v2.3.3
    ports:
      - "19530:19530"
    environment:
      ETCD_ENDPOINTS: etcd:2379
      MINIO_ADDRESS: minio:9000
    volumes:
      - milvus-data:/var/lib/milvus
    command: ["milvus", "run", "standalone"]

volumes:
  etcd-data:
  minio-data:
  milvus-data:
```

## 性能优化

### 1. 嵌入优化

```yaml
# config/production.yaml
embedding:
  batch_size: 64
  device: cuda
  cache_enabled: true
  use_fp16: true
```

### 2. 检索优化

```yaml
retrieval:
  top_k: 100
  cache_size: 10000
  
vector_store:
  faiss:
    nlist: 8192
    nprobe: 128
```

### 3. 并发优化

```yaml
server:
  workers: 8
  
scaling:
  parallel_workers: 16
  batch_size: 2000
```

## 监控

### Prometheus监控

```yaml
# prometheus.yml
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'patent-rag'
    static_configs:
      - targets: ['patent-rag:9090']
```

### Grafana仪表板

导入预置的Grafana仪表板监控以下指标：

- 请求QPS
- 响应延迟
- 错误率
- 内存使用
- GPU使用率
- 向量索引大小

## 日志管理

### ELK Stack

```yaml
# filebeat.yml
filebeat.inputs:
- type: log
  paths:
    - /app/logs/*.log
  fields:
    app: patent-rag

output.elasticsearch:
  hosts: ["elasticsearch:9200"]
```

## 备份策略

### 数据备份

```bash
# 备份向量索引
tar -czf backup_$(date +%Y%m%d).tar.gz ./data/indexes

# 备份到S3
aws s3 cp backup_*.tar.gz s3://patent-rag-backup/
```

### 定时备份

```bash
# crontab -e
0 2 * * * /path/to/backup.sh
```

## 安全配置

### API认证

```python
# 添加API Key认证
from fastapi.security import APIKeyHeader
from fastapi import Security, HTTPException

api_key_header = APIKeyHeader(name="X-API-Key")

async def verify_api_key(api_key: str = Security(api_key_header)):
    if api_key != settings.API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API Key")
    return api_key
```

### HTTPS

```yaml
# nginx.conf
server {
    listen 443 ssl;
    server_name patent-rag.example.com;
    
    ssl_certificate /path/to/cert.pem;
    ssl_certificate_key /path/to/key.pem;
    
    location / {
        proxy_pass http://patent-rag:8000;
    }
}
```

## 故障恢复

### 健康检查

```bash
# Kubernetes健康检查
kubectl describe pod patent-rag-xxx
kubectl logs patent-rag-xxx

# 自动重启
kubectl rollout restart deployment/patent-rag
```

### 数据恢复

```bash
# 从备份恢复
aws s3 cp s3://patent-rag-backup/backup_20240320.tar.gz .
tar -xzf backup_20240320.tar.gz -C ./data/
```

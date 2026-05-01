"""
基础检索示例
"""
import requests
import json


def search_patents(query: str, top_k: int = 5):
    """
    使用API检索专利
    
    Args:
        query: 查询文本
        top_k: 返回数量
    """
    url = "http://localhost:8000/api/search"
    
    payload = {
        "query": query,
        "top_k": top_k
    }
    
    headers = {
        "Content-Type": "application/json"
    }
    
    response = requests.post(url, json=payload, headers=headers)
    
    if response.status_code == 200:
        result = response.json()
        return result
    else:
        print(f"请求失败: {response.status_code}")
        print(response.text)
        return None


def print_result(result: dict):
    """格式化打印结果"""
    print("\n" + "="*60)
    print(f"查询: {result['query']}")
    print("="*60)
    
    print(f"\n📋 答案:\n{result['answer']}\n")
    
    print("📚 引用专利:")
    for i, patent in enumerate(result['patents'], 1):
        print(f"\n  [{i}] {patent['id']}")
        print(f"  标题: {patent['title']}")
        print(f"  相关度: {patent['relevance']:.2f}")
        if patent.get('applicant'):
            print(f"  申请人: {patent['applicant']}")
    
    print("\n" + "="*60)
    print(f"元数据:")
    print(f"  总找到: {result['metadata']['total_found']}")
    print(f"  检索耗时: {result['metadata']['retrieval_time']:.2f}s")
    print("="*60 + "\n")


def main():
    """主函数"""
    # 示例查询
    queries = [
        "磷酸铁锂电池正极材料",
        "钙钛矿太阳能电池",
        "CRISPR基因编辑技术"
    ]
    
    for query in queries:
        print(f"\n正在检索: {query}")
        result = search_patents(query, top_k=5)
        
        if result:
            print_result(result)


if __name__ == "__main__":
    main()

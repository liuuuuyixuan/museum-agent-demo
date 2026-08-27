"""
检索测试脚本

加载 ChromaDB collection，运行预设测试问题，
验证知识库检索质量。

用法:
    python knowledge_base/query_test.py

前置条件: 先运行 build_kb.py 构建知识库。
"""
import sys
import io

# 修复 Windows 控制台编码问题
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import os
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# 配置（与 build_kb.py 保持一致）
# ============================================================

CHROMA_PATH = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "gdm_knowledge"

EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", "your-api-key-here")
EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BASE_URL", "https://api.siliconflow.cn/v1")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")

# ============================================================
# 测试问题集
# ============================================================

TEST_QUESTIONS = [
    # 基础信息类
    "广东省博物馆在哪里？怎么去？",
    "广东省博物馆的开放时间和门票政策是什么？",
    "广东省博物馆有哪些常设展览？",

    # 镇馆之宝类
    "广东省博物馆的镇馆之宝有哪些？",
    "千金猴王砚是什么？为什么叫这个名字？",

    # 具体文物类
    "金漆木雕大神龛有多高？有什么特色？",
    "南海Ⅰ号沉船出水了什么文物？",
    "广州港全景图是一幅什么样的画？",
    "墨龙图是谁画的？有什么特点？",

    # 展厅类
    "潮州木雕展厅有什么内容？",
    "广东历史文化陈列分为哪几个部分？",
    "自然资源展览有哪些展厅？",

    # 跨类别综合问题
    "广东省博物馆有哪些宋代文物？",
    "博物馆里有哪些和海洋相关的展品？",
    "端砚展览中最重要的展品是什么？",

    # 趣味知识类
    "海百合是植物还是动物？",
    "沧海龙吟琴有什么故事？",
    "广钟是什么？有什么特点？",
]


def load_collection():
    """加载 ChromaDB collection"""
    if not CHROMA_PATH.exists():
        print(f"❌ ChromaDB 路径不存在: {CHROMA_PATH}")
        print("   请先运行 build_kb.py 构建知识库")
        return None

    embedding_func = embedding_functions.OpenAIEmbeddingFunction(
        api_key=EMBEDDING_API_KEY,
        api_base=EMBEDDING_BASE_URL,
        model_name=EMBEDDING_MODEL,
    )

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))

    try:
        collection = client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=embedding_func,
        )
        return collection
    except Exception as e:
        print(f"❌ 无法获取 collection: {e}")
        return None


def run_tests(collection, top_k: int = 3, verbose: bool = False):
    """
    运行检索测试。

    Args:
        collection: ChromaDB collection
        top_k: 返回前 K 个结果
        verbose: 是否打印完整文档内容
    """
    print(f"\n{'='*70}")
    print(f"  检索测试（Top-{top_k}）")
    print(f"{'='*70}")

    results_summary = []

    for i, question in enumerate(TEST_QUESTIONS, 1):
        print(f"\n{'─'*70}")
        print(f"  [{i}/{len(TEST_QUESTIONS)}] 问: {question}")
        print(f"{'─'*70}")

        result = collection.query(
            query_texts=[question],
            n_results=top_k,
        )

        hit_ids = []
        for j, (doc_id, distance, doc_text, metadata) in enumerate(
            zip(result["ids"][0], result["distances"][0],
                result["documents"][0], result["metadatas"][0])
        ):
            relevance = "★" if distance < 0.5 else ("△" if distance < 0.8 else "?")
            name = metadata.get("name", doc_id)
            hit_ids.append(doc_id)

            if verbose:
                print(f"\n  [{relevance}] #{j+1} {name} (距离: {distance:.4f})")
                print(f"      类型: {metadata.get('type', 'N/A')}")
                print(f"      {doc_text[:300]}...")
            else:
                snippet = doc_text[:100].replace("\n", " ")
                print(f"  [{relevance}] #{j+1} {name} | {distance:.4f} | {snippet}...")

        results_summary.append({
            "question": question,
            "top_hit": hit_ids[0] if hit_ids else "NONE",
            "top_distance": result["distances"][0][0] if result["distances"][0] else 999,
        })

    # 总结
    print(f"\n{'='*70}")
    print(f"  检索质量总结")
    print(f"{'='*70}")
    good = sum(1 for r in results_summary if r["top_distance"] < 0.5)
    fair = sum(1 for r in results_summary if 0.5 <= r["top_distance"] < 0.8)
    poor = sum(1 for r in results_summary if r["top_distance"] >= 0.8)
    print(f"  ★ 高相关 (距离<0.5): {good}/{len(results_summary)}")
    print(f"  △ 中等相关 (0.5≤距离<0.8): {fair}/{len(results_summary)}")
    print(f"  ? 低相关 (距离≥0.8): {poor}/{len(results_summary)}")

    return results_summary


def interactive_search(collection):
    """交互式检索"""
    print(f"\n{'='*70}")
    print(f"  交互式检索模式（输入 'quit' 退出）")
    print(f"{'='*70}")

    while True:
        try:
            query = input("\n🔍 请输入问题: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  再见!")
            break

        if query.lower() in ("quit", "exit", "q", "退出"):
            print("  再见!")
            break
        if not query:
            continue

        result = collection.query(query_texts=[query], n_results=3)

        print()
        for j, (doc_id, distance, doc_text, metadata) in enumerate(
            zip(result["ids"][0], result["distances"][0],
                result["documents"][0], result["metadatas"][0])
        ):
            name = metadata.get("name", doc_id)
            print(f"  [{j+1}] {name}")
            print(f"      类型: {metadata.get('type', 'N/A')} | 距离: {distance:.4f}")
            print(f"      {doc_text[:200]}...")
            print()


def main():
    print("=" * 70)
    print("  广东省博物馆知识库 - 检索测试")
    print("=" * 70)

    # 加载知识库
    print("\n[1/2] 加载知识库...")
    collection = load_collection()
    if collection is None:
        return

    print(f"  ✓ 已加载 collection '{COLLECTION_NAME}'")
    print(f"  文档总数: {collection.count()}")

    # 运行自动化测试
    if EMBEDDING_API_KEY == "your-api-key-here":
        print("\n  ⚠ 未设置 EMBEDDING_API_KEY，无法运行检索测试。")
        print("  请设置环境变量后重试。")
        return

    print("\n[2/2] 运行检索测试...")
    run_tests(collection, top_k=3, verbose=False)

    # 交互式检索
    try:
        interactive_search(collection)
    except Exception:
        pass


if __name__ == "__main__":
    main()

"""
知识库构建脚本

读取结构化 JSON 知识数据 → 生成 chunk 文本 →
调用 Embedding API 向量化 → 存入 ChromaDB

用法:
    python knowledge_base/build_kb.py

环境变量（可选，也可在代码中直接修改）:
    EMBEDDING_API_KEY   API 密钥
    EMBEDDING_BASE_URL  API 地址（默认 SiliconFlow 免费端点）
    EMBEDDING_MODEL     模型名称（默认 BAAI/bge-m3）
"""
import sys
import io

# 修复 Windows 控制台编码问题
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import json
import os
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

from schema import MuseumInfo, ExhibitionHall, Artifact, VisitInfo, Person, CraftTechnique, MuseumService

load_dotenv()

# ============================================================
# 配置区 —— 按需修改
# ============================================================

# ChromaDB 存储路径
CHROMA_PATH = Path(__file__).parent / "chroma_db"

# Collection 名称
COLLECTION_NAME = "gdm_knowledge"

# Embedding 配置
# SiliconFlow 免费额度（推荐 MVP 使用）: https://siliconflow.cn
#   注册后在 API 密钥页面获取 key
#   模型: BAAI/bge-m3（免费，中文效果好）
# 其他可选:
#   DeepSeek:    base_url="https://api.deepseek.com/v1", model="deepseek-chat"
#   通义千问:     base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", "your-api-key-here")
EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BASE_URL", "https://api.siliconflow.cn/v1")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")

# 数据文件路径
DATA_DIR = Path(__file__).parent / "data"


def load_json(filename: str) -> dict | list:
    """加载 JSON 数据文件"""
    filepath = DATA_DIR / filename
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def build_chunks() -> list[dict]:
    """
    从 JSON 文件加载所有知识条目，生成 chunk 列表。
    每个 chunk 包含: id, text (用于 embedding), metadata (用于过滤)
    """
    chunks = []

    # 1. 博物馆信息 (1条)
    data = load_json("museum_info.json")
    item = MuseumInfo(**data)
    chunks.append({
        "id": item.id,
        "text": item.to_chunk_text(),
        "metadata": item.to_metadata(),
    })
    print(f"  ✓ 博物馆信息: {item.name}")

    # 2. 展厅信息 (5条)
    data = load_json("exhibitions.json")
    for hall_data in data:
        item = ExhibitionHall(**hall_data)
        chunks.append({
            "id": item.id,
            "text": item.to_chunk_text(),
            "metadata": item.to_metadata(),
        })
        print(f"  ✓ 展厅: {item.name}")

    # 3. 文物藏品 (15-20条)
    data = load_json("artifacts.json")
    for artifact_data in data:
        item = Artifact(**artifact_data)
        chunks.append({
            "id": item.id,
            "text": item.to_chunk_text(),
            "metadata": item.to_metadata(),
        })
        print(f"  ✓ 文物: {item.name} ({item.era})")

    # 4. 参观信息 (1条)
    data = load_json("visit_info.json")
    item = VisitInfo(**data)
    chunks.append({
        "id": item.id,
        "text": item.to_chunk_text(),
        "metadata": item.to_metadata(),
    })
    print(f"  ✓ 参观信息")

    # 5. 历史人物 (8-10条)
    data = load_json("persons.json")
    for person_data in data:
        item = Person(**person_data)
        chunks.append({
            "id": item.id,
            "text": item.to_chunk_text(),
            "metadata": item.to_metadata(),
        })
        print(f"  ✓ 人物: {item.name} ({item.era})")

    # 6. 工艺技法 (5-6条)
    data = load_json("crafts.json")
    for craft_data in data:
        item = CraftTechnique(**craft_data)
        chunks.append({
            "id": item.id,
            "text": item.to_chunk_text(),
            "metadata": item.to_metadata(),
        })
        print(f"  ✓ 工艺: {item.name}")

    # 7. 服务板块 (5条: 临展、教育、数字展厅、文创、建筑)
    data = load_json("services.json")
    for service_data in data:
        item = MuseumService(**service_data)
        chunks.append({
            "id": item.id,
            "text": item.to_chunk_text(),
            "metadata": item.to_metadata(),
        })
        print(f"  ✓ 服务: {item.name}")

    return chunks


def create_embedding_function():
    """
    创建 Embedding 函数。

    使用 OpenAI 兼容 API，支持 SiliconFlow / DeepSeek / 通义千问 等。
    """
    return embedding_functions.OpenAIEmbeddingFunction(
        api_key=EMBEDDING_API_KEY,
        api_base=EMBEDDING_BASE_URL,
        model_name=EMBEDDING_MODEL,
    )


def build_knowledge_base(chunks: list[dict], reset: bool = True):
    """
    将 chunk 列表写入 ChromaDB。

    Args:
        chunks: chunk 列表
        reset: 是否清空已有 collection 后重建
    """
    # 初始化 ChromaDB 客户端（持久化存储）
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))

    # 如果已存在且需要重置，先删除
    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
            print(f"\n  已删除旧 collection: {COLLECTION_NAME}")
        except Exception:
            pass

    # 创建 Embedding 函数
    embedding_func = create_embedding_function()

    # 创建或获取 collection
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_func,
        metadata={"description": "广东省博物馆知识库——文旅智能体 RAG 检索基底"},
    )

    # 批量插入数据
    ids = [c["id"] for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
    )

    print(f"\n  已写入 {len(chunks)} 条知识到 collection '{COLLECTION_NAME}'")
    print(f"  存储路径: {CHROMA_PATH.absolute()}")

    return collection


def main():
    print("=" * 60)
    print("  广东省博物馆知识库构建工具")
    print("=" * 60)

    # Step 1: 加载数据 & 生成 chunk
    print("\n[1/3] 加载知识数据...")
    chunks = build_chunks()
    print(f"\n  共生成 {len(chunks)} 个知识 chunk")

    # Step 2: 检查 API 配置
    if EMBEDDING_API_KEY == "your-api-key-here":
        print("\n  ⚠ 警告: 请先设置 EMBEDDING_API_KEY 环境变量!")
        print("  免费获取 SiliconFlow API Key: https://cloud.siliconflow.cn/account/ak")
        print("  然后设置: export EMBEDDING_API_KEY=sk-xxxxxxxx")
        print("\n  或者直接修改 build_kb.py 中的 EMBEDDING_API_KEY 变量。")
        print("\n  示例 chunk 预览（前 200 字符）:")
        print("  " + "-" * 40)
        for c in chunks[:3]:
            print(f"  [{c['id']}] {c['text'][:200]}...\n")
        return

    # Step 3: 向量化 & 写入 ChromaDB
    print(f"\n[2/3] 向量化 & 写入 ChromaDB...")
    print(f"  Embedding 模型: {EMBEDDING_MODEL}")
    print(f"  API 地址: {EMBEDDING_BASE_URL}")

    collection = build_knowledge_base(chunks)

    # Step 4: 验证
    print(f"\n[3/3] 验证...")
    count = collection.count()
    print(f"  Collection 文档数: {count}")

    # 简单检索测试
    result = collection.query(query_texts=["广东省博物馆的镇馆之宝"], n_results=3)
    print(f"\n  测试检索: '广东省博物馆的镇馆之宝'")
    for i, (doc_id, distance) in enumerate(zip(result["ids"][0], result["distances"][0])):
        doc_text = result["documents"][0][i][:80].replace("\n", " ")
        print(f"    {i+1}. [{doc_id}] (距离: {distance:.4f}) {doc_text}...")

    print(f"\n{'=' * 60}")
    print(f"  ✅ 知识库构建完成!")
    print(f"  Collection: {COLLECTION_NAME}")
    print(f"  文档总数: {count}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()

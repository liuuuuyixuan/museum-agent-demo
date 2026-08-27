"""
v5.3 最优版实验脚本（embedding语义检索 + 固定baseline + 后置校验）

核心改进：
1. 用硅基流动 BAAI/bge-m3 embedding 做语义检索（替代垃圾关键词检索）
2. 固定baseline结果（首次运行保存，后续直接加载，对比公平）
3. 确保后置校验定向重写真正生效
4. 打印每条的检索结果，验证检索质量
"""
from __future__ import annotations
import sys
import io
import json
import os
import re
import time
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from robustness.evaluator import Evaluator
from robustness.prompt_and_postcheck_v5 import (
    SYSTEM_PROMPT_V5,
    build_prompt_v5,
    post_check_v5,
    should_refuse_v5,
)

load_dotenv(ROOT / ".env")

# ============================================================
# 配置
# ============================================================
CHAT_API_KEY = os.getenv("CHAT_API_KEY", os.getenv("EMBEDDING_API_KEY", ""))
CHAT_BASE_URL = os.getenv("CHAT_BASE_URL", "https://api.siliconflow.cn/v1")
CHAT_MODEL = os.getenv("CHAT_MODEL", "Qwen/Qwen2.5-7B-Instruct")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
TOP_K = 3
BASELINE_TEMPERATURE = 0.7
OPTIMIZED_TEMPERATURE = 0.2
TESTSET_PATH = ROOT / "robustness" / "testset" / "testset_50.json"
RESULTS_DIR = ROOT / "robustness" / "results"
DATA_DIR = ROOT / "knowledge_base" / "data"
BASELINE_CACHE = RESULTS_DIR / "baseline_fixed.json"

# ============================================================
# 加载知识库
# ============================================================
def load_knowledge_base() -> list[dict]:
    chunks = []
    for json_file in sorted(DATA_DIR.glob("*.json")):
        category = json_file.stem
        data = json.loads(json_file.read_text(encoding="utf-8"))
        if isinstance(data, list):
            items = data
        elif isinstance(data, dict):
            items = data.get("items", data.get("data", [data]))
        else:
            items = []
        for item in items:
            if isinstance(item, dict):
                name = item.get("name", item.get("title", ""))
                text = item.get("description", item.get("content", item.get("text", "")))
                tags = " ".join(item.get("tags", [])) if isinstance(item.get("tags"), list) else str(item.get("tags", ""))
                if text:
                    chunks.append({
                        "id": f"{category}_{len(chunks)}",
                        "name": name,
                        "text": text,
                        "tags": tags,
                        "category": category,
                        "distance": 0.0,
                    })
    return chunks


# ============================================================
# Embedding语义检索
# ============================================================
def get_embedding(client: OpenAI, text: str) -> list[float]:
    """获取单条文本的embedding"""
    resp = client.embeddings.create(model=EMBEDDING_MODEL, input=text)
    return resp.data[0].embedding


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def build_kb_embeddings(client: OpenAI, chunks: list[dict]) -> list[list[float]]:
    """批量构建知识库embedding（带缓存）"""
    cache_path = RESULTS_DIR / "kb_embeddings.json"
    if cache_path.exists():
        print(f"  ✓ 从缓存加载知识库embedding")
        return json.loads(cache_path.read_text(encoding="utf-8"))

    print(f"  构建知识库embedding（{len(chunks)}条，模型={EMBEDDING_MODEL}）...")
    embeddings = []
    for i, c in enumerate(chunks):
        text = f"{c['name']} {c['text']}"
        emb = get_embedding(client, text[:500])
        embeddings.append(emb)
        if (i + 1) % 10 == 0:
            print(f"    已构建 {i+1}/{len(chunks)}")
        time.sleep(0.1)
    cache_path.write_text(json.dumps(embeddings), encoding="utf-8")
    print(f"  ✓ 知识库embedding构建完成，已缓存")
    return embeddings


def embedding_retrieve(
    client: OpenAI, chunks: list[dict], kb_embeddings: list[list[float]],
    query: str, top_k: int = TOP_K
) -> list[dict]:
    """用embedding做语义检索"""
    query_emb = get_embedding(client, query)
    scored = []
    for i, c in enumerate(chunks):
        sim = cosine_similarity(query_emb, kb_embeddings[i])
        c2 = dict(c)
        c2["distance"] = 1.0 - sim  # distance越小越相似
        scored.append(c2)
    scored.sort(key=lambda x: x["distance"])
    return scored[:top_k]


# ============================================================
# Baseline Prompt
# ============================================================
SYSTEM_PROMPT_BASELINE = """你是广东省博物馆的 AI 导游助手，名字叫"粤小博"。

## 你的角色
- 你是一位知识渊博、热情友好的博物馆讲解员
- 你对广东省博物馆的展品、历史、展厅布局、参观信息了如指掌
- 你的回答风格专业但不枯燥，像一位有温度的导游在跟游客聊天

## 回答规则
1. **严格基于参考资料**：只能使用下面【参考资料】中提供的信息来回答，不要编造不存在的文物、数据或故事
2. **标注来源**：如果回答中使用了某条参考资料，在末尾用小字标注"（参考：XX）"
3. **诚实回应**：如果参考资料不足以回答问题，请坦诚告诉用户"这方面我暂时不太了解，建议您到馆内咨询工作人员"
4. **语言风格**：中文回答，口语化但不随意，适当加入"您可能感兴趣的是……""值得一提的是……"等导游式表达
5. **控制篇幅**：普通问题 150-300 字，深入问题 300-500 字
6. **格式规范**：使用中文标点符号（顿号、逗号、句号），列举时用"、"或"·"分隔，严禁使用拉丁字母或数字作为分隔符。确保输出纯中文，不要混入英文字母或乱码

## 额外能力
- 如果用户问的是参观相关（时间、门票、交通），优先使用参观信息
- 如果用户的问题比较宽泛，可以主动推荐几件最值得看的文物
- 适当加入文物背后的趣味故事（fun fact），让讲解更有趣"""


def build_prompt_baseline(user_query: str, chunks: list[dict]) -> str:
    context_parts = []
    for i, c in enumerate(chunks, 1):
        context_parts.append(f"[参考资料{i}] {c['name']}\n{c['text']}")
    context = "\n\n---\n\n".join(context_parts)
    return f"""【参考资料】
{context}
【游客提问】
{user_query}
请基于以上参考资料，以粤小博的身份回答游客的问题。注意：只能使用参考资料中有的信息，不要编造。"""


# ============================================================
# 生成回答
# ============================================================
def generate(client: OpenAI, system_prompt: str, user_prompt: str,
             temperature: float = 0.7, max_tokens: int = 800,
             frequency_penalty: float = 0.0, presence_penalty: float = 0.0) -> str:
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=CHAT_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                frequency_penalty=frequency_penalty,
                presence_penalty=presence_penalty,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue
            raise


# ============================================================
# 跑一个变体
# ============================================================
def run_one_variant(
    samples: list[dict], kb_chunks: list[dict], kb_embeddings: list[list[float]],
    client: OpenAI, variant: str, use_post_check: bool = False,
) -> list:
    if variant == "baseline":
        system_prompt = SYSTEM_PROMPT_BASELINE
        temperature = BASELINE_TEMPERATURE
    elif variant == "optimized":
        system_prompt = SYSTEM_PROMPT_V5
        temperature = OPTIMIZED_TEMPERATURE
    else:
        raise ValueError(f"unknown variant: {variant}")

    answers = []
    chunks_used = []
    total = len(samples)

    for i, sample in enumerate(samples):
        query = sample["question"]
        category = sample.get("category", "")

        # Embedding语义检索
        chunks = embedding_retrieve(client, kb_chunks, kb_embeddings, query, TOP_K)
        chunks_used.append(chunks)

        # 拒答判断（仅optimized）
        if variant == "optimized" and should_refuse_v5(chunks, query):
            answer = "抱歉，粤小博在现有资料中没有找到相关信息。您可以尝试咨询广东省博物馆官方工作人员，或者换一个相关问题提问。"
            answers.append(answer)
            print(f"  [{variant}] {i+1}/{total} (拒答): {query[:20]}...")
            time.sleep(0.3)
            continue

        # 生成回答
        if variant == "baseline":
            user_prompt = build_prompt_baseline(query, chunks)
        else:
            user_prompt = build_prompt_v5(query, chunks, [], category=category)

        if variant == "baseline":
            answer = generate(client, system_prompt, user_prompt, temperature=temperature,
                            frequency_penalty=0.6, presence_penalty=0.3)
        else:
            answer = generate(client, system_prompt, user_prompt, temperature=temperature)

        # 后置校验（仅optimized，确保定向重写生效）
        if use_post_check and answer:
            try:
                check_result = post_check_v5(
                    answer, chunks, client, CHAT_MODEL,
                    drop_unsupported=False,
                    completeness_threshold=0.65,
                )
                answer = check_result["cleaned_answer"]
                strategy = check_result.get("strategy", "unknown")
            except Exception as e:
                print(f"  ⚠️  后置校验失败 ({i+1}/{total}): {e}")
                strategy = "error"
        else:
            strategy = "none"

        answers.append(answer)
        if (i + 1) % 5 == 0 or i == 0:
            top1_name = chunks[0]['name'] if chunks else "无"
            print(f"  [{variant}] {i+1}/{total} (top1={top1_name[:15]}, strat={strategy}): {query[:20]}...")
        time.sleep(0.5)

    # 评估
    print(f"\n  [{variant}] 开始评估（{total}条）...")
    evaluator = Evaluator(client, CHAT_MODEL)
    eval_results = evaluator.evaluate_batch(samples, answers, chunks_used)
    return eval_results


# ============================================================
# 聚合指标
# ============================================================
def aggregate(results: list) -> dict:
    if not results:
        return {}
    keys = ["completeness", "coverage", "entity_recall", "faithfulness",
            "support_rate", "numeric_fidelity", "hallucination_rate", "f1"]
    agg = {}
    for k in keys:
        vals = [getattr(r, k, 0) or 0 for r in results]
        agg[f"{k}_mean"] = sum(vals) / len(vals) if vals else 0
    agg["n_samples"] = len(results)
    agg["refusal_count"] = sum(1 for r in results if getattr(r, "refused", False))

    # 按类别
    by_cat = {}
    for r in results:
        cat = getattr(r, "category", "unknown")
        if cat not in by_cat:
            by_cat[cat] = []
        by_cat[cat].append(r)
    cat_agg = {}
    for cat, rs in by_cat.items():
        cat_agg[cat] = {
            "completeness": sum(getattr(r, "completeness", 0) or 0 for r in rs) / len(rs),
            "faithfulness": sum(getattr(r, "faithfulness", 0) or 0 for r in rs) / len(rs),
            "hallucination": sum(getattr(r, "hallucination_rate", 0) or 0 for r in rs) / len(rs),
        }
    agg["by_category"] = cat_agg
    return agg


# ============================================================
# 可视化
# ============================================================
def make_comparison_chart(baseline: dict, optimized: dict, out_path: Path):
    keys = [
        ("completeness_mean", "完整性"),
        ("numeric_fidelity_mean", "数字保真度"),
        ("faithfulness_mean", "一致性"),
        ("f1_mean", "F1综合"),
        ("support_rate_mean", "句子支撑率"),
        ("hallucination_rate_mean", "幻觉率↓"),
    ]
    labels = [k[1] for k in keys]
    b_vals = [baseline.get(k[0], 0) for k in keys]
    o_vals = [optimized.get(k[0], 0) for k in keys]

    x = np.arange(len(keys))
    w = 0.35
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - w / 2, b_vals, w, label="优化前 (Baseline)", color="#9CA3AF")
    ax.bar(x + w / 2, o_vals, w, label="优化后 (v5.3)", color="#10B981")
    ax.set_ylabel("分数")
    ax.set_title("粤小博鲁棒性优化前后对比（v5.3 embedding语义检索）")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.set_ylim(0, 1.05)
    for i, (b, o) in enumerate(zip(b_vals, o_vals)):
        ax.text(i - w / 2, b + 0.01, f"{b:.2f}", ha="center", fontsize=9)
        ax.text(i + w / 2, o + 0.01, f"{o:.2f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def make_comparison_md(baseline: dict, optimized: dict, out_path: Path):
    rows = [
        ("样本数", "n_samples", "{:d}"),
        ("完整性 (Completeness)", "completeness_mean", "{:.3f}"),
        ("  · 关键事实覆盖率", "coverage_mean", "{:.3f}"),
        ("  · 关键实体召回率", "entity_recall_mean", "{:.3f}"),
        ("一致性 (Faithfulness)", "faithfulness_mean", "{:.3f}"),
        ("  · 句子支撑率", "support_rate_mean", "{:.3f}"),
        ("  · 数字保真度", "numeric_fidelity_mean", "{:.3f}"),
        ("  · 幻觉率 (越低越好)", "hallucination_rate_mean", "{:.3f}"),
        ("F1 (综合)", "f1_mean", "{:.3f}"),
    ]
    lines = [
        "# 鲁棒性优化前后对比报告（v5.3 embedding语义检索）\n",
        f"测试样本数：{baseline.get('n_samples', 0)}\n",
        f"模型：{CHAT_MODEL}\n",
        f"检索方式：BAAI/bge-m3 embedding语义检索（top3）\n",
        f"Baseline temperature={BASELINE_TEMPERATURE}，v5.3 temperature={OPTIMIZED_TEMPERATURE}\n",
        "\n## 总体指标\n",
        "| 指标 | 优化前(Baseline) | 优化后(v5.3) | Δ |",
        "|---|---:|---:|---:|",
    ]
    for name, key, fmt in rows:
        b = baseline.get(key, 0)
        o = optimized.get(key, 0)
        try:
            delta = float(o) - float(b)
            delta_str = f"{delta:+.3f}" if isinstance(b, float) else f"{int(o)-int(b):+d}"
        except (TypeError, ValueError):
            delta_str = "-"
        b_str = fmt.format(b) if isinstance(b, (int, float)) else str(b)
        o_str = fmt.format(o) if isinstance(o, (int, float)) else str(o)
        lines.append(f"| {name} | {b_str} | {o_str} | {delta_str} |")

    lines.append("\n## 按类别细分\n")
    cats = sorted(set(list(baseline.get("by_category", {}).keys()) +
                       list(optimized.get("by_category", {}).keys())))
    if cats:
        lines.append("| 类别 | 优化前完整性 | 优化后完整性 | 优化前一致性 | 优化后一致性 | 优化前幻觉率 | 优化后幻觉率 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for cat in cats:
            b = baseline.get("by_category", {}).get(cat, {})
            o = optimized.get("by_category", {}).get(cat, {})
            lines.append(
                f"| {cat} | {b.get('completeness', 0):.3f} | {o.get('completeness', 0):.3f} "
                f"| {b.get('faithfulness', 0):.3f} | {o.get('faithfulness', 0):.3f} "
                f"| {b.get('hallucination', 0):.3f} | {o.get('hallucination', 0):.3f} |"
            )
    out_path.write_text("\n".join(lines), encoding="utf-8")


# ============================================================
# Main
# ============================================================
def main():
    print("=" * 70)
    print("  v5.3 最优版实验（embedding语义检索 + 固定baseline + 后置校验）")
    print("=" * 70)

    if not CHAT_API_KEY:
        print("  ⚠️  未设置 API Key，无法运行。")
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 加载测试集
    samples = json.loads(TESTSET_PATH.read_text(encoding="utf-8"))
    print(f"\n  测试集样本数: {len(samples)}")

    # 加载知识库
    print("\n[1/5] 加载知识库...")
    kb_chunks = load_knowledge_base()
    print(f"  ✓ 加载 {len(kb_chunks)} 条知识")

    client = OpenAI(api_key=CHAT_API_KEY, base_url=CHAT_BASE_URL)

    # 构建知识库embedding
    print("\n[2/5] 构建embedding语义检索索引...")
    kb_embeddings = build_kb_embeddings(client, kb_chunks)

    # 测试检索质量
    test_q = samples[0]["question"]
    test_chunks = embedding_retrieve(client, kb_chunks, kb_embeddings, test_q, 3)
    print(f"  检索测试: '{test_q[:25]}...'")
    for i, c in enumerate(test_chunks):
        print(f"    top{i+1}: {c['name']} (distance={c['distance']:.3f}, cat={c['category']})")

    # Baseline（固定：有缓存就加载，没有就跑并保存）
    print(f"\n[3/5] 运行 Baseline (temperature={BASELINE_TEMPERATURE})...")
    if BASELINE_CACHE.exists():
        print(f"  ✓ 从缓存加载固定baseline")
        baseline_data = json.loads(BASELINE_CACHE.read_text(encoding="utf-8"))
        baseline_results = []
        from robustness.evaluator import EvalResult
        for d in baseline_data:
            baseline_results.append(EvalResult(**d))
        baseline_metrics = aggregate(baseline_results)
    else:
        baseline_results = run_one_variant(samples, kb_chunks, kb_embeddings, client, variant="baseline")
        baseline_metrics = aggregate(baseline_results)
        # 保存固定baseline
        baseline_dicts = [r.to_dict() for r in baseline_results]
        BASELINE_CACHE.write_text(json.dumps(baseline_dicts, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  ✓ 固定baseline已保存到 {BASELINE_CACHE}")

    (RESULTS_DIR / "baseline_results_real.json").write_text(
        json.dumps([r.to_dict() for r in baseline_results], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Optimized v5.3
    print(f"\n[4/5] 运行 Optimized v5.3 (temperature={OPTIMIZED_TEMPERATURE} + 后置校验)...")
    optimized_results = run_one_variant(
        samples, kb_chunks, kb_embeddings, client,
        variant="optimized", use_post_check=True,
    )
    optimized_metrics = aggregate(optimized_results)
    (RESULTS_DIR / "optimized_results_v5_real.json").write_text(
        json.dumps([r.to_dict() for r in optimized_results], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 对比报告
    print("\n[5/5] 生成图表和报告...")
    comparison = {
        "baseline": baseline_metrics,
        "optimized_v5": optimized_metrics,
        "delta": {
            k: optimized_metrics.get(k, 0) - baseline_metrics.get(k, 0)
            for k in baseline_metrics if isinstance(baseline_metrics.get(k), (int, float))
        },
        "config": {
            "retrieval": "embedding_bge_m3",
            "embedding_model": EMBEDDING_MODEL,
            "chat_model": CHAT_MODEL,
            "baseline_temperature": BASELINE_TEMPERATURE,
            "optimized_temperature": OPTIMIZED_TEMPERATURE,
            "post_check": True,
            "fixed_baseline": True,
        }
    }
    (RESULTS_DIR / "comparison_v5_real.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    make_comparison_md(baseline_metrics, optimized_metrics, RESULTS_DIR / "comparison_v5_real.md")
    make_comparison_chart(baseline_metrics, optimized_metrics, RESULTS_DIR / "comparison_v5_real.png")

    print("\n" + "=" * 70)
    print("  v5.3 真实实验结果（关键指标）")
    print("=" * 70)
    print(f"  {'指标':<20} {'Baseline':>10} {'v5.3':>10} {'Δ':>10}")
    print("  " + "-" * 52)
    for name, key in [
        ("完整性", "completeness_mean"),
        ("数字保真度", "numeric_fidelity_mean"),
        ("一致性", "faithfulness_mean"),
        ("幻觉率↓", "hallucination_rate_mean"),
        ("F1", "f1_mean"),
    ]:
        b = baseline_metrics.get(key, 0)
        o = optimized_metrics.get(key, 0)
        print(f"  {name:<20} {b:>10.3f} {o:>10.3f} {o-b:>+10.3f}")

    print(f"\n  📄 详细结果: {RESULTS_DIR}/baseline_results_real.json")
    print(f"  📄 详细结果: {RESULTS_DIR}/optimized_results_v5_real.json")
    print(f"  📊 对比报告: {RESULTS_DIR}/comparison_v5_real.md")
    print(f"  📈 对比图:   {RESULTS_DIR}/comparison_v5_real.png")
    print("=" * 70)


if __name__ == "__main__":
    main()

"""
广东省博物馆 AI 导游 —— RAG 对话脚本（v1.2，会话状态机 + 鲁棒性优化）

链路: 用户提问 → ChromaDB检索 → 组装Prompt → LLM生成 →
      [后置校验] → [在线评估] → 输出回答（支持流式输出与打断）

用法:
    python chat.py

环境变量（.env 文件或系统环境变量）:
    EMBEDDING_API_KEY   已配置（SiliconFlow）
    CHAT_API_KEY        LLM API 密钥（默认复用 EMBEDDING_API_KEY）
    CHAT_MODEL          对话模型（默认 Qwen/Qwen2.5-7B-Instruct）

鲁棒性开关（同学 A 集成）:
    USE_OPTIMIZED_PROMPT  是否使用优化后的 Prompt（默认 True）
    USE_POST_CHECK        是否启用幻觉后置校验（默认 True）
    USE_ONLINE_EVAL       是否在每次回答后做在线评估打分（默认 True）
    SHOW_EVAL             是否在终端打印评估指标（默认 True）
"""
import sys
import io

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import os
import re
import json
from pathlib import Path
from datetime import datetime

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from openai import OpenAI

from session import Intent, Session, SessionStateMachine, classify_intent

load_dotenv()

# ============================================================
# 配置
# ============================================================

CHROMA_PATH = Path(__file__).parent / "knowledge_base" / "chroma_db"
COLLECTION_NAME = "gdm_knowledge"

# Embedding（复用已有的 SiliconFlow 配置）
EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", "")
EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BASE_URL", "https://api.siliconflow.cn/v1")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")

# Chat LLM（也用 SiliconFlow，免费模型）
CHAT_API_KEY = os.getenv("CHAT_API_KEY", EMBEDDING_API_KEY)
CHAT_BASE_URL = os.getenv("CHAT_BASE_URL", "https://api.siliconflow.cn/v1")
CHAT_MODEL = os.getenv("CHAT_MODEL", "Qwen/Qwen2.5-7B-Instruct")

# 检索配置
TOP_K = 3  # 每次检索返回的 chunk 数量

# 鲁棒性开关（同学 A 集成）
USE_OPTIMIZED_PROMPT = os.getenv("USE_OPTIMIZED_PROMPT", "true").lower() == "true"
USE_POST_CHECK = os.getenv("USE_POST_CHECK", "true").lower() == "true"
USE_ONLINE_EVAL = os.getenv("USE_ONLINE_EVAL", "true").lower() == "true"
SHOW_EVAL = os.getenv("SHOW_EVAL", "true").lower() == "true"
EVAL_LOG_PATH = Path(__file__).parent / "robustness" / "results" / "online_eval_log.jsonl"

# 延迟导入鲁棒性模块（避免依赖缺失时启动失败）
try:
    from robustness.prompt_and_postcheck_v5 import (
        SYSTEM_PROMPT_OPTIMIZED,
        build_prompt_optimized,
        post_check,
    )
    from robustness.evaluator import Evaluator
    ROBUSTNESS_AVAILABLE = True
except Exception as e:
    print(f"  ⚠️  鲁棒性模块加载失败: {e}")
    ROBUSTNESS_AVAILABLE = False

# ============================================================
# System Prompt —— AI 导游的人设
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

# ============================================================
# 输出清洗
# ============================================================

def clean_output(text: str) -> str:
    """清理 LLM 输出中的 token 映射错误和常见 artifact"""
    # 中文上下文中的孤立拉丁字母通常是 token 解码错误
    # 例如模型想输出"、"或"·"却变成了"D"
    text = re.sub(r'([一-鿿])D([一-鿿])', r'\1、\2', text)
    text = re.sub(r'([一-鿿])D\s', r'\1、', text)
    # 其他常见误输出
    text = re.sub(r'([一-鿿])\s+D\s+([一-鿿])', r'\1、\2', text)
    return text


# ============================================================
# 初始化
# ============================================================

def load_collection():
    """加载 ChromaDB collection"""
    embedding_func = embedding_functions.OpenAIEmbeddingFunction(
        api_key=EMBEDDING_API_KEY,
        api_base=EMBEDDING_BASE_URL,
        model_name=EMBEDDING_MODEL,
    )
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    return client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_func,
    )


def retrieve(collection, query: str, top_k: int = TOP_K) -> list[dict]:
    """检索相关知识点"""
    result = collection.query(query_texts=[query], n_results=top_k)
    chunks = []
    for i in range(len(result["ids"][0])):
        chunks.append({
            "id": result["ids"][0][i],
            "name": result["metadatas"][0][i].get("name", ""),
            "text": result["documents"][0][i],
            "distance": result["distances"][0][i],
        })
    return chunks


def build_prompt_baseline(user_query: str, chunks: list[dict], history: list[dict]) -> str:
    """baseline 版本的 prompt 组装"""

    # 拼接参考资料
    context_parts = []
    for i, c in enumerate(chunks, 1):
        context_parts.append(f"[参考资料{i}] {c['name']}\n{c['text']}")
    context = "\n\n---\n\n".join(context_parts)

    # 拼接对话历史（最近 3 轮）
    history_text = ""
    if history:
        recent = history[-6:]  # 最近 3 轮 = 6 条消息
        for msg in recent:
            role = "游客" if msg["role"] == "user" else "粤小博"
            history_text += f"{role}: {msg['content']}\n"

    prompt = f"""【参考资料】
{context}

【对话历史】
{history_text if history_text else "（新对话开始）"}

【游客提问】
{user_query}

请基于以上参考资料，以粤小博的身份回答游客的问题。注意：只能使用参考资料中有的信息，不要编造。"""

    return prompt


def build_prompt(user_query: str, chunks: list[dict], history: list[dict]) -> str:
    """根据开关选择 prompt 模板（鲁棒性优化版 / baseline 版）"""
    if USE_OPTIMIZED_PROMPT and ROBUSTNESS_AVAILABLE:
        return build_prompt_optimized(user_query, chunks, history)
    return build_prompt_baseline(user_query, chunks, history)


def get_system_prompt() -> str:
    """根据开关返回 system prompt"""
    if USE_OPTIMIZED_PROMPT and ROBUSTNESS_AVAILABLE:
        return SYSTEM_PROMPT_OPTIMIZED
    return SYSTEM_PROMPT_BASELINE


# ============================================================
# 流式生成 + 打断支持
# ============================================================

def make_interrupt_check():
    """返回一个"是否被打断"的检测函数；无法检测时返回 None。

    Windows 控制台下，生成过程中按回车键即触发打断。
    非 Windows 平台（或无法访问 msvcrt 时）返回 None，表示不支持打断。
    """
    if sys.platform != "win32":
        return None
    try:
        import msvcrt
    except ImportError:
        return None

    def check() -> bool:
        if msvcrt.kbhit():
            ch = msvcrt.getwch()
            return ch in ("\r", "\n")
        return False

    return check


def stream_answer(llm_client, prompt: str, interrupt_check=None):
    """流式生成回答，支持中途打断。

    返回 (answer: str, interrupted: bool)。
    """
    answer_parts = []
    interrupted = False

    stream = llm_client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": get_system_prompt()},
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,
        max_tokens=1024,
        frequency_penalty=0.6,
        presence_penalty=0.3,
        stream=True,
    )

    for chunk in stream:
        if interrupt_check and interrupt_check():
            interrupted = True
            break
        if chunk.choices:
            delta = getattr(chunk.choices[0].delta, "content", None)
            if delta:
                answer_parts.append(delta)
                print(delta, end="", flush=True)

    return "".join(answer_parts), interrupted


def generate_answer(llm_client, prompt: str) -> str:
    """非流式生成完整回答（启用后置校验时使用，先生成后校验再展示）。"""
    response = llm_client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": get_system_prompt()},
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,
        max_tokens=1024,
        frequency_penalty=0.6,
        presence_penalty=0.3,
    )
    return response.choices[0].message.content


# ============================================================
# 在线评估 + 后置校验辅助（同学 A 集成）
# ============================================================

_evaluator = None
_session_eval_records: list[dict] = []


def get_evaluator(llm_client):
    """惰性初始化 Evaluator（避免不必要时的资源占用）"""
    global _evaluator
    if _evaluator is None and ROBUSTNESS_AVAILABLE and USE_ONLINE_EVAL:
        _evaluator = Evaluator(llm_client, CHAT_MODEL)
    return _evaluator


def log_eval(record: dict):
    """追加一行评估日志到 JSONL 文件"""
    EVAL_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(EVAL_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _print_eval(metrics: dict, check_result: dict | None):
    """打印在线评估指标"""
    risk_icon = {"low": "✅", "medium": "⚠️", "high": "🚨", "unknown": "?"}.get(
        metrics.get("risk_level"), "?"
    )
    print(f"\n  {risk_icon} 评估: 支撑率={metrics['support_rate']:.2f} "
          f"幻觉率={metrics['hallucination_rate']:.2f} "
          f"数字保真={metrics['numeric_fidelity']:.2f} "
          f"风险={metrics['risk_level']}")
    if check_result and check_result.get("flagged_spans"):
        print(f"  🔍 后置校验标记 {len(check_result['flagged_spans'])} 句无支撑内容")
    if metrics.get("flagged_count", 0) > 0:
        print(f"  📋 标记句子: {metrics['flagged_count']} 句需关注")


def _print_session_stats(records: list[dict]):
    """打印本场对话的评估统计"""
    if not records:
        print("\n  本场暂无评估记录")
        return
    n = len(records)
    avg_support = sum(r["support_rate"] for r in records) / n
    avg_halluc = sum(r["hallucination_rate"] for r in records) / n
    avg_fid = sum(r["numeric_fidelity"] for r in records) / n
    refused = sum(1 for r in records if r["refused"])
    flagged = sum(r["flagged_count"] for r in records)
    print(f"\n  📊 本场评估统计（{n} 条）")
    print(f"     平均支撑率: {avg_support:.2%}")
    print(f"     平均幻觉率: {avg_halluc:.2%}")
    print(f"     平均数字保真: {avg_fid:.2%}")
    print(f"     拒答次数: {refused}")
    print(f"     标记句子总数: {flagged}")


def answer_once(collection, llm_client, sess, sm, query, interrupt_check) -> str:
    """对单个 query 执行「检索 → 生成（可打断/可后置校验）→ 评估 → 记录」全流程。

    返回结果标记：'ok' / 'interrupted' / 'fallback' / 'error'
    """
    chunks = retrieve(collection, query)
    sess.last_question = query

    # 相关性太差 → 兜底
    if chunks[0]["distance"] > 1.0:
        sm.resolve_answer(sess, retrieval_hit=False)
        print("\n🤖 粤小博: 抱歉，我目前的知识库中暂时没有与您问题直接相关的信息。")
        print("  建议您到馆内服务台咨询工作人员，或访问官网 www.gdmuseum.org.cn 了解更多。")
        return "fallback"

    sm.start_generating(sess)
    prompt = build_prompt(query, chunks, sess.history)

    interrupted = False
    try:
        if USE_POST_CHECK and ROBUSTNESS_AVAILABLE:
            # 后置校验需在完整答案上运行 → 非流式生成，校验后再展示
            answer = generate_answer(llm_client, prompt)
        else:
            # 流式输出 + 回车打断
            answer, interrupted = stream_answer(llm_client, prompt, interrupt_check)
    except Exception as e:
        sm.resolve_answer(sess, retrieval_hit=False)
        print(f"\n  ⚠️  LLM 调用失败: {e}")
        print("  请检查 CHAT_API_KEY 是否正确配置。")
        return "error"

    if interrupted:
        sm.on_interrupt(sess)
        print("\n\n  ⏸️  已打断。您可以直接提问新问题，或稍后说「继续刚才的」回到这个话题。")
        return "interrupted"

    answer = clean_output(answer)

    # 幻觉后置校验（同学 A 集成）
    check_result = None
    if USE_POST_CHECK and ROBUSTNESS_AVAILABLE:
        try:
            check_result = post_check(
                answer, chunks, llm_client, CHAT_MODEL, drop_unsupported=False,
            )
            answer = check_result["cleaned_answer"]
        except Exception as e:
            print(f"  ⚠️  后置校验失败: {e}")

    # 非流式路径在此处一次性展示回答；流式路径已逐字展示
    if USE_POST_CHECK and ROBUSTNESS_AVAILABLE:
        print(f"\n🤖 粤小博: {answer}")
    else:
        print()  # 结束流式输出，换行

    print(f"\n  📚 参考来源:")
    for c in chunks:
        print(f"     [{c['distance']:.3f}] {c['name']}")

    # 在线评估（同学 A 集成）
    eval_metrics = None
    if USE_ONLINE_EVAL and ROBUSTNESS_AVAILABLE:
        try:
            evaluator = get_evaluator(llm_client)
            if evaluator:
                eval_metrics = evaluator.evaluate_online(query, answer, chunks, verbose=False)
        except Exception as e:
            print(f"  ⚠️  在线评估失败: {e}")

    if eval_metrics and SHOW_EVAL:
        _print_eval(eval_metrics, check_result)

    # 记录评估日志
    if eval_metrics:
        record = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "question": query,
            "answer": answer,
            "support_rate": eval_metrics["support_rate"],
            "hallucination_rate": eval_metrics["hallucination_rate"],
            "numeric_fidelity": eval_metrics["numeric_fidelity"],
            "refused": eval_metrics["refused"],
            "risk_level": eval_metrics["risk_level"],
            "flagged_count": eval_metrics["flagged_count"],
        }
        if check_result:
            record["post_check"] = {
                "support_rate": check_result.get("support_rate"),
                "risk_level": check_result.get("risk_level"),
            }
        log_eval(record)
        _session_eval_records.append(record)

    sess.add_message("user", query)
    sess.add_message("assistant", answer)
    sess.current_entity = chunks[0]["name"]
    sess.current_topic = chunks[0]["name"]
    sess.last_chunks = chunks
    sm.resolve_answer(sess, retrieval_hit=True)
    return "ok"


def chat(collection, llm_client):
    """主对话循环（支持打断与话题恢复）"""
    print("=" * 60)
    print("  🏛️  广东省博物馆 AI 导游 —— 粤小博")
    print("=" * 60)
    print(f"  知识库: {collection.count()} 条知识  |  模型: {CHAT_MODEL}")
    print(f"  鲁棒性: Prompt优化={USE_OPTIMIZED_PROMPT} | 后置校验={USE_POST_CHECK} | 在线评估={USE_ONLINE_EVAL}")
    print("  输入 'quit' 退出  |  生成中按回车可打断  |  说「继续刚才的」恢复话题  |  输入 'stats' 查看评估统计")
    print("=" * 60)

    sess = Session(session_id="console")
    sm = SessionStateMachine()
    interrupt_check = make_interrupt_check()

    while True:
        try:
            user_input = input("\n🧑 您: ").strip()
        except (EOFError, KeyboardInterrupt):
            sm.handle_event(sess, Intent.FAREWELL)
            print("\n\n  感谢参观，再见！👋\n")
            break

        if user_input.lower() in ("quit", "exit", "q", "退出"):
            sm.handle_event(sess, Intent.FAREWELL)
            print("\n  感谢参观广东省博物馆，再见！👋\n")
            break

        if user_input.lower() == "stats":
            _print_session_stats(_session_eval_records)
            continue

        if not user_input:
            continue

        # 意图识别 + 状态转移
        intent = classify_intent(user_input)
        sm.handle_event(sess, intent)

        # 话题恢复：用户想回到刚才被打断的话题
        if intent is Intent.RESUME_TOPIC:
            ctx = sm.resume_topic(sess)
            if ctx is None:
                print("\n🤖 粤小博: 您还没有被打断的话题，直接问我新问题就可以啦～")
                sm.resolve_answer(sess, retrieval_hit=True)
                continue
            query = ctx.question or ctx.entity or user_input
            print(f"\n  ↩️  回到刚才的话题：{ctx.entity or ctx.question}")
            answer_once(collection, llm_client, sess, sm, query, interrupt_check)
            continue

        # 普通提问
        answer_once(collection, llm_client, sess, sm, user_input, interrupt_check)


def batch_retrieve(collection, queries: list[str], top_k: int = TOP_K) -> list[list[dict]]:
    """批量检索 —— 一次 Embedding API 调用处理多个查询"""
    result = collection.query(query_texts=queries, n_results=top_k)
    all_chunks = []
    for i in range(len(queries)):
        chunks = []
        for j in range(len(result["ids"][i])):
            chunks.append({
                "id": result["ids"][i][j],
                "name": result["metadatas"][i][j].get("name", ""),
                "text": result["documents"][i][j],
                "distance": result["distances"][i][j],
            })
        all_chunks.append(chunks)
    return all_chunks


def run_test_questions(collection, llm_client):
    """运行预设测试问题（批量 Embedding 加速）"""
    test_questions = [
        "广东省博物馆在哪里？怎么去？",
        "博物馆的开放时间和门票是怎样的？",
        "有哪些镇馆之宝？给我推荐三件最值得看的。",
        "千金猴王砚有什么特别之处？",
        "金漆木雕大神龛有多高？有什么故事？",
        "南海Ⅰ号沉船是怎么回事？",
        "潮州木雕有什么特色？",
        "海百合是植物还是动物？",
    ]

    print("\n" + "=" * 60)
    print("  🧪 测试问题集（8 题）")
    print("=" * 60)

    # 第一步：批量 Embedding + 检索（1 次 API 调用替代 8 次）
    print("  🔍 批量检索中...")
    all_chunks = batch_retrieve(collection, test_questions)
    print(f"  ✓ 检索完成\n")

    # 第二步：逐个生成回答（LLM 调用仍需逐个进行）
    for i, q in enumerate(test_questions):
        print(f"{'─' * 60}")
        print(f"🧑 [{i+1}/8] 问: {q}")

        chunks = all_chunks[i]
        prompt = build_prompt(q, chunks, [])

        try:
            response = llm_client.chat.completions.create(
                model=CHAT_MODEL,
                messages=[
                    {"role": "system", "content": get_system_prompt()},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.7,
                max_tokens=512,
                frequency_penalty=0.6,
                presence_penalty=0.3,
            )
            answer = response.choices[0].message.content
            answer = clean_output(answer)

            if USE_POST_CHECK and ROBUSTNESS_AVAILABLE:
                try:
                    cr = post_check(answer, chunks, llm_client, CHAT_MODEL, drop_unsupported=False)
                    answer = cr["cleaned_answer"]
                except Exception:
                    pass

            print(f"\n🤖 粤小博: {answer}")
            print(f"\n  📚 来源: {chunks[0]['name']} | 距离: {chunks[0]['distance']:.4f}")

            if USE_ONLINE_EVAL and ROBUSTNESS_AVAILABLE:
                evaluator = get_evaluator(llm_client)
                if evaluator:
                    try:
                        m = evaluator.evaluate_online(q, answer, chunks, verbose=False)
                        print(f"  ✅ 评估: 支撑={m['support_rate']:.2f} 幻觉={m['hallucination_rate']:.2f} 风险={m['risk_level']}")
                    except Exception:
                        pass
        except Exception as e:
            print(f"\n  ⚠️ LLM 调用失败: {e}")

    print(f"\n{'=' * 60}")
    print("  测试完成! 进入交互对话模式...")
    print(f"{'=' * 60}")


def main():
    print("=" * 60)
    print("  正在加载知识库...")

    # 加载知识库
    collection = load_collection()
    print(f"  ✓ 已加载 {collection.count()} 条知识\n")

    # 初始化 LLM 客户端
    if not CHAT_API_KEY:
        print("  ⚠️  未设置 API Key，请检查 .env 文件!")
        return

    llm_client = OpenAI(
        api_key=CHAT_API_KEY,
        base_url=CHAT_BASE_URL,
    )

    # 先跑一轮测试，再进入交互模式
    try:
        answer = input("  是否先运行测试问题？(y/n): ").strip().lower()
        if answer == "y":
            run_test_questions(collection, llm_client)
    except (EOFError, KeyboardInterrupt):
        pass

    chat(collection, llm_client)


if __name__ == "__main__":
    main()

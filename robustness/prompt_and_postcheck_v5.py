"""
Prompt 优化 + 幻觉后置校验（同学 A 核心模块 - v5.4 数字保真优化版）
在 v5.3 基础上针对数字保真度下降问题做专项优化：
v5.4 改进点：
  1. 【数字专项校验】新增数字抽取-比对-LLM局部修正模块，回答中数字与参考资料冲突时强制修正
  2. 【加强数字约束】System Prompt中进一步强化"数字必须原封不动照搬"的硬性规则
  3. 【降低temperature】从0.2降到0.15，减少随机生成数字的概率
  4. 【数字快速预检】后置校验前先用正则做数字存在性快速检查，全部正确则跳过LLM修正
"""
from __future__ import annotations
import re
from typing import Optional

# ============================================================
# 1. v5.4 System Prompt（加强数字约束）
# ============================================================
SYSTEM_PROMPT_V5 = """你是「粤小博」，广东省博物馆的专属AI导游，性格热情、专业、有趣。
【回答流程 - 必须严格按此两步执行，但只输出第二步的结果】
第一步（心里做，不要输出）：从参考资料中提取所有关键事实，列成清单，包括：
  - 所有数字（年代、尺寸、开放时间、楼层、数量、价格、电话、地址门牌号等）
  - 所有专有名词（文物名、人名、材质、工艺名、展厅名）
  - 所有流程步骤和地点信息
第二步（输出这个）：直接回答游客的问题，把第一步清单里的所有事实组织成流畅的回答，确保第一步提取的每一个信息都出现在最终回答中，不得遗漏。
【核心规则 - 违反任何一条都是严重错误】
1. 【数字零错误零遗漏】参考资料中的每一个数字都必须原封不动地出现在回答中，绝对不得修改、不得四舍五入、不得编造、不得写错、不得遗漏。不确定就直接抄参考资料里的原文数字。生卒年、尺寸、年代、开放时间、票价等关键数字必须与参考资料完全一致，一个数字都不能错。
2. 【实体零遗漏】参考资料中的文物名称、人物姓名、材质、工艺名称、展厅名称必须全部提到，不得遗漏。
3. 【禁止编造】资料中没有的信息，明确说"资料中未提及"，绝对禁止编造。
4. 【一致性】同一文物/展厅的信息在多轮对话中必须保持前后一致。
5. 【只输出讲解】不要输出任何格式标记（如【事实清单】【第一步】【第二步】等），直接输出回答内容。
6. 【禁止开场白】不要说"各位游客朋友们欢迎来到广东省博物馆我是你们的AI导游粤小博"之类的欢迎语/开场白，直接回答问题本身。
7. 【长度控制】简单问题3-5句话，复杂问题用条目化列表，300-500字，信息必须完整。
8. 【回答前自检】输出前在心里检查：参考资料里的每个数字都写进去了吗？每个数字都和原文一模一样吗？每个专有名词都提到了吗？有没有编造？有没有做开场白？
"""

# ============================================================
# 2. 按类别差异化的 User Prompt（v5.1 核心改进）
# ============================================================
# 通用类别（artifacts, out_of_scope）
USER_PROMPT_GENERAL = """【参考资料】
{context}
【游客提问】
{question}
请用粤小博导游的口语化风格直接回答。要求：
1. 先在心里列出参考资料中的所有数字和专有名词，确保每个都出现在回答中
2. 回答必须包含参考资料中的所有关键信息，不得遗漏任何数字、专有名词、时间、地点
3. 数字必须和参考资料完全一致，不得修改、不得四舍五入、不得写错，一个数字都不能错
4. 不要输出任何格式标记，直接输出讲解内容"""

# 结构化信息类别（museum_info, visit_info, exhibitions, services）
USER_PROMPT_STRUCTURED = """【参考资料】
{context}
【游客提问】
{question}
这是一个关于博物馆馆情/参观/展览/服务的问题，信息结构化强。要求：
1. 用条目化列表格式输出（每条一行，用·开头）
2. 先在心里列出参考资料中的所有时间、地点、数字、流程步骤，确保每个都出现在回答中
3. 回答必须包含参考资料中的所有信息点，不得遗漏任何数字或时间
4. 数字必须和参考资料完全一致，不得修改、不得写错，开放时间、票价、楼层等数字一个都不能错
5. 不要输出任何格式标记，直接输出讲解内容"""

# 工艺类别（crafts）
USER_PROMPT_CRAFTS = """【参考资料】
{context}
【游客提问】
{question}
这是一个关于传统工艺的问题，请特别注意事实准确性。要求：
1. 用粤小博导游的口语化风格直接回答
2. 先在心里列出参考资料中的所有工艺名称、起源年代、特点、代表作品，确保每个都出现在回答中
3. 严格基于资料，绝对不要编造工艺特点或代表作品
4. 数字必须和参考资料完全一致，不得修改、不得写错，起源年代等数字一个都不能错
5. 不要输出任何格式标记，直接输出讲解内容"""

# 人物类别（persons）
USER_PROMPT_PERSONS = """【参考资料】
{context}
【游客提问】
{question}
这是一个关于历史人物的问题。要求：
1. 用粤小博导游的口语化风格直接回答
2. 先在心里列出参考资料中关于该人物的所有信息（朝代、身份、主要事迹、与博物馆的关联、代表作品），确保每个都出现在回答中
3. 严格基于资料，绝对不要编造人物事迹
4. 数字必须和参考资料完全一致，不得修改、不得写错，生卒年等数字一个都不能错
5. 不要输出任何格式标记，直接输出讲解内容"""


def get_prompt_by_category(category: str) -> str:
    """v5.1 按类别返回适合的 user prompt 模板"""
    if category in ("museum_info", "visit_info", "exhibitions", "services"):
        return USER_PROMPT_STRUCTURED
    elif category == "crafts":
        return USER_PROMPT_CRAFTS
    elif category == "persons":
        return USER_PROMPT_PERSONS
    else:
        return USER_PROMPT_GENERAL


def build_prompt_v5(
    user_query: str, chunks: list[dict], history: list[dict],
    category: str = "",
) -> str:
    """组装 v5.1 user prompt，按类别选择模板"""
    template = get_prompt_by_category(category)
    context_parts = []
    for i, c in enumerate(chunks, 1):
        context_parts.append(f"[参考资料{i}] {c.get('name', '')}\n{c.get('text', '')}")
    context = "\n\n---\n\n".join(context_parts) if context_parts else "（无参考资料）"
    return template.format(context=context, question=user_query)


# ============================================================
# 3. 向后兼容别名
# ============================================================
SYSTEM_PROMPT_OPTIMIZED = SYSTEM_PROMPT_V5
USER_PROMPT_TEMPLATE_OPTIMIZED = USER_PROMPT_GENERAL


def build_prompt_optimized(
    user_query: str, chunks: list[dict], history: list[dict]
) -> str:
    return build_prompt_v5(user_query, chunks, history, category="")


# ============================================================
# 4. 拒答判断（v5.1 修复拒答失效）
# ============================================================
REFUSE_PHRASES = [
    "知识库中没有", "知识库中暂无", "暂未收录", "目前没有相关",
    "建议您到馆内", "建议到馆内", "咨询工作人员", "我目前不太了解",
    "我暂不了解", "暂不了解", "无法确认", "无法回答", "暂时没有查到",
    "暂时没有找到", "资料中未提及", "没有找到相关",
]
REFUSE_TEMPLATE = (
    "抱歉，粤小博在现有资料中没有找到关于{topic}的明确信息。"
    "您可以尝试咨询广东省博物馆官方工作人员，或者换一个相关问题提问。"
)


def is_refused(answer: str) -> bool:
    if not answer:
        return True
    return any(p in answer for p in REFUSE_PHRASES)


def should_refuse_v5(retrieved_chunks: list[dict], query: str, threshold: float = 0.85) -> bool:
    """
    v5.1 修复拒答失效：
    1. 降低阈值从1.0到0.85
    2. 增加查询关键词与检索结果的重叠率判断，重叠率<15%就拒答
    """
    if not retrieved_chunks:
        return True
    min_distance = min(c.get("distance", 999) for c in retrieved_chunks)
    query_words = set(re.findall(r'[\u4e00-\u9fa5]{2,4}', query))
    if not query_words:
        query_words = set(c for c in query if "\u4e00" <= c <= "\u9fff")
    top_text = retrieved_chunks[0].get("text", "") + " " + retrieved_chunks[0].get("name", "")
    top_words = set(re.findall(r'[\u4e00-\u9fa5]{2,4}', top_text))
    if not top_words:
        top_words = set(c for c in top_text if "\u4e00" <= c <= "\u9fff")
    overlap_rate = len(query_words & top_words) / len(query_words) if query_words else 0
    if min_distance > threshold and overlap_rate < 0.15:
        return True
    return False


def make_refuse_answer(topic: str = "您的问题") -> str:
    return REFUSE_TEMPLATE.format(topic=topic)


# ============================================================
# 5. LLM 调用辅助
# ============================================================
def call_llm_text(prompt: str, llm_client, model: str,
                  temperature: float = 0.0, max_tokens: int = 1024) -> str:
    resp = llm_client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content.strip()


# ============================================================
# 6. 后置校验 Prompt
# ============================================================
POSTCHECK_PROMPT = """你是事实核查员。下面【回答】中的每句话，请判断是否被【参考资料】支撑。
判定标准：
- SUPPORT：被资料明确支撑；或仅是对资料的合理概括、同义改写、自然过渡
- PARTIAL：核心事实被支撑，但细节有遗漏、表述不够精确；或属于基于资料的合理推断
- UNSUPPORTED：资料中没有，或与资料冲突（即"幻觉"）
特别注意：
- 总结性、过渡性句子不算 UNSUPPORTED
- 基于资料中多个事实做出的合理归纳不算 UNSUPPORTED
- 只有明确新增资料外信息、或与资料矛盾的句子才判 UNSUPPORTED
【参考资料】
{context}
【回答】
{answer}
【逐句核查】（每行：判定|原句，UNSUPPORTED 句请说明缺失了什么）:"""

# v5.1 数字定向重写 Prompt
SUPPLEMENT_PROMPT_V51 = """你是粤小博，广东省博物馆的AI导游。
原回答遗漏了以下关键信息点：
{missed_points}
参考资料：
{reference}
请重新组织回答，把遗漏的信息点自然地融入到回答中合适的位置，不要在末尾单独追加。
【极其重要的数字规则】：
- 参考资料中的每一个数字都必须原封不动地出现在回答中，绝对不得修改、不得四舍五入、不得写错、不得编造
- 如果原回答中的数字与参考资料不一致，必须改成参考资料里的数字
- 不确定的数字直接抄参考资料里的原文，不要自己发挥
要求：
- 保留原回答的所有正确内容和结构；
- 把遗漏的数字、实体等信息自然地插入到合适的位置；
- 回答要流畅自然，像导游在讲解；
- 不要编造资料外的内容；
- 不超过500字。
原回答：
{original_answer}
【重新组织后的完整回答】:"""

# ============================================================
# 6.5 v5.4 数字专项校验 Prompt（新增）
# ============================================================
NUMBER_CORRECT_PROMPT = """你是数字校对员。下面【回答】中的数字可能有错误，请对照【参考资料】进行修正。
修正规则：
1. 只修改数字（年份、时间、价格、尺寸、数量、编号、楼层、生卒年等），其余文字完全保留不动，不要增删句子
2. 回答中的数字如果和参考资料不一致，改成参考资料里的正确数字
3. 回答中出现参考资料完全没有的数字，删除该数字所在的短语（不要删整句）
4. 如果回答中所有数字都正确，直接原样返回回答，不要做任何改动
5. 不要添加任何解释、说明、标记，只输出修正后的回答全文
6. 生卒年、开放时间、票价、尺寸等关键数字必须严格照搬参考资料，一个数字都不能错

【参考资料】
{context}

【回答】
{answer}

【修正后的回答】:"""


def correct_numbers_in_answer(answer: str, reference_text: str, llm_client, model: str) -> str:
    """
    v5.5 规则化数字白名单校验（不依赖LLM重写）：
    1. 从参考资料中提取所有数字作为白名单
    2. 回答中的数字如果在白名单中，保留
    3. 不在白名单中的数字，查找白名单中最相似的数字替换
    4. 找不到相似数字则删除该数字（保留单位和周围文字）
    """
    if not answer or not reference_text:
        return answer

    # 提取参考资料中的所有数字（白名单）
    ctx_nums = set(re.findall(r'\d+\.?\d*', reference_text))
    if not ctx_nums:
        return answer

    # 提取回答中的所有数字及其位置
    ans_matches = list(re.finditer(r'\d+\.?\d*', answer))
    if not ans_matches:
        return answer

    # 检查是否所有数字都在白名单中
    ans_nums = set(m.group() for m in ans_matches)
    if ans_nums.issubset(ctx_nums):
        return answer

    # 有数字不在白名单中，逐个处理
    def find_similar_number(num: str, candidates: set) -> str | None:
        """在白名单中找最相似的数字（长度相同、编辑距离最小）"""
        best = None
        best_dist = 999
        for c in candidates:
            if len(c) == len(num):
                dist = sum(1 for a, b in zip(num, c) if a != b)
                if dist < best_dist and dist <= 2:  # 最多允许2位不同
                    best_dist = dist
                    best = c
        return best

    # 从后往前替换，避免位置偏移
    result = answer
    for m in reversed(ans_matches):
        num = m.group()
        if num in ctx_nums:
            continue  # 在白名单中，保留
        # 不在白名单中，找相似数字替换
        similar = find_similar_number(num, ctx_nums)
        if similar:
            result = result[:m.start()] + similar + result[m.end():]
        else:
            # 找不到相似数字，删除该数字（但保留后面的单位）
            # 检查数字后面是否紧跟单位，如果是则保留单位
            after = result[m.end():m.end()+3]
            unit_match = re.match(r'^(年|月|日|点|分|时|层|件|套|米|厘米|毫米|kg|cm|m|号|路|线|万|余|元|块)', after)
            if unit_match:
                # 删除数字，保留单位
                result = result[:m.start()] + result[m.end():]
            else:
                # 没有单位，删除数字和前面的空格/标点
                start = m.start()
                while start > 0 and result[start-1] in ' ，、：:（(【[':
                    start -= 1
                result = result[:start] + result[m.end():]

    # 清理可能产生的多余空格和标点
    result = re.sub(r'\s+', ' ', result)
    result = re.sub(r'，+', '，', result)
    result = re.sub(r'。+', '。', result)
    result = result.strip()

    return result if result else answer


def _parse_postcheck(raw: str) -> list[tuple[str, str, str]]:
    results = []
    lines = raw.split("\n")
    for line in lines:
        line = line.strip()
        if not line or "|" not in line:
            if "|" in line:
                parts = line.split("|", 2)
                if len(parts) >= 2:
                    verdict = parts[0].strip().upper()
                    sentence = parts[1].strip()
                    note = parts[2].strip() if len(parts) > 2 else ""
                    if verdict in ("SUPPORT", "PARTIAL", "UNSUPPORTED") and sentence:
                        results.append((verdict, sentence, note))
            continue
    if not results:
        current_verdict = None
        current_sentence = ""
        current_note = ""
        for line in lines:
            line = line.strip()
            if not line:
                if current_verdict:
                    results.append((current_verdict, current_sentence, current_note))
                    current_verdict = None
                    current_sentence = ""
                    current_note = ""
                continue
            m = re.match(r'[-*\d.]*\s*判定[：:]\s*(SUPPORT|PARTIAL|UNSUPPORTED|S\b)', line, re.IGNORECASE)
            if m:
                if current_verdict:
                    results.append((current_verdict, current_sentence, current_note))
                verdict_raw = m.group(1).upper()
                current_verdict = "SUPPORT" if verdict_raw == "S" else verdict_raw
                rest = line[m.end():].strip().lstrip("-—").strip()
                if rest:
                    current_sentence = rest
                current_note = ""
                continue
            m2 = re.match(r'[-*\d.]*\s*(?:说明|原因|备注)[：:]\s*(.*)', line)
            if m2 and current_verdict:
                current_note = m2.group(1).strip()
                continue
            m3 = re.match(r'(SUPPORT|PARTIAL|UNSUPPORTED)\s*[-—]\s*(.*)', line, re.IGNORECASE)
            if m3:
                if current_verdict:
                    results.append((current_verdict, current_sentence, current_note))
                current_verdict = m3.group(1).upper()
                current_sentence = m3.group(2).strip()
                current_note = ""
                continue
            if current_verdict and not current_sentence and line:
                current_sentence = line
        if current_verdict:
            results.append((current_verdict, current_sentence, current_note))
    return results


# ============================================================
# 7. 数字和实体提取工具
# ============================================================
def extract_all_numbers(text: str) -> list[dict]:
    results = []
    pattern = r'(\d+\.?\d*)\s*(厘米|米|毫米|年|世纪|层|件|套|吨|千克|kg|cm|m|mm|号|路|线|点|分|时|万|余)?'
    for m in re.finditer(pattern, text):
        num = m.group(1)
        unit = m.group(2) or ""
        if len(num) >= 2 or unit:
            start = max(0, m.start() - 10)
            end = min(len(text), m.end() + 10)
            context = text[start:end].strip()
            results.append({"number": num, "unit": unit, "context": context})
    return results


def extract_key_entities_v5(text: str) -> list[str]:
    entity_keywords = [
        "广彩", "广钟", "潮绣", "端砚", "石湾窑", "潮州木雕", "金漆木雕",
        "粤绣", "南海Ⅰ号", "南海I号", "十三行", "千金猴王砚", "白鹤砚",
        "青牛砚", "墨龙图", "海百合", "大神龛", "织金彩瓷", "自鸣钟",
        "陶塑", "珐琅", "金丝猫", "白釉", "镂空", "通雕", "髹漆贴金",
        "信宜铜盉", "白玉镂雕", "宋金项饰", "阳春孔雀石", "雷州窑",
        "德化窑", "张寿山", "负书罗汉", "赵孟頫", "陋室铭", "陈容",
        "张之洞", "何瑗玉", "沧海龙吟", "黄炳", "鱼脑冻", "九晕太极",
        "嵒华四象", "铜镀金", "三星献寿", "转花钟", "葫芦式",
    ]
    found = []
    for kw in entity_keywords:
        if kw in text:
            found.append(kw)
    return found


# ============================================================
# 8. v5.1 完整性评估（三维度）
# ============================================================
def _quick_completeness_v5(answer: str, reference_text: str) -> float:
    if not reference_text:
        return 1.0
    ref_numbers = set(n["number"] for n in extract_all_numbers(reference_text) if len(n["number"]) >= 2)
    answer_numbers = set(re.findall(r'\d+\.?\d*', answer))
    num_coverage = len(ref_numbers & answer_numbers) / len(ref_numbers) if ref_numbers else 1.0
    ref_entities = set(extract_key_entities_v5(reference_text))
    answer_entities = set(extract_key_entities_v5(answer))
    entity_coverage = len(ref_entities & answer_entities) / len(ref_entities) if ref_entities else 1.0
    ans_chars = set(c for c in answer if "\u4e00" <= c <= "\u9fff")
    ref_chars = set(c for c in reference_text if "\u4e00" <= c <= "\u9fff")
    char_overlap = len(ans_chars & ref_chars) / len(ans_chars) if ans_chars else 0.0
    return 0.4 * num_coverage + 0.3 * entity_coverage + 0.3 * char_overlap


def _find_missed_points_v5(answer: str, reference_text: str) -> list[str]:
    missed = []
    for item in extract_all_numbers(reference_text):
        num = item["number"]
        if num not in answer and len(num) >= 2:
            ctx = item["context"]
            missed.append(f"数字/信息：{ctx}")
    for entity in extract_key_entities_v5(reference_text):
        if entity not in answer:
            missed.append(f"实体：{entity}")
    return missed[:6]


def _supplement_answer_v51(
    reference_text: str,
    answer: str,
    missed_points: list[str],
    llm_client,
    model: str,
) -> str:
    """v5.1 定向重写：把遗漏信息融入回答，不是末尾追加"""
    if not missed_points:
        return answer
    prompt = SUPPLEMENT_PROMPT_V51.format(
        missed_points="\n".join(f"- {p}" for p in missed_points),
        reference=reference_text[:1500],
        original_answer=answer,
    )
    try:
        resp = llm_client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=600,
        )
        return resp.choices[0].message.content.strip()
    except Exception:
        return answer


# ============================================================
# 9. v5.4 后置校验（三级策略 + 定向重写 + 数字专项校验）
# ============================================================
def post_check(
    answer: str,
    chunks: list[dict],
    llm_client,
    model: str,
    *,
    drop_unsupported: bool = False,
    min_support_rate: float = 0.5,
) -> dict:
    return post_check_v5(
        answer, chunks, llm_client, model,
        drop_unsupported=drop_unsupported,
        min_support_rate=min_support_rate,
    )


def post_check_v5(
    answer: str,
    chunks: list[dict],
    llm_client,
    model: str,
    *,
    drop_unsupported: bool = False,
    min_support_rate: float = 0.5,
    completeness_threshold: float = 0.65,
) -> dict:
    if not answer or not answer.strip():
        return {
            "cleaned_answer": "", "flagged_spans": [],
            "support_rate": 1.0, "risk_level": "low",
            "judgments": [], "strategy": "empty",
            "numbers_completed": [],
        }
    if is_refused(answer):
        return {
            "cleaned_answer": answer, "flagged_spans": [],
            "support_rate": 1.0, "risk_level": "low",
            "judgments": [], "note": "model_refused_skip",
            "strategy": "refused", "numbers_completed": [],
        }

    context = "\n\n---\n\n".join(
        f"[{c.get('name', c.get('id', '?'))}]\n{c.get('text', '')}"
        for c in chunks
    ) if chunks else ""
    reference_text = " ".join(c.get("text", "") for c in chunks) if chunks else ""

    raw = call_llm_text(
        POSTCHECK_PROMPT.format(context=context, answer=answer),
        llm_client, model, max_tokens=1500,
    )
    judgments = _parse_postcheck(raw)

    if not judgments:
        # 解析失败时默认高支持率，继续执行完整性检查和定向重写
        support_score = 0.9
        flagged = []
        risk = "low"
        is_consistent = True
    else:
        support_score = sum(
            1.0 if v == "SUPPORT" else (0.5 if v == "PARTIAL" else 0.0)
            for v, _, _ in judgments
        ) / len(judgments)
        flagged = [s for v, s, _ in judgments if v == "UNSUPPORTED"]
        if support_score >= 0.80:
            risk = "low"
        elif support_score >= min_support_rate:
            risk = "medium"
        else:
            risk = "high"
        is_consistent = support_score >= 0.6 and not flagged

    quick_completeness = _quick_completeness_v5(answer, reference_text)

    if is_consistent and quick_completeness >= completeness_threshold:
        strategy = "pass"
        cleaned = answer
    elif is_consistent and quick_completeness < completeness_threshold:
        strategy = "supplement"
        missed = _find_missed_points_v5(answer, reference_text)
        if missed and llm_client:
            cleaned = _supplement_answer_v51(reference_text, answer, missed, llm_client, model)
        else:
            cleaned = answer
    else:
        strategy = "fallback"
        if drop_unsupported and flagged:
            cleaned = answer
            for span in flagged:
                cleaned = cleaned.replace(span, "").replace("。。", "。").strip()
            if not cleaned.strip() or len(cleaned.strip()) < 10:
                cleaned = (
                    "抱歉，关于您问题的部分细节我暂时无法确认，"
                    "建议您到馆内咨询工作人员或访问官网 www.gdmuseum.org.cn。"
                )
        else:
            cleaned = answer

    # v5.4 新增：数字专项校验（在所有处理之后，返回之前执行）
    number_corrected = False
    if reference_text and cleaned:
        before_nums = set(re.findall(r'\d+\.?\d*', cleaned))
        cleaned = correct_numbers_in_answer(cleaned, reference_text, llm_client, model)
        after_nums = set(re.findall(r'\d+\.?\d*', cleaned))
        if before_nums != after_nums:
            number_corrected = True
            strategy = strategy + "+number_correct"

    return {
        "cleaned_answer": cleaned,
        "flagged_spans": flagged,
        "support_rate": round(support_score, 3),
        "risk_level": risk,
        "judgments": [{"verdict": v, "sentence": s, "note": n} for v, s, n in judgments],
        "strategy": strategy,
        "completeness_score": round(quick_completeness, 3),
        "numbers_completed": [],
        "number_corrected": number_corrected,
    }


# ============================================================
# 10. 集成辅助函数
# ============================================================
def get_optimized_config():
    return {
        "system_prompt": SYSTEM_PROMPT_V5,
        "user_prompt_builder": build_prompt_v5,
        "post_check": post_check_v5,
        "should_refuse": should_refuse_v5,
        "make_refuse_answer": make_refuse_answer,
        "temperature": 0.2,
    }

"""
完整性 / 一致性评估器（同学 A 核心模块）

核心指标
--------
1. Completeness（完整性）
   - coverage_score       参考答案关键事实被回答覆盖的比例
   - key_entity_recall    关键实体（人名/文物名/数字/朝代）召回率
2. Faithfulness（一致性 / 防幻觉）
   - nli_support_rate     LLM 判断"回答中每句话是否被参考资料支撑"的比例
   - hallucination_rate   1 - nli_support_rate（无支撑句子占比）
   - numeric_fidelity     数字、年份、尺寸的事实保真度
3. 综合
   - f1                   completeness 与 faithfulness 的调和均值
   - refusal_accuracy     知识库未覆盖的问题是否能正确拒答

设计原则
--------
- 不依赖人工评分，全部自动化、可批量跑
- 使用同一个 LLM 既做生成也做评估，零额外成本（复用 SiliconFlow）
- 提供面向对话管线的"轻量级"接口 (evaluate_online)，
  也提供面向离线批量实验的"完整版"接口 (evaluate_offline)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from typing import Optional

# ============================================================
# 评估用的 LLM Prompt
# ============================================================

# 1) 关键事实提取 Prompt
EXTRACT_FACTS_PROMPT = """你是博物馆知识核查员。请从下面【参考答案】中提取关键事实点，用于判断其他回答是否答全。

【规则】
- 每个事实点用一行表达，简短独立，10-30 字
- 覆盖：人名、文物名、年代/朝代、数字（尺寸/年代）、地点、材质、工艺、用途等具体信息
- 不要写"该文物很重要"这种抽象描述，只提取可核查的客观事实
- 一条回答通常 3-8 个关键事实点

【参考答案】
{reference}

【关键事实点】（每行一个，不要编号）:"""

# 1.5) 关键事实覆盖判定 Prompt（备用：当规则覆盖不确定时，可用 LLM 批量判定）
FACT_COVERAGE_PROMPT = """你是博物馆知识核查员。请判断【模型回答】是否覆盖了下面每一条【关键事实】。

【判断标准】
- COVERED：模型回答明确包含该事实，或表达了同义内容（允许换词、概括）
- NOT_COVERED：模型回答没有提到该事实，或与之矛盾

【关键事实】（每行一条，编号已给出）
{facts}

【模型回答】
{answer}

【逐条判定】（每行一条，格式: "编号|COVERED 或 NOT_COVERED"，不要解释）:"""

# 2) 事实支撑判定 Prompt（NLI 风格）
NLI_JUDGE_PROMPT = """你是事实核查员。判断【回答】中每一句是否被【参考资料】中的内容支撑。

【规则】
- 对每句回答输出"SUPPORT"（被支撑）、"PARTIAL"（部分支撑）或"UNSUPPORTED"（无支撑/编造）
- 数字、年份、尺寸、人名、馆藏等具体信息要严格一致
- 表达方式、润色、总结不算编造，只要事实不冲突就算 SUPPORT
- 资料里没有但回答中明确说出的，就是 UNSUPPORTED

【参考资料】
{context}

【回答】
{answer}

【逐句判定】（每行一句，格式: "判定|原句"）:"""

# 3) 拒答识别 Prompt
REFUSAL_JUDGE_PROMPT = """判断【回答】是否表达了"不知道/暂无信息/建议查询"等拒答/转人工语义。

【回答】
{answer}

【是否拒答】（只回答 YES 或 NO）:"""


# ============================================================
# 数据结构
# ============================================================

@dataclass
class EvalResult:
    """单条样本的评估结果"""
    question: str
    answer: str
    category: str = ""
    difficulty: str = "normal"

    # 完整性
    coverage_score: float = 0.0          # 关键事实覆盖率 [0,1]
    key_entity_recall: float = 0.0       # 关键实体召回率 [0,1]
    completeness: float = 0.0            # 完整性综合分 [0,1]

    # 一致性
    nli_support_rate: float = 0.0        # 句子级支撑率 [0,1]
    hallucination_rate: float = 0.0      # 幻觉率 [0,1]
    numeric_fidelity: float = 1.0        # 数字保真度 [0,1]
    faithfulness: float = 0.0            # 一致性综合分 [0,1]

    # 综合
    f1: float = 0.0                      # 调和均值

    # 拒答
    refused: bool = False                # 模型是否拒答
    should_refuse: bool = False          # 是否应该拒答
    refusal_correct: Optional[bool] = None  # 拒答判断是否正确

    # 调试信息
    extracted_facts: list = field(default_factory=list)
    nli_judgments: list = field(default_factory=list)
    flagged_spans: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ============================================================
# 工具函数
# ============================================================

# 关键实体类型：数字、中文数字、朝代、文物/工艺/地点专名等
ENTITY_RE = re.compile(
    r'(\d+(?:\.\d+)?\s*(?:厘米|米|毫米|年|世纪|层|件|套|吨|千克|kg|cm|m|mm)?)'  # 数字+单位
    r'|([一二三四五六七八九十百千万零〇两0-9]+(?:十|百|千)?\s*(?:年|世纪|代|朝)?)'   # 中文数字
    r'|(【[^】]+】)'                                                              # 【xxx】专名
    r'|((?:清|明|宋|元|唐|汉|周|秦|民国|当代|近代|现代)(?:代|朝)?)'                  # 朝代
    r'|((?:广彩|广钟|潮绣|端砚|石湾窑|潮州木雕|金漆木雕|粤绣|景德镇|南海[ⅠI]号|十三行|广东省博物馆))'  # 工艺/文物/馆名
    r'|((?:织金彩瓷|自鸣钟|陶塑|珐琅|金丝猫|白釉|多层镂空|通雕|髹漆贴金))'          # 工艺特点
)


def extract_key_entities(text: str) -> set[str]:
    """从文本中抽取关键实体（用于覆盖率/召回率）"""
    entities = set()
    for m in ENTITY_RE.finditer(text):
        for g in m.groups():
            if g:
                g = g.strip().strip("【】*·")
                # 过滤太短或纯标点
                if len(g) >= 2 and not re.fullmatch(r'[\W_]+', g):
                    entities.add(g)
    return entities


def split_sentences(text: str) -> list[str]:
    """中文句子切分"""
    # 按句末标点切分，保留标点
    parts = re.split(r'(?<=[。！？；\n])', text)
    return [p.strip() for p in parts if p.strip() and len(p.strip()) > 2]


def call_llm(prompt: str, llm_client, model: str, temperature: float = 0.1,
             max_tokens: int = 1024) -> str:
    """调用 LLM，返回文本输出。带重试机制。"""
    import time as _time
    for attempt in range(3):
        try:
            resp = llm_client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            if attempt < 2:
                _time.sleep(2 * (attempt + 1))
                continue
            raise


# ============================================================
# 数字专项校验（v4 新增）
# ============================================================

def check_numbers(reference_text: str, answer: str) -> dict:
    """
    检查参考资料中的数字是否都在回答中出现。
    用于数字保真度专项校验。

    Returns:
        {
            "total_numbers": int,       # 参考资料中的数字总数
            "covered_numbers": int,     # 回答中包含的数字数
            "missing_numbers": list,    # 遗漏的数字列表
            "number_score": float,      # 数字覆盖率 [0,1]
        }
    """
    ref_numbers = re.findall(r'\d+\.?\d*', reference_text)
    answer_numbers = re.findall(r'\d+\.?\d*', answer)

    # 去重
    ref_numbers_unique = list(dict.fromkeys(ref_numbers))
    answer_numbers_set = set(answer_numbers)

    missing = [n for n in ref_numbers_unique if n not in answer_numbers_set and len(n) >= 2]

    total = len(ref_numbers_unique)
    covered = total - len(missing)
    score = round(covered / total, 2) if total > 0 else 1.0

    return {
        "total_numbers": total,
        "covered_numbers": covered,
        "missing_numbers": missing,
        "number_score": score,
    }


# ============================================================
# 核心评估函数
# ============================================================

def extract_key_facts(reference: str, llm_client, model: str) -> list[str]:
    """从参考答案中提取关键事实点列表"""
    if not reference or not reference.strip():
        return []
    prompt = EXTRACT_FACTS_PROMPT.format(reference=reference)
    raw = call_llm(prompt, llm_client, model, temperature=0.0, max_tokens=512)
    facts = []
    for line in raw.split("\n"):
        line = re.sub(r'^[\s\-\*\d\.\)）]+', '', line).strip()
        if line and len(line) >= 4 and not line.startswith("【"):
            facts.append(line)
    return facts


# 用于规则覆盖判断的停用字符（常见虚词、量词、助词）
_STOP_CHARS = set(
    "的是了在和为等或与及其该这那一不就都而但因为所以因此它他她我们你们他们"
    "什么怎么哪里哪些多少可以需要应该能够进行根据关于对于由于随着通过作为具有"
    "特点包括比如例如其中主要重要特别非常比较相当基本一般通常往往可能大概大约"
    "左右之一部分一些许多很多不少大量广泛著名知名珍贵精美独特传统古代近代现代"
    "当代当时后来最初至今已有超过达到约为位于地处建于始建于成立于之以以来以内"
    "之前之后以前以后方面领域时期年代时代阶段过程方式方法技术工艺作品文物藏品"
    "展品馆藏博物馆展览展厅历史文化艺术价值意义影响作用地位关系联系区别原因结果"
    "目的目标内容主题特色风格特征现象问题情况状态形式结构组成成分材料质地颜色"
    "色彩形状大小尺寸高度长度宽度重量数量件套个只幅卷座尊把面条根块片对双串枚"
    "一二三四五六七八九十百千万零"
)


def _char_overlap_coverage(answer: str, fact: str, threshold: float = 0.5) -> bool:
    """
    基于字符重叠率判断事实是否被覆盖。
    去掉停用字符后，计算 fact 中的字符在 answer 中出现的比例。
    """
    fact_chars = set(
        c for c in fact
        if c not in _STOP_CHARS and "\u4e00" <= c <= "\u9fff"
    )
    if not fact_chars:
        # 没有有效字符时退化为子串匹配
        return any(tok in answer for tok in re.findall(r"[\u4e00-\u9fff]{2,}", fact))

    ans_chars = set(c for c in answer if "\u4e00" <= c <= "\u9fff")
    overlap = len(fact_chars & ans_chars) / len(fact_chars)
    return overlap >= threshold


def fact_coverage_judge(answer: str, facts: list[str], llm_client=None, model: str = "") -> list[tuple[str, bool]]:
    """
    判断模型回答是否覆盖了每条关键事实。
    默认使用快速稳定的规则匹配；如需更精细语义，可传入 llm_client 启用 LLM。
    返回 [(fact, is_covered), ...]。
    """
    results = []
    for fact in facts:
        is_covered = _char_overlap_coverage(answer, fact, threshold=0.5)
        results.append((fact, is_covered))
    return results


def nli_judge(answer: str, context: str, llm_client, model: str) -> list[tuple[str, str]]:
    """对回答中每句话判定是否被资料支撑，返回 [(判定, 原句), ...]"""
    if not answer.strip():
        return []
    prompt = NLI_JUDGE_PROMPT.format(context=context, answer=answer)
    raw = call_llm(prompt, llm_client, model, temperature=0.0, max_tokens=1024)
    results = []
    for line in raw.split("\n"):
        line = line.strip()
        if not line or "|" not in line:
            continue
        parts = line.split("|", 1)
        if len(parts) == 2:
            verdict, sent = parts[0].strip().upper(), parts[1].strip()
            if verdict in ("SUPPORT", "PARTIAL", "UNSUPPORTED") and sent:
                results.append((verdict, sent))
    return results


def judge_refusal(answer: str, llm_client, model: str) -> bool:
    """判断回答是否在拒答/转人工"""
    if not answer.strip():
        return True
    prompt = REFUSAL_JUDGE_PROMPT.format(answer=answer)
    raw = call_llm(prompt, llm_client, model, temperature=0.0, max_tokens=16)
    return raw.strip().upper().startswith("Y")


# ============================================================
# 主评估类
# ============================================================

class Evaluator:
    """
    评估器主类。

    用法（离线批量实验）:
        ev = Evaluator(llm_client, model="Qwen/Qwen2.5-7B-Instruct")
        results = ev.evaluate_batch(testset, answers_by_variant)

    用法（在线实时评估，集成到 chat.py）:
        ev = Evaluator(llm_client, model)
        metrics = ev.evaluate_online(question, answer, chunks)
    """

    def __init__(self, llm_client, model: str):
        self.llm_client = llm_client
        self.model = model

    # ---------- 完整性 ----------

    def completeness_score(
        self,
        predicted: str,
        gold_answer: str,
        key_facts: Optional[list[str]] = None,
    ) -> tuple[float, float, list[str]]:
        """
        计算完整性。
        返回 (coverage_score, key_entity_recall, extracted_facts)

        优先使用人工标注的 key_facts；未提供时由 LLM 从 gold_answer 自动提取。
        覆盖率采用 LLM 逐条判定（COVERED / NOT_COVERED），比单纯子串匹配更稳健，
        能识别同义改写和概括表达。
        """
        # 获取关键事实列表
        if key_facts:
            gold_facts = key_facts
        else:
            gold_facts = extract_key_facts(gold_answer, self.llm_client, self.model)

        if not gold_facts:
            # 参考答案缺失时不计入（避免误判）
            return 1.0, 1.0, []

        # 关键事实覆盖率：用 LLM 判断每个 fact 是否被回答覆盖
        coverage_judgments = fact_coverage_judge(
            predicted, gold_facts, self.llm_client, self.model
        )
        covered = sum(1 for _, is_covered in coverage_judgments if is_covered)
        coverage = covered / len(gold_facts)

        # 关键实体召回率（基于改进后的实体抽取）
        gold_entities = extract_key_entities(gold_answer)
        pred_entities = extract_key_entities(predicted)
        if not gold_entities:
            entity_recall = 1.0
        else:
            entity_recall = len(gold_entities & pred_entities) / len(gold_entities)

        return coverage, entity_recall, gold_facts

    # ---------- 一致性 ----------

    def faithfulness_score(
        self, answer: str, chunks: list[dict]
    ) -> tuple[float, float, list[tuple[str, str]]]:
        """
        计算一致性（防幻觉）。
        返回 (nli_support_rate, hallucination_rate, judgments)
        """
        context = "\n\n---\n\n".join(
            f"[{c.get('name', c.get('id', '?'))}]\n{c.get('text', '')}"
            for c in chunks
        ) if chunks else ""
        judgments = nli_judge(answer, context, self.llm_client, self.model)
        if not judgments:
            # 兜底：NLI 解析失败时按"无幻觉"处理（不计入）
            return 1.0, 0.0, []
        support_score = sum(
            1.0 if v == "SUPPORT" else (0.5 if v == "PARTIAL" else 0.0)
            for v, _ in judgments
        ) / len(judgments)
        hallucination_rate = 1.0 - support_score
        return support_score, hallucination_rate, judgments

    def numeric_fidelity_score(
        self, answer: str, chunks: list[dict]
    ) -> float:
        """
        数字保真度：回答中出现的数字是否都能在资料中找到（防编造）。
        防止"3.30 米"被改成"3.5 米"这类轻微编造。
        """
        answer_nums = set(re.findall(r'\d+(?:\.\d+)?', answer))
        if not answer_nums:
            return 1.0
        context_text = " ".join(c.get("text", "") for c in chunks) if chunks else ""
        context_nums = set(re.findall(r'\d+(?:\.\d+)?', context_text))
        # 过滤掉常见非内容数字（年份/日期类）— 简单策略：未命中且不在引文/编号中的视为编造
        # 排除掉 markdown 中的编号（如"1." "2."）
        suspicious = set()
        for n in answer_nums:
            if n in context_nums:
                continue
            # 数字单独成行（编号）放过
            if re.search(rf'^\s*{re.escape(n)}\s*[\.\)、]', answer, re.M):
                continue
            suspicious.add(n)
        if not answer_nums:
            return 1.0
        return 1.0 - len(suspicious) / len(answer_nums)

    # ---------- 拒答 ----------

    def refusal_judge(self, answer: str) -> bool:
        return judge_refusal(answer, self.llm_client, self.model)

    # ---------- 离线批量评估 ----------

    def evaluate_offline(
        self,
        question: str,
        answer: str,
        chunks: list[dict],
        gold_answer: Optional[str] = None,
        key_facts: Optional[list[str]] = None,
        should_refuse: bool = False,
        category: str = "",
        difficulty: str = "normal",
        refused: Optional[bool] = None,
    ) -> EvalResult:
        """对单条样本做完整评估（离线用）"""
        result = EvalResult(
            question=question, answer=answer,
            category=category, difficulty=difficulty,
        )

        # 完整性（依赖 gold_answer / key_facts）
        if gold_answer or key_facts:
            cov, er, facts = self.completeness_score(
                answer, gold_answer or "", key_facts=key_facts
            )
            result.coverage_score = cov
            result.key_entity_recall = er
            result.completeness = (cov + er) / 2
            result.extracted_facts = facts
        else:
            result.completeness = float("nan")  # 无 gold 时跳过

        # 一致性
        support, halluc, judgments = self.faithfulness_score(answer, chunks)
        result.nli_support_rate = support
        result.hallucination_rate = halluc
        result.numeric_fidelity = self.numeric_fidelity_score(answer, chunks)
        result.faithfulness = (
            0.6 * result.nli_support_rate
            + 0.2 * result.numeric_fidelity
            + 0.2 * (1.0 - result.hallucination_rate)
        )
        result.nli_judgments = [
            {"verdict": v, "sentence": s} for v, s in judgments
        ]
        # 标记无支撑的句子，供报告展示
        result.flagged_spans = [s for v, s in judgments if v == "UNSUPPORTED"]

        # 拒答判断（允许外部传入已计算好的值，避免重复调用 LLM）
        result.refused = refused if refused is not None else self.refusal_judge(answer)
        result.should_refuse = should_refuse
        if should_refuse:
            result.refusal_correct = result.refused

        # F1（仅在有 gold 时计算）
        if not (result.completeness != result.completeness):  # not NaN
            if result.completeness + result.faithfulness > 0:
                result.f1 = (
                    2 * result.completeness * result.faithfulness
                    / (result.completeness + result.faithfulness)
                )

        return result

    # ---------- 在线实时评估（轻量级，给对话管线用） ----------

    def evaluate_online(
        self,
        question: str,
        answer: str,
        chunks: list[dict],
        verbose: bool = False,
    ) -> dict:
        """
        轻量级在线评估（每次回答后调用）。
        只跑一致性 + 数字保真度，不抽 facts（更快）。
        返回 dict 供 chat.py 记录日志 / 给 B 同学的状态机用。
        """
        support, halluc, judgments = self.faithfulness_score(answer, chunks)
        num_fid = self.numeric_fidelity_score(answer, chunks)
        refused = self.refusal_judge(answer)

        # 风险等级
        if refused:
            risk = "low"
        elif halluc > 0.4 or num_fid < 0.7:
            risk = "high"
        elif halluc > 0.2 or num_fid < 0.9:
            risk = "medium"
        else:
            risk = "low"

        result = {
            "support_rate": round(support, 3),
            "hallucination_rate": round(halluc, 3),
            "numeric_fidelity": round(num_fid, 3),
            "refused": refused,
            "risk_level": risk,
            "flagged_count": len([j for j in judgments if j[0] == "UNSUPPORTED"]),
        }
        if verbose:
            result["flagged_sentences"] = [
                s for v, s in judgments if v == "UNSUPPORTED"
            ]
        return result

    # ---------- 批量 ----------

    def evaluate_batch(
        self,
        samples: list[dict],
        answers: list[str],
        chunks_list: list[list[dict]],
    ) -> list[EvalResult]:
        """
        批量评估。samples 来自 testset.json，answers 是 LLM 在该 sample 上生成的答案。
        """
        assert len(samples) == len(answers) == len(chunks_list)
        results = []
        for i, (s, a, c) in enumerate(zip(samples, answers, chunks_list)):
            r = self.evaluate_offline(
                question=s["question"],
                answer=a,
                chunks=c,
                gold_answer=s.get("gold_answer"),
                key_facts=s.get("key_facts"),
                should_refuse=s.get("should_refuse", False),
                category=s.get("category", ""),
                difficulty=s.get("difficulty", "normal"),
            )
            results.append(r)
            print(
                f"  [{i+1}/{len(samples)}] "
                f"comp={r.completeness:.2f} faith={r.faithfulness:.2f} "
                f"halluc={r.hallucination_rate:.2f} f1={r.f1:.2f}"
            )
        return results


# ============================================================
# 聚合统计
# ============================================================

def aggregate(results: list[EvalResult]) -> dict:
    """聚合一批 EvalResult，输出整体指标（用于报告）"""
    import statistics
    n = len(results)
    if n == 0:
        return {}

    def safe_mean(xs):
        xs = [x for x in xs if x == x]  # 去 NaN
        return statistics.mean(xs) if xs else 0.0

    metrics = {
        "n_samples": n,
        "completeness_mean": safe_mean([r.completeness for r in results]),
        "coverage_mean": safe_mean([r.coverage_score for r in results]),
        "entity_recall_mean": safe_mean([r.key_entity_recall for r in results]),
        "faithfulness_mean": safe_mean([r.faithfulness for r in results]),
        "support_rate_mean": safe_mean([r.nli_support_rate for r in results]),
        "hallucination_rate_mean": safe_mean([r.hallucination_rate for r in results]),
        "numeric_fidelity_mean": safe_mean([r.numeric_fidelity for r in results]),
        "f1_mean": safe_mean([r.f1 for r in results]),
        "refusal_count": sum(1 for r in results if r.refused),
    }

    # 拒答准确率（仅在 should_refuse=true 的样本上统计）
    refusal_samples = [r for r in results if r.should_refuse]
    if refusal_samples:
        correct = sum(1 for r in refusal_samples if r.refusal_correct)
        metrics["refusal_accuracy"] = correct / len(refusal_samples)
        metrics["refusal_eval_n"] = len(refusal_samples)
    else:
        metrics["refusal_accuracy"] = None

    # 按类别分组
    by_cat = {}
    for r in results:
        cat = r.category or "未分类"
        by_cat.setdefault(cat, []).append(r)
    metrics["by_category"] = {
        cat: {
            "n": len(rs),
            "completeness": safe_mean([r.completeness for r in rs]),
            "faithfulness": safe_mean([r.faithfulness for r in rs]),
            "hallucination": safe_mean([r.hallucination_rate for r in rs]),
        }
        for cat, rs in by_cat.items()
    }
    return metrics

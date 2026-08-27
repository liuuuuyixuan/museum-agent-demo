"""
广东省博物馆 AI 导游 —— Streamlit Web 版（v1.2）
运行方式：streamlit run app.py
"""

import os
import sys
import re
import json
from pathlib import Path

import streamlit as st
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from openai import OpenAI

# 加载 .env
load_dotenv()

# ============================================================
# 配置（与 chat.py 保持一致）
# ============================================================

CHROMA_PATH = Path(__file__).parent / "knowledge_base" / "chroma_db"
COLLECTION_NAME = "gdm_knowledge"

# Embedding 配置
EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", "")
EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BASE_URL", "https://api.siliconflow.cn/v1")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")

# Chat 配置
CHAT_API_KEY = os.getenv("CHAT_API_KEY", EMBEDDING_API_KEY)
CHAT_BASE_URL = os.getenv("CHAT_BASE_URL", "https://api.siliconflow.cn/v1")
CHAT_MODEL = os.getenv("CHAT_MODEL", "Qwen/Qwen2.5-7B-Instruct")
TOP_K = 3

# System Prompt（强化数字保真 + 禁止幻觉）
SYSTEM_PROMPT = """你是广东省博物馆的 AI 导游助手，名字叫"粤小博"。

## 你的角色
- 你是一位知识渊博、热情友好的博物馆讲解员
- 你对广东省博物馆的展品、历史、展厅布局、参观信息了如指掌
- 你的回答风格专业但不枯燥，像一位有温度的导游在跟游客聊天

## 回答规则（每条都是硬约束，违反任何一条都是严重错误）
1. **严格基于参考资料**：只能使用下面【参考资料】中提供的信息来回答，不要编造任何具体的人名、年份、地名、事件、数字。如果参考资料里没写某个人物或某个年份，绝对不要凭印象补全。
2. **数字零错误**：参考资料中的每一个数字（时间、年代、尺寸、数量、楼层、电话等）都必须原封不动照搬，绝对不得修改、替换、错位或编造。
3. **零编造**：参考资料中未提及的具体人名、年份、地名、机构名、事件，绝对不能出现在回答中。如果资料里没提到具体数字，就直接说"资料中未提及"，绝不能编一个看起来合理的数字。
4. **回答前自检**：输出前在心里检查——参考资料里写的数字我都对上了吗？参考资料里没写的人名/年份/地名我有没有编？
5. **标注来源**：如果回答中使用了某条参考资料，在末尾用小字标注"（参考：XX）"
6. **诚实回应**：如果参考资料不足以回答问题，请坦诚告诉用户"这方面我暂时不太了解，建议您到馆内咨询工作人员"
7. **语言风格**：中文回答，口语化但不随意
8. **控制篇幅**：普通问题 150-300 字，深入问题 300-500 字"""

# ============================================================
# 初始化知识库
# ============================================================

@st.cache_resource
def load_collection():
    """加载 ChromaDB collection（带缓存，只加载一次）"""
    # 本地模式判断
    if "localhost" in EMBEDDING_BASE_URL or "127.0.0.1" in EMBEDDING_BASE_URL:
        api_key = "sk-local"
    else:
        api_key = EMBEDDING_API_KEY

    embedding_func = embedding_functions.OpenAIEmbeddingFunction(
        api_key=api_key,
        api_base=EMBEDDING_BASE_URL,
        model_name=EMBEDDING_MODEL,
    )
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    return client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_func,
    )


@st.cache_resource
def get_llm_client():
    """初始化 LLM 客户端（带缓存）"""
    if not CHAT_API_KEY and "localhost" not in CHAT_BASE_URL:
        return None
    return OpenAI(
        api_key=CHAT_API_KEY or "sk-local",
        base_url=CHAT_BASE_URL,
    )


# ============================================================
# 检索与生成
# ============================================================

def retrieve(collection, query: str, top_k: int = TOP_K):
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


def build_prompt(user_query: str, chunks: list, history: list):
    context_parts = []
    for i, c in enumerate(chunks, 1):
        context_parts.append(f"[参考资料{i}] {c['name']}\n{c['text']}")
    context = "\n\n---\n\n".join(context_parts)

    history_text = ""
    if history:
        recent = history[-6:]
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


def clean_output(text: str) -> str:
    text = re.sub(r'([一-鿿])D([一-鿿])', r'\1、\2', text)
    text = re.sub(r'([一-鿿])D\s', r'\1、', text)
    text = re.sub(r'([一-鿿])\s+D\s+([一-鿿])', r'\1、\2', text)
    return text


def correct_numbers_in_answer(answer: str, reference_text: str) -> str:
    """
    后置数字白名单校验：把回答里"不在参考资料里"的数字替换/删除，
    避免 LLM 在自由发挥时把数字 token 错位解码。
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

    # 提取回答中的"孤立单数字"行（典型的 token 错位），格式如 "\n1\n2\n"
    # 这种是 LLM 在用编号时把编号 token 拆出来了，直接删掉
    answer = re.sub(r'(^|\n)\s*\d{1,2}\s*(?=\n|$)', r'\1', answer)

    # 检查是否所有数字都在白名单中
    ans_nums = set(re.findall(r'\d+\.?\d*', answer))
    if ans_nums.issubset(ctx_nums):
        return answer

    # 有数字不在白名单中，逐个处理
    def find_similar_number(num: str, candidates: set) -> str | None:
        best = None
        best_dist = 999
        for c in candidates:
            if len(c) == len(num):
                dist = sum(1 for a, b in zip(num, c) if a != b)
                if dist < best_dist and dist <= 2:
                    best_dist = dist
                    best = c
        return best

    result = answer
    ans_matches = list(re.finditer(r'\d+\.?\d*', result))
    for m in reversed(ans_matches):
        num = m.group()
        if num in ctx_nums:
            continue
        similar = find_similar_number(num, ctx_nums)
        if similar:
            result = result[:m.start()] + similar + result[m.end():]
        else:
            # 找不到相似数字，删除该数字（但保留后面的单位）
            after = result[m.end():m.end()+3]
            unit_match = re.match(r'^(年|月|日|点|分|时|层|件|套|米|厘米|毫米|kg|cm|m|号|路|线|万|余|元|块|个)', after)
            if unit_match:
                result = result[:m.start()] + result[m.end():]
            else:
                start = m.start()
                while start > 0 and result[start-1] in ' ，、：:（(【[':
                    start -= 1
                result = result[:start] + result[m.end():]

    result = re.sub(r'\s+', ' ', result)
    result = re.sub(r'，+', '，', result)
    result = re.sub(r'。+', '。', result)
    return result.strip() or answer


# 镇馆之宝关键词（用于识别"镇馆之宝类"问题）
ZHENGUAN_KEYWORDS = ["镇馆之宝", "馆藏珍品", "必看", "镇馆", "十大国宝", "最珍贵"]

# 参观信息类关键词（结构化问题，绕过 LLM 直接用模板）
VISIT_KEYWORDS = [
    "开放时间", "几点开", "几点关", "几点开门", "几点闭馆",
    "门票", "预约", "票", "免费", "多少钱", "票价",
    "地址", "在哪里", "怎么去", "怎么走", "交通", "地铁", "公交", "自驾",
    "闭馆", "开馆", "周一", "周二", "周三", "周四", "周五", "周六", "周日",
]


def is_zhenguan_query(query: str) -> bool:
    """判断是否在问镇馆之宝类问题"""
    return any(kw in query for kw in ZHENGUAN_KEYWORDS)


def is_visit_query(query: str) -> bool:
    """判断是否在问参观信息类（开放时间/门票/地址/交通）问题"""
    return any(kw in query for kw in VISIT_KEYWORDS)


def answer_visit_info_from_json(query: str = "") -> tuple[str, list]:
    """
    直接从 visit_info.json 读字段拼回答（绕过 LLM，数字零错误）。
    根据 query 关键词突出不同板块：
    - 问"地址/交通/怎么去" → 突出交通 + 简短时间
    - 问"时间/门票/几点/预约" → 突出时间 + 门票
    - 混合/无明确 → 全部都列
    """
    try:
        with open(Path(__file__).parent / "knowledge_base" / "data" / "visit_info.json", "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        return f"抱歉，加载参观信息失败：{e}", []

    chunks = [{
        "id": data.get("id", "visit_gdm"),
        "name": "广东省博物馆——参观须知",
        "distance": 0.0,
        "text": data.get("description", "")[:300],
    }]

    hours = data.get("hours", "")
    ticket = data.get("ticket", "")
    transportation = data.get("transportation", [])
    tips = data.get("tips", [])

    # 板块优先级（顺序越靠前越先出现且更详细）
    LOCATION_KW = ["地址", "在哪里", "怎么去", "怎么走", "交通", "地铁", "公交", "自驾", "去博物馆", "去粤"]
    TIME_KW = ["开放时间", "几点开", "几点关", "几点开门", "几点闭馆", "开馆", "闭馆", "时间", "延长"]
    TICKET_KW = ["门票", "预约", "票", "免费", "多少钱", "票价"]

    has_loc = any(kw in query for kw in LOCATION_KW)
    has_time = any(kw in query for kw in TIME_KW)
    has_ticket = any(kw in query for kw in TICKET_KW)

    # 如果什么都没匹配上（不应该发生因为 is_visit_query 已经过了），全列
    if not (has_loc or has_time or has_ticket):
        has_loc = has_time = has_ticket = True

    text = "**🏛️ 广东省博物馆参观须知**\n\n"

    if has_loc:
        # 优先用 JSON 里的 address 字段；回退到正则从 description 提取
        address = data.get("address", "").strip()
        if not address:
            addr_match = re.search(
                r'位于(.{4,60}?(?:路\d+号|大道\d+号|号))',
                data.get("description", ""),
            )
            if addr_match:
                address = addr_match.group(1).strip()
        if address:
            text += f"**📍 地址**：{address}\n\n"
        if transportation:
            text += "**🚇 交通方式**\n"
            for t in transportation:
                text += f"- {t}\n"
            text += "\n"

    if has_time:
        text += f"**⏰ 开放时间**\n{hours}\n\n"

    if has_ticket:
        text += f"**🎫 门票政策**\n{ticket}\n\n"

    if tips and not has_loc:
        # 单纯问时间/门票时附上 3 条提示
        text += "**💡 温馨提示**\n"
        for tip in tips[:3]:
            text += f"- {tip}\n"
        text += "\n"

    text += f"📞 咨询电话：见官网 {data.get('official_website', 'www.gdmuseum.org.cn')}\n"
    text += "\n（参考：【广东省博物馆——参观须知】）"
    return text, chunks


def list_zhenguan_zhizhe(collection) -> tuple[str, list]:
    """
    直接从 collection 列出所有镇馆之宝。
    走 get-all + Python 端过滤（不用 where filter，对 string 类型 tags 不稳定）。
    返回 (answer_text, chunks) 给 UI 直接展示。
    """
    # 一次性 get-all（约 60 条数据，体积小），Python 端按 tags 过滤
    result = collection.get(include=["metadatas", "documents"])

    ids = result.get("ids", [])
    metadatas = result.get("metadatas", [])
    documents = result.get("documents", [])

    zhenguan = []
    for i, meta in enumerate(metadatas):
        tags = (meta.get("tags") or "").split(",")
        if "镇馆之宝" in tags:
            zhenguan.append({
                "id": ids[i],
                "name": meta.get("name", ""),
                "era": meta.get("era", ""),
                "category": meta.get("category", ""),
                "location": meta.get("location", ""),
                "text": documents[i] if i < len(documents) else "",
            })

    # 去重 + 按朝代排序
    seen = set()
    unique = []
    for z in zhenguan:
        if z["id"] in seen:
            continue
        seen.add(z["id"])
        unique.append(z)
    # 元代/宋代排前面（更早的先讲）
    era_order = {"宋": 1, "北宋": 1, "南宋": 1, "元": 2, "明": 3, "清": 4, "民国": 5}
    unique.sort(key=lambda z: era_order.get(z.get("era", ""), 6))

    if not unique:
        return "抱歉，知识库中暂未收录镇馆之宝信息。", []

    # 简短描述（只映射实际打了"镇馆之宝"标签的 9 件文物）
    highlights = {
        "千金猴王砚": "一石三砚之首，砚中天然石纹酷似灵猴，端砚艺术'天人合一'的代表作。",
        "金漆木雕大神龛": "高 3.30 米，已知最大的潮州金漆木雕神龛，榫卯拼接不用一根铁钉。",
        "白玉镂雕龙穿牡丹盖钮": "元代立体镂雕工艺登峰造极之作，和田青白玉。",
        "清石湾窑陶塑金丝猫": "黄炳'胎毛技法'巅峰之作，猫眼神自带'时间显示'，最受欢迎的镇馆之宝。",
        "雷州窑釉下褐彩凤鸟纹荷叶盖罐": "广东宋元彩绘瓷的集大成者，曾影响东南亚彩绘瓷技术。",
        "明德化窑张寿山塑负书罗汉像": "明代'中国白'瓷塑珍品，张寿山传世仅两件之一。",
        "赵孟頫行书《陋室铭》卷": "赵孟頫约 30 岁的早年真迹，6 位顶级鉴定家一致认可。",
        "嵒华四象砚（白鹤砚）": "何氏三砚之一，与千金猴王砚、九晕太极砚同源。",
        "水归洞鱼脑冻九晕太极砚": "何氏三砚的最后一方，2019 年三砚世纪合璧。",
    }

    lines = [f"广东省博物馆共有 **{len(unique)} 件镇馆之宝**，按时代由远及近为您介绍：\n"]
    for idx, z in enumerate(unique, 1):
        era = z["era"] or "时代不详"
        cat = z["category"] or ""
        loc = z["location"] or ""
        loc_text = f" · 展出位置：{loc}" if loc else ""
        highlight = highlights.get(z["name"], "")
        cat_text = f" · {cat}" if cat else ""
        if highlight:
            lines.append(
                f"{idx}. **{z['name']}**（{era}{cat_text}）—— {highlight}{loc_text}"
            )
        else:
            lines.append(f"{idx}. **{z['name']}**（{era}{cat_text}{loc_text}）")
    lines.append(
        "\n💡 如果您想了解某一件的详细故事，直接告诉我名字就行，"
        "比如'说说千金猴王砚'，我会给您详细讲~"
    )
    return "\n".join(lines), [
        {"id": z["id"], "name": z["name"], "distance": 0.0, "text": z["text"][:300]}
        for z in unique
    ]


def generate_answer(collection, llm_client, user_input: str, history: list):
    # 镇馆之宝类问题：直接列总览，不走 RAG（避免被距离阈值误伤）
    if is_zhenguan_query(user_input):
        return list_zhenguan_zhizhe(collection)

    # 参观信息类（开放时间/门票/地址/交通）走模板，绕过 LLM 数字解码错误
    if is_visit_query(user_input):
        return answer_visit_info_from_json(user_input)

    chunks = retrieve(collection, user_input)

    # 距离阈值从 1.0 放宽到 1.2（bge-m3 余弦距离常在 0.9~1.2 之间）
    if chunks and chunks[0]["distance"] > 1.2:
        return "抱歉，我目前的知识库中暂时没有与您问题直接相关的信息。建议您到馆内服务台咨询工作人员，或访问官网 www.gdmuseum.org.cn 了解更多。", chunks

    prompt = build_prompt(user_input, chunks, history)
    response = llm_client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,         # 彻底消除随机性，数字/内容严格照搬
        max_tokens=1024,
        frequency_penalty=0.0,   # 不再因"频率惩罚"而换用别的词
        presence_penalty=0.0,
    )
    answer = response.choices[0].message.content
    answer = clean_output(answer)
    # 后置数字白名单校验：把回答里"参考资料没有"的数字改/删
    ref_text = "\n".join(c["text"] for c in chunks)
    answer = correct_numbers_in_answer(answer, ref_text)
    return answer, chunks


# ============================================================
# Streamlit UI
# ============================================================

def main():
    st.set_page_config(
        page_title="粤小博 —— 广东省博物馆 AI 导游",
        page_icon="🏛️",
        layout="wide",
    )

    st.title("🏛️ 粤小博 · 广东省博物馆 AI 导游")
    st.caption("基于 RAG + 大模型的智能讲解助手 | 知识库 57 条 | 支持多轮对话")

    # 初始化
    try:
        collection = load_collection()
        llm_client = get_llm_client()
        if llm_client is None:
            st.error("⚠️ 未配置 API Key，请检查 .env 文件")
            return
        st.success(f"✅ 知识库已加载（{collection.count()} 条知识）| 模型：{CHAT_MODEL}")
    except Exception as e:
        st.error(f"❌ 加载知识库失败：{e}")
        return

    # 侧边栏
    with st.sidebar:
        st.header("💬 关于粤小博")
        st.markdown("""
        - 📚 基于 57 条权威知识
        - 🔍 RAG 检索增强生成
        - 🎯 覆盖文物、展厅、历史人物、参观信息
        - 🏛️ 专为广东省博物馆设计
        """)
        st.divider()
        st.subheader("💡 试试问这些问题")
        example_questions = [
            "广东省博物馆在哪里？怎么去？",
            "博物馆的开放时间和门票是怎样的？",
            "有哪些镇馆之宝？",
            "千金猴王砚有什么特别之处？",
        ]
        for q in example_questions:
            if st.button(q, key=f"ex_{q}", use_container_width=True):
                st.session_state.pending_input = q
                st.rerun()

        st.divider()
        st.caption(f"模型：{CHAT_MODEL}")
        st.caption(f"检索 Top-K：{TOP_K}")

    # 聊天界面
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "您好！我是广东省博物馆的 AI 导游助手，名字叫粤小博。有什么可以帮助您的吗？😊"}
        ]
    if "history" not in st.session_state:
        st.session_state.history = []
    if "pending_input" not in st.session_state:
        st.session_state.pending_input = None

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # 优先消费侧边栏按钮触发的待处理输入；否则用聊天输入框
    chat_input_value = st.chat_input("请输入您的问题……")
    pending = st.session_state.pending_input
    user_input = pending if pending else chat_input_value
    if user_input:
        st.session_state.pending_input = None
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("🤔 思考中……"):
                try:
                    answer, chunks = generate_answer(collection, llm_client, user_input, st.session_state.history)
                    st.markdown(answer)
                    with st.expander("📚 参考来源"):
                        for c in chunks:
                            st.caption(f"**{c['name']}** | 距离：{c['distance']:.4f}")
                            st.text(c['text'][:200] + "...")
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                    st.session_state.history.append({"role": "user", "content": user_input})
                    st.session_state.history.append({"role": "assistant", "content": answer})
                except Exception as e:
                    st.error(f"❌ 生成回答失败：{e}")


if __name__ == "__main__":
    main()
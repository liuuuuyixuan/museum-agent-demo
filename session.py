"""
会话状态机与会话对象

为粤小博（广东省博物馆 AI 导游）定义：
1. SessionState  —— 会话状态枚举
2. Intent        —— 用户意图（状态机事件）
3. classify_intent —— 基于规则的意图分类器（可替换为 LLM 分类）
4. Session       —— 会话对象，维护单次对话的完整上下文
5. SessionStateMachine —— 转移表驱动的有限状态机
6. SessionManager —— 多会话管理器（为 Web 界面做准备）

用法:
    from session import SessionManager, SessionStateMachine, classify_intent

    mgr = SessionManager()
    sm = SessionStateMachine()
    sess = mgr.create()
    sm.handle_event(sess, classify_intent("你好"))
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


# ============================================================
# 会话状态
# ============================================================

class SessionState(str, Enum):
    """会话所处的状态。"""

    NEW = "new"                # 会话刚创建，尚未交互
    IDLE = "idle"              # 等待用户提问（正常稳态）
    PROCESSING = "processing"  # 检索阶段（瞬态）
    GENERATING = "generating"  # LLM 流式生成阶段（可被打断，瞬态）
    INTERRUPTED = "interrupted"  # 刚被打断（瞬态，马上进入下一轮）
    CLARIFYING = "clarifying"  # 等待用户澄清（意图模糊）
    FALLBACK = "fallback"      # 知识不足已兜底，等待用户重试
    ENDED = "ended"            # 会话结束（终态）


# ============================================================
# 用户意图（状态机事件）
# ============================================================

class Intent(str, Enum):
    """用户输入的意图分类，作为状态机的转移事件。"""

    GREET = "greet"                     # 打招呼/寒暄
    FAREWELL = "farewell"               # 告别/退出
    ASK_ARTIFACT = "ask_artifact"       # 询问某件文物
    ASK_EXHIBITION = "ask_exhibition"   # 询问展厅/楼层/展览
    ASK_VISIT = "ask_visit"             # 询问参观信息（时间/门票/交通）
    ASK_RECOMMEND = "ask_recommend"     # 要求推荐/镇馆之宝
    FOLLOW_UP = "follow_up"             # 指代追问（"还有类似的吗"）
    RESUME_TOPIC = "resume_topic"       # 回到刚才被打断的话题
    OFF_TOPIC = "off_topic"             # 无关话题
    UNKNOWN = "unknown"                 # 无法识别
    INTERRUPT = "interrupt"             # 打断信号（控制事件，非文本分类）


# 规则分类用关键词表
_INTENT_RULES: List[Tuple[Intent, Tuple[str, ...]]] = [
    (Intent.FAREWELL, ("再见", "拜拜", "bye", "退出", "结束", "谢谢再见", "88")),
    (Intent.GREET, ("你好", "您好", "嗨", "hi", "hello", "早上好", "下午好", "晚上好", "在吗", "哈喽")),
    (Intent.RESUME_TOPIC, (
        "继续刚才", "回到刚才", "接着说", "接着讲", "刚才说", "刚才讲到",
        "继续上一个", "回到上一个", "接着说下去", "继续刚才的",
    )),
    (Intent.ASK_VISIT, (
        "门票", "票价", "预约", "开放时间", "几点", "闭馆", "交通", "怎么去", "地址",
        "地铁", "公交", "停车", "免费", "参观须知", "咨询电话", "放票",
    )),
    (Intent.ASK_RECOMMEND, (
        "推荐", "最值得", "镇馆之宝", "必看", "精华", "有什么好看的", "不可错过", "代表作",
    )),
    (Intent.ASK_EXHIBITION, (
        "展厅", "展馆", "展览", "几楼", "楼层", "在几层", "哪个馆", "陈列", "分区",
    )),
    (Intent.FOLLOW_UP, (
        "还有吗", "还有类似的", "还有别的", "其他的", "再介绍", "继续说", "然后呢",
        "为什么", "它呢", "这个呢", "那个呢", "再多说", "详细点", "展开讲讲",
    )),
    (Intent.OFF_TOPIC, (
        "天气", "股票", "电影", "唱歌", "写诗", "编程", "翻译", "做数学题", "讲笑话",
    )),
]


def classify_intent(text: str) -> Intent:
    """基于规则的意图分类器。

    注意：这是占位实现，后续可替换为 LLM 分类（few-shot 或 function-call），
    接口保持 `(text: str) -> Intent` 不变即可。
    """
    lowered = text.lower().strip()
    for intent, keywords in _INTENT_RULES:
        for kw in keywords:
            if kw in lowered:
                return intent

    # 带问号或疑问词 → 默认按文物提问处理；否则视为无法识别
    if any(mark in text for mark in ("？", "?", "吗", "呢", "是什么", "介绍", "讲讲", "怎么样")):
        return Intent.ASK_ARTIFACT
    return Intent.UNKNOWN


# ============================================================
# 会话对象
# ============================================================

@dataclass
class TopicContext:
    """被打断时保存的旧话题快照（用于后续平滑恢复）。"""

    topic: str = ""                       # 话题描述
    entity: str = ""                      # 关联实体（文物/展厅名）
    question: str = ""                    # 未答完的用户提问
    chunks: List[Dict[str, Any]] = field(default_factory=list)  # 当时的检索缓存
    history_len: int = 0                  # 打断时的对话历史长度（用于回溯）


@dataclass
class Session:
    """单个会话的完整上下文。"""

    session_id: str
    state: SessionState = SessionState.NEW
    # 对话历史：[{"role": "user"/"assistant", "content": str}, ...]
    history: List[Dict[str, str]] = field(default_factory=list)
    turn_count: int = 0                       # 已完成的问答轮次
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    # ---- 上下文记忆（支撑多轮追问与个性化） ----
    current_intent: Optional[Intent] = None   # 最近一次识别的意图
    current_topic: str = ""                   # 最近讨论的话题
    current_entity: str = ""                  # 最近讨论的实体（文物/展厅名）
    last_question: str = ""                   # 最近一次用户提问（未答完也记录）
    last_chunks: List[Dict[str, Any]] = field(default_factory=list)  # 上轮检索缓存（供追问复用）
    slots: Dict[str, Any] = field(default_factory=dict)              # 已收集的信息槽位

    # ---- 打断与话题恢复 ----
    interrupted: bool = False                 # 是否发生过打断
    topic_stack: List["TopicContext"] = field(default_factory=list)  # 被打断的话题栈

    # ---- 常用方法 ----
    def add_message(self, role: str, content: str) -> None:
        """追加一条对话消息并刷新活跃时间。"""
        self.history.append({"role": role, "content": content})
        self.updated_at = time.time()

    def touch(self) -> None:
        """刷新最近活跃时间。"""
        self.updated_at = time.time()

    def is_expired(self, ttl: float) -> bool:
        """判断会话是否超时（秒）。"""
        return (time.time() - self.updated_at) > ttl

    def to_dict(self) -> Dict[str, Any]:
        """序列化（供 Web API / 持久化使用）。"""
        return {
            "session_id": self.session_id,
            "state": self.state.value,
            "turn_count": self.turn_count,
            "current_intent": self.current_intent.value if self.current_intent else None,
            "current_topic": self.current_topic,
            "current_entity": self.current_entity,
            "last_question": self.last_question,
            "interrupted": self.interrupted,
            "pending_topics": len(self.topic_stack),
            "history": self.history,
            "slots": self.slots,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


# ============================================================
# 状态机
# ============================================================

class SessionStateMachine:
    """转移表驱动的会话状态机。

    显式转移表覆盖常规路径；未覆盖的路径走 `_default_transition`，
    保证任何 (state, event) 都有确定的下一个状态。
    """

    TRANSITIONS: Dict[Tuple[SessionState, Intent], SessionState] = {
        # ---- 从 NEW ----
        (SessionState.NEW, Intent.GREET): SessionState.IDLE,
        (SessionState.NEW, Intent.FAREWELL): SessionState.ENDED,
        (SessionState.NEW, Intent.ASK_ARTIFACT): SessionState.PROCESSING,
        (SessionState.NEW, Intent.ASK_EXHIBITION): SessionState.PROCESSING,
        (SessionState.NEW, Intent.ASK_VISIT): SessionState.PROCESSING,
        (SessionState.NEW, Intent.ASK_RECOMMEND): SessionState.PROCESSING,
        (SessionState.NEW, Intent.FOLLOW_UP): SessionState.PROCESSING,
        (SessionState.NEW, Intent.OFF_TOPIC): SessionState.FALLBACK,
        (SessionState.NEW, Intent.UNKNOWN): SessionState.PROCESSING,

        # ---- 从 IDLE ----
        (SessionState.IDLE, Intent.GREET): SessionState.IDLE,
        (SessionState.IDLE, Intent.FAREWELL): SessionState.ENDED,
        (SessionState.IDLE, Intent.ASK_ARTIFACT): SessionState.PROCESSING,
        (SessionState.IDLE, Intent.ASK_EXHIBITION): SessionState.PROCESSING,
        (SessionState.IDLE, Intent.ASK_VISIT): SessionState.PROCESSING,
        (SessionState.IDLE, Intent.ASK_RECOMMEND): SessionState.PROCESSING,
        (SessionState.IDLE, Intent.FOLLOW_UP): SessionState.PROCESSING,
        (SessionState.IDLE, Intent.OFF_TOPIC): SessionState.FALLBACK,
        (SessionState.IDLE, Intent.UNKNOWN): SessionState.PROCESSING,

        # ---- 从 FALLBACK：用户重试或新问题 ----
        (SessionState.FALLBACK, Intent.GREET): SessionState.IDLE,
        (SessionState.FALLBACK, Intent.FAREWELL): SessionState.ENDED,
        (SessionState.FALLBACK, Intent.OFF_TOPIC): SessionState.FALLBACK,

        # ---- 从 CLARIFYING ----
        (SessionState.CLARIFYING, Intent.GREET): SessionState.IDLE,
        (SessionState.CLARIFYING, Intent.FAREWELL): SessionState.ENDED,
        (SessionState.CLARIFYING, Intent.OFF_TOPIC): SessionState.FALLBACK,

        # ---- 从 INTERRUPTED：被打断后，与新输入交互 ----
        (SessionState.INTERRUPTED, Intent.GREET): SessionState.IDLE,
        (SessionState.INTERRUPTED, Intent.FAREWELL): SessionState.ENDED,
        (SessionState.INTERRUPTED, Intent.OFF_TOPIC): SessionState.FALLBACK,
        (SessionState.INTERRUPTED, Intent.RESUME_TOPIC): SessionState.PROCESSING,
    }

    @staticmethod
    def _default_transition(state: SessionState, event: Intent) -> SessionState:
        """转移表未覆盖时的兜底规则。"""
        if state is SessionState.ENDED:
            return SessionState.ENDED          # 终态不转移
        if event is Intent.FAREWELL:
            return SessionState.ENDED          # 任何稳态下告别都结束会话
        if event is Intent.GREET:
            return SessionState.IDLE
        # 其余（各类提问/追问/未知）统一进入处理流程
        return SessionState.PROCESSING

    def handle_event(self, session: Session, event: Intent) -> SessionState:
        """根据 (当前状态, 事件) 计算并应用状态转移。"""
        key = (session.state, event)
        new_state = self.TRANSITIONS.get(key)
        if new_state is None:
            new_state = self._default_transition(session.state, event)

        old_state = session.state
        session.state = new_state
        session.current_intent = event
        session.touch()
        return new_state

    def resolve_answer(
        self,
        session: Session,
        retrieval_hit: bool,
        need_clarify: bool = False,
    ) -> SessionState:
        """回答生成后的结果驱动转移（PROCESSING 的出口）。

        参数:
            retrieval_hit: 检索是否命中相关知识
            need_clarify:  意图是否模糊、需要向用户追问
        """
        if need_clarify:
            new_state = SessionState.CLARIFYING
        elif not retrieval_hit:
            new_state = SessionState.FALLBACK
        else:
            new_state = SessionState.IDLE

        session.state = new_state
        session.turn_count += 1
        session.touch()
        return new_state

    def start_generating(self, session: Session) -> SessionState:
        """进入流式生成阶段（仅当处于 PROCESSING 时有效）。"""
        if session.state is SessionState.PROCESSING:
            session.state = SessionState.GENERATING
            session.touch()
        return session.state

    def on_interrupt(self, session: Session) -> bool:
        """处理打断：把旧话题快照压入栈，进入 INTERRUPTED 瞬态。

        仅当处于 GENERATING / PROCESSING 时可被打断。
        返回是否打断成功。
        """
        if session.state not in (SessionState.GENERATING, SessionState.PROCESSING):
            return False

        ctx = TopicContext(
            topic=session.current_topic,
            entity=session.current_entity,
            question=session.last_question,
            chunks=list(session.last_chunks),
            history_len=len(session.history),
        )
        session.topic_stack.append(ctx)
        session.interrupted = True
        session.state = SessionState.INTERRUPTED
        session.touch()
        return True

    def resume_topic(self, session: Session) -> Optional["TopicContext"]:
        """弹出最近一个被打断的话题，恢复上下文。

        无话题可恢复时返回 None。
        """
        if not session.topic_stack:
            return None
        ctx = session.topic_stack.pop()
        session.current_topic = ctx.topic
        session.current_entity = ctx.entity
        session.last_chunks = ctx.chunks
        session.state = SessionState.PROCESSING
        session.touch()
        return ctx


# ============================================================
# 会话管理器
# ============================================================

class SessionManager:
    """维护多个会话（内存版），支持过期清理。

    迁移到 Web（Streamlit/Gradio/FastAPI）时，只需把底层存储
    换成 Redis/数据库，对外接口保持一致。
    """

    def __init__(self, ttl: float = 1800.0):
        self._sessions: Dict[str, Session] = {}
        self.ttl = ttl

    def create(self, session_id: Optional[str] = None) -> Session:
        """创建新会话。"""
        sid = session_id or uuid.uuid4().hex
        sess = Session(session_id=sid)
        self._sessions[sid] = sess
        return sess

    def get(self, session_id: str) -> Optional[Session]:
        """按 ID 获取会话（不存在返回 None）。"""
        return self._sessions.get(session_id)

    def get_or_create(self, session_id: str) -> Session:
        """获取或创建会话。"""
        sess = self.get(session_id)
        if sess is None:
            sess = self.create(session_id=session_id)
        return sess

    def remove(self, session_id: str) -> None:
        """删除会话。"""
        self._sessions.pop(session_id, None)

    def cleanup_expired(self) -> int:
        """清理超时会话，返回清理数量。"""
        expired = [sid for sid, s in self._sessions.items() if s.is_expired(self.ttl)]
        for sid in expired:
            self._sessions.pop(sid, None)
        return len(expired)

    def __len__(self) -> int:
        return len(self._sessions)

    def __contains__(self, session_id: str) -> bool:
        return session_id in self._sessions

    def __iter__(self):
        return iter(self._sessions.values())


# ============================================================
# 自测
# ============================================================

if __name__ == "__main__":
    mgr = SessionManager()
    sm = SessionStateMachine()

    # 模拟一段对话
    sess = mgr.create()
    print(f"创建会话: {sess.session_id[:8]}...  状态={sess.state.value}")

    # 1. 问候
    sm.handle_event(sess, classify_intent("你好"))
    print(f"[你好]     -> {sess.state.value}")

    # 2. 询问镇馆之宝
    sm.handle_event(sess, classify_intent("有哪些镇馆之宝？"))
    print(f"[镇馆之宝] -> {sess.state.value}")
    sm.resolve_answer(sess, retrieval_hit=True)
    print(f"   回答后  -> {sess.state.value}")

    # 3. 追问
    sm.handle_event(sess, classify_intent("还有类似的吗？"))
    print(f"[还有吗]   -> {sess.state.value} (intent={sess.current_intent.value})")
    sm.resolve_answer(sess, retrieval_hit=True)
    print(f"   回答后  -> {sess.state.value}")

    # 4. 无关话题
    sm.handle_event(sess, classify_intent("今天天气怎么样"))
    print(f"[天气]     -> {sess.state.value} (intent={sess.current_intent.value})")

    # 4.5 打断与恢复
    sm.handle_event(sess, classify_intent("千金猴王砚有什么特别之处？"))
    sess.last_question = "千金猴王砚有什么特别之处？"
    sess.current_entity = "千金猴王砚"
    sm.start_generating(sess)
    print(f"[开始生成] -> {sess.state.value}")
    sm.on_interrupt(sess)
    print(f"[打断]     -> {sess.state.value} (话题栈 {len(sess.topic_stack)})")
    sm.handle_event(sess, classify_intent("继续刚才的话题"))
    print(f"[继续]     -> {sess.state.value} (intent={sess.current_intent.value})")
    ctx = sm.resume_topic(sess)
    print(f"   恢复话题 -> {ctx.entity if ctx else '无'} (栈剩 {len(sess.topic_stack)})")

    # 5. 告别
    sm.handle_event(sess, classify_intent("再见"))
    print(f"[再见]     -> {sess.state.value}")

    # 6. 终态后再输入应保持不变
    sm.handle_event(sess, classify_intent("再问一个问题"))
    print(f"[终态追问] -> {sess.state.value}")

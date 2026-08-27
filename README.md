# 广东省博物馆 AI 导游（粤小博）v1.2

> **项目定位**：景点知识库驱动的讲解 AI——文旅智能体  
> **当前阶段**：知识库 + RAG 对话 + 会话状态机 + 鲁棒性优化（流式输出、打断、话题恢复、幻觉校验、在线评估）  
> **日期**：2026-08-25

---

## 一、快速开始

### 1.1 环境要求
- Python 3.10+
- pip（推荐使用独立虚拟环境 / conda 环境）

### 1.2 安装依赖
```bash
# 建议先激活你的项目环境，再安装依赖
pip install -r requirements.txt
```

### 1.3 配置 API 密钥
复制 `.env.example` 为 `.env`，填入 API Key：

```powershell
Copy-Item .env.example .env
# 编辑 .env，填入真实密钥
```

### 1.4 构建知识库（如果 chroma_db 损坏或需要重建）
```bash
python knowledge_base/build_kb.py
```

### 1.5 运行对话
```bash
python chat.py
```
启动后可选运行 8 个预设测试问题，然后进入交互对话模式。

**交互操作说明：**
- 直接输入问题，AI 会**流式输出**回答（打字机效果）（为完成后置校验已关闭，可在.env文件中通过添加 USE_POST_CHECK=false 关闭后置校验打开流式输出）
- 生成过程中按 **回车** 可**打断**当前回答
- 被打断后说「**继续刚才的**」可回到之前的话题，重新完整回答
- 输入 `quit` / `退出` 结束对话

---

## 二、目录结构

```
museum-agent_v1.0/
│
├── chat.py                          # 主程序：RAG 对话（流式输出、可打断）
├── session.py                       # 会话状态机与会话对象（Session/Intent/状态转移）
├── requirements.txt                 # Python 依赖
├── .env                             # 实际配置（真实密钥，勿提交，被 .gitignore 忽略）
├── .gitignore                       # 忽略 .env、__pycache__ 等
├── README.md                        # 本文件
│
├── knowledge_base/
    ├── __init__.py                  # 模块初始化
    ├── schema.py                    # 数据模型（7 个 dataclass）
    ├── build_kb.py                  # 知识库构建脚本
    ├── query_test.py                # 检索质量测试脚本
    │
    ├── data/                        # 结构化知识数据（JSON）
    │   ├── museum_info.json         #   博物馆概况
    │   ├── exhibitions.json         #   5 大常设展厅
    │   ├── artifacts.json           #   32 件文物藏品
    │   ├── visit_info.json          #   参观须知
    │   ├── persons.json             #   8 位历史人物
    │   ├── crafts.json              #   5 类工艺技法
    │   └── services.json            #   5 个服务板块
    │
    └── chroma_db/                   # ChromaDB 向量库（已构建，57 条知识）
│
└── robustness/                      # 鲁棒性优化模块
    ├── evaluator.py                 #   完整性/一致性评估器（在线+离线）
    ├── prompt_and_postcheck_v5.py   #   差异化 Prompt + 三级后置校验
    ├── run_experiment_v5_embedding.py  # 对比实验脚本（v5.3 最优版）
    ├── A部分交付报告.md
    ├── README.md
    ├── testset/
    │   └── testset_50.json          #   50 条测试数据集
    └── results/                     #   实验与对比结果
```

---

## 三、文件说明

### 3.1 主程序

| 文件 | 说明 |
|------|------|
| `chat.py` | RAG 对话主程序。AI 导游人设"粤小博"。支持多轮对话、**流式输出**、**用户打断（回车键）**、**话题恢复**、**幻觉后置校验**、**在线评估打分**、批量检索加速、LLM 输出清洗 |
| `session.py` | 会话状态机与会话对象。定义 `SessionState`（8 个状态）、`Intent`（意图/事件）、`Session`（会话上下文）、`TopicContext`（话题快照）、`SessionStateMachine`（转移表驱动的状态机）、`SessionManager`（多会话管理） |
| `requirements.txt` | 依赖：`chromadb`、`openai`、`python-dotenv`、`matplotlib`、`numpy` |
| `.env` | 实际配置（真实密钥） |
| `.gitignore` | 忽略 `.env`、`__pycache__/`、虚拟环境等 |

### 3.2 知识库核心

| 文件 | 说明 |
|------|------|
| `schema.py` | 定义了 7 个数据类：`MuseumInfo`、`ExhibitionHall`、`Artifact`、`VisitInfo`、`Person`、`CraftTechnique`、`MuseumService`。每个类都有 `to_chunk_text()` 方法将结构化数据转为 Embedding 文本 |
| `build_kb.py` | 读取 `data/` 下所有 JSON → 生成 chunk 文本 → 调用 Embedding API → 写入 ChromaDB |
| `query_test.py` | 检索质量测试，含 18 个预设问题，支持评估和交互式搜索 |

### 3.3 知识数据

| 文件 | 条目数 | 内容 |
|------|:---:|------|
| `museum_info.json` | 1 | 广东省博物馆概况，含完整十大镇馆之宝列表、建筑特色、馆藏规模 |
| `exhibitions.json` | 5 | 广东历史文化陈列、自然资源展览、潮州木雕艺术展、馆藏历代陶瓷展、端砚艺术展（含精确楼层） |
| `artifacts.json` | 32 | 涵盖镇馆之宝、书画、陶瓷、端砚、青铜器、外销艺术品、自然标本等 13 个品类 |
| `visit_info.json` | 1 | 开放时间、门票预约、交通方式、导览服务、设施、温馨提示、咨询电话 |
| `persons.json` | 8 | 陈白沙、张之洞、六祖惠能、黄炳、商承祚、赵孟頫、陈容、何蓬洲 |
| `crafts.json` | 5 | 潮州木雕、端砚制作、广彩、石湾陶塑、广钟 |
| `services.json` | 5 | 临展特展、教育活动与研学、数字展厅与线上资源、文创产品与商店、建筑打卡指南 |

### 3.4 向量数据库

```
knowledge_base/chroma_db/
```
ChromaDB 持久化向量库，已包含 57 条知识的 Embedding 向量。可直接使用，无需重建。

### 3.5 鲁棒性模块

| 文件 | 说明 |
|------|------|
| `evaluator.py` | 完整性/一致性评估器。提供 `Evaluator` 类，含 `evaluate_online()`（在线轻量评估，每次回答后打分）与 `evaluate_batch()`（离线批量实验） |
| `prompt_and_postcheck_v5.py` | v5.3 最终版：按类别差异化 Prompt（`SYSTEM_PROMPT_OPTIMIZED`、`build_prompt_optimized`）+ 三级后置校验（`post_check`，含支撑率、风险等级、定向补全、数字强制校验） |
| `run_experiment_v5_embedding.py` | v5.3 最优实验脚本：完整向量检索 + 固定 baseline + 后置校验，生成对比报告 |
| `testset/testset_50.json` | 50 条测试数据集（8 个类别） |
| `results/` | 优化前后对比结果（`comparison_v5_real.md`） |

**鲁棒性开关**（`.env` 中配置，默认全开）：

| 变量 | 作用 |
|------|------|
| `USE_OPTIMIZED_PROMPT` | 是否使用优化后的差异化 Prompt |
| `USE_POST_CHECK` | 是否启用幻觉后置校验（回答展示前清洗） |
| `USE_ONLINE_EVAL` | 是否在每次回答后做在线评估打分 |
| `SHOW_EVAL` | 是否在终端打印评估指标 |

**实验结论**（v5.3 最优版，50 条测试集）：F1 综合从 0.722 提升到 **0.781**（+8.2%），其中参观信息类完整性提升 +59.2%。

---

## 四、技术架构

```
用户提问
    │
    ▼
意图识别（classify_intent，规则版）
    │
    ▼
会话状态机（SessionStateMachine：状态转移 + 话题栈）
    │
    ▼
ChromaDB 向量检索（Top-K=3）
    │  Embedding: BAAI/bge-m3 (SiliconFlow API)
    ▼
组装 Prompt（参考资料 + 对话历史 + 用户提问）
    │
    ▼
LLM 流式生成（stream=True，逐 token 输出，可被回车打断）
    │  Chat: Qwen/Qwen2.5-7B-Instruct (SiliconFlow API)
    ▼
输出清洗（去除 token 映射错误）
    │
    ▼
幻觉后置校验（post_check：三级策略 + 数字强制校验）★ 鲁棒性
    │
    ▼
在线评估（Evaluator.evaluate_online：支撑率/幻觉率/数字保真）★ 鲁棒性
    │
    ▼
返回答案（含参考来源标注）
```

### 会话状态机

状态流转：

```
NEW ──问候──▶ IDLE ◀──回答完成──┐
 │            │                 │
 └─直接提问─▶ PROCESSING ─检索完成─▶ GENERATING ──生成完成──▶ IDLE
              ▲                    │
              │                按回车打断
              │                    ▼
              └──新提问/继续刚才的── INTERRUPTED
                                   │
                            说"继续刚才的"──▶ PROCESSING（弹栈恢复话题）
```

核心概念：

| 组件 | 说明 |
|------|------|
| `SessionState` | `new / idle / processing / generating / interrupted / clarifying / fallback / ended` 8 个状态 |
| `Intent` | 意图/事件：`greet / farewell / ask_artifact / ask_exhibition / ask_visit / ask_recommend / follow_up / resume_topic / off_topic / unknown / interrupt` |
| `TopicContext` | 被打断时保存的话题快照（话题、实体、未答完问题、检索缓存、历史长度） |
| `topic_stack` | 会话上的话题栈，支持多次打断嵌套、后进先出恢复 |
| `SessionManager` | 多会话管理器（含 TTL 过期清理），为 Web 界面做准备 |

**API 可替换**：使用 OpenAI 兼容接口，`.env` 中修改 `CHAT_BASE_URL`、`CHAT_MODEL` 即可切换对话厂商（DeepSeek、通义千问、OpenAI 等）。
注意 `EMBEDDING_*` 保持 SiliconFlow（知识库已用 `BAAI/bge-m3` 建好，更换需重建）。

---

## 五、知识库统计

| 类别 | 数量 |
|------|:---:|
| 博物馆概况 | 1 |
| 常设展厅 | 5 |
| 文物藏品 | 32 |
| 参观信息 | 1 |
| 历史人物 | 8 |
| 工艺技法 | 5 |
| 服务板块 | 5 |
| **总计** | **57** |

### 文物分类
外销艺术品 7 · 陶瓷 6 · 绘画 4 · 自然标本 4 · 端砚 3 · 青铜器 1 · 木雕 1 · 潮州木雕 1 · 出水文物 1 · 乐器 1 · 钟表 1 · 玉器 1 · 书法 1

---

## 六、数据来源说明

所有知识数据经过以下权威渠道交叉验证：

- 广东省博物馆官网（www.gdmuseum.org.cn）
- 百度百科
- 光明日报、央视新闻、羊城晚报等媒体报道
- 学术研究文献

---

## 七、版本演进记录

### v1.0（相对于原始 MVP）

1. 金漆木雕大神龛年代"清代"→"民国"，尺寸补全
2. 白玉镂雕龙穿牡丹盖钮材质"青玉"→"青白玉"，名称纠正
3. 宋金项饰名称规范化，补全尺寸
4. 展厅位置补充精确楼层（4F/3夹层/3F）
5. 参观信息补全放票时间、爽约惩罚、优待政策、咨询电话
6. "镇馆之宝"检索命中率优化
7. Embedding 批量检索加速（8次API→1次）
8. LLM 文本重复生成修复（frequency_penalty + presence_penalty）
9. LLM 输出 token 映射错误（"D"乱码）后处理清洗

### v1.1（更新）

1. 新增 `session.py`：会话状态机（8 状态 + 11 意图/事件 + 转移表 + 话题栈）
2. 对话流程重构：`classify_intent → handle_event → answer_once` 统一管线
3. LLM 输出改为**流式生成**（打字机效果）
4. 新增**用户打断**：Windows 下生成中按回车即打断（`msvcrt` 检测）
5. 新增**话题恢复**：打断时旧话题压入 `topic_stack`，说"继续刚才的"弹栈恢复
6. 新增 `TopicContext` 话题快照，支持多次打断嵌套
7. 修复 `.env.example` 把 DeepSeek 误标为 Embedding 备选的问题
8. 新增 `.gitignore`，保护 `.env` 真实密钥不被提交
9. 修复 `CHAT_API_KEY=` 空字符串导致 key 回退失效的问题

### v1.2（合并鲁棒性部分）

1. 集成 `robustness/` 模块：`prompt_and_postcheck_v5.py`（优化 Prompt + 后置校验）+ `evaluator.py`（在线/离线评估）
2. `chat.py` 接入四个鲁棒性开关：`USE_OPTIMIZED_PROMPT` / `USE_POST_CHECK` / `USE_ONLINE_EVAL` / `SHOW_EVAL`
3. 生成后接入**幻觉后置校验**：三级策略（又对又全/对但不全/有幻觉）+ 数字强制校验
4. 回答后接入**在线评估**：支撑率、幻觉率、数字保真、风险等级，并落盘 `robustness/results/online_eval_log.jsonl`
5. 新增 `stats` 命令：对话中输入 `stats` 查看本场评估统计
6. 保留并兼容原会话状态机、流式输出、回车打断、话题恢复
7. `requirements.txt` 新增 `matplotlib`、`numpy`（实验脚本用）
8. 修正鲁棒性模块导入名（`prompt_and_postcheck` → `prompt_and_postcheck_v5`）

---

## 八、已知局限

- LLM 使用 Qwen2.5-7B 免费小模型，复杂问题回答质量有限
- 意图识别为**规则版**（关键词匹配），复杂/隐含意图识别有限
- 命令行交互，无图形界面；打断功能仅支持 Windows 控制台（回车键）
- 不支持语音输入/输出
- 不能处理图片（无多模态）
- 指代消解有限：已能识别"还有类似的吗"等追问意图，但尚未基于上一轮检索缓存做增强检索

---

## 九、下一步方向
- [ ] 换用更强的对话模型（DeepSeek / Qwen-Plus / GPT-4o）
- [ ] 添加 Web 聊天界面（Streamlit / Gradio）
- [x] 流式输出（typing effect）
- [x] 会话状态机 + 用户打断 + 话题恢复
- [ ] 意图识别升级为 LLM 分类 + 分策略检索（已有规则版意图分类，检索仍为统一策略）
- [ ] 多轮对话记忆增强（滑动窗口 + 语义摘要）
- [ ] 语音导游（ASR + TTS）
- [ ] 图文多模态检索
- [ ] Agent 化（工具调用、主动推荐、个性化）
---

## 十、联系方式
本项目为"景点知识库驱动的讲解 AI-文旅智能体"课题阶段性成果 v1.2。
如有问题请联系团队成员。

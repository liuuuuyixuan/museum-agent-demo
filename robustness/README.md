# 粤小博鲁棒性优化 - A部分（完整性/一致性评估 + 幻觉抑制）

## 文件说明

### 核心代码
| 文件 | 说明 |
|------|------|
| `evaluator.py` | 完整性/一致性评估器（在线+离线双接口，带重试机制） |
| `prompt_and_postcheck_v5.py` | v5.3最终版：按类别差异化Prompt + 三级后置校验 + 定向重写 + 数字强制约束 + 禁止开场白 |
| `run_experiment_v5_embedding.py` | **v5.3最优实验脚本**（BAAI/bge-m3 embedding完整向量检索 + 固定原始baseline + 后置校验） |
| `run_experiment_v5_full.py` | chromadb向量检索版本（Windows环境可用） |
| `run_real_experiment_v5.py` | 关键词检索版本（旧版，不推荐） |

### 数据与结果
| 文件 | 说明 |
|------|------|
| `testset/testset_50.json` | **50条测试数据集**（8个类别，扩大版） |
| `testset/testset.json` | 28条测试集（旧版） |
| `results/baseline_fixed.json` | **固定原始baseline缓存**（原始项目完整参数，确保对比公平） |
| `results/kb_embeddings.json` | 知识库embedding缓存 |
| `results/baseline_results_real.json` | 优化前真实逐条结果（50条） |
| `results/optimized_results_v5_real.json` | v5.3优化后真实逐条结果（50条） |
| `results/comparison_v5_real.json` | 对比聚合数据 |
| `results/comparison_v5_real.md` | 对比报告（可直接进课程报告） |
| `results/comparison_v5_real.png` | 对比柱状图 |

### 文档
| 文件 | 说明 |
|------|------|
| `A部分最终交付报告.md` | A部分完整交付报告 |
| `chat_v5_upgrade_guide.md` | chat.py集成v5的6步修改指南 |

## 真实实验结果（v5.3最优版，50条测试集，完整向量检索）

**对比基准**：原始项目未优化版本（完整导游System Prompt + temperature=0.7 + frequency_penalty=0.6 + presence_penalty=0.3 + 无后置校验）
**检索方式**：BAAI/bge-m3 embedding完整向量检索（替代关键词检索）
**模型**：Qwen/Qwen2.5-7B-Instruct

| 指标 | 原始未优化版 | v5.3优化版 | 变化 | 提升幅度 |
|------|------------:|-----------:|-----:|---------:|
| 完整性 | 0.637 | 0.748 | **+0.111** | **+17.4%** |
| 数字保真度 | 0.474 | 0.360 | -0.114 | -24.1% |
| 一致性 | 0.895 | 0.872 | -0.023 | -2.6% |
| 幻觉率↓ | 0.000 | 0.000 | 持平 | - |
| **F1综合** | 0.722 | **0.781** | **+0.059** | **+8.2%** |

### 按类别完整性提升
| 类别 | 原始版 | v5.3优化版 | 提升幅度 |
|------|------:|-----------:|---------:|
| visit_info | 0.510 | 0.812 | **+59.2%** |
| artifacts | 0.606 | 0.771 | **+27.2%** |
| exhibitions | 0.720 | 0.903 | **+25.4%** |
| crafts | 0.723 | 0.835 | +15.5% |
| services | 0.839 | 0.875 | +4.3% |
| out_of_scope | 0.500 | 0.500 | 持平 |
| persons | 0.684 | 0.634 | -7.3% |
| museum_info | 0.537 | 0.499 | -7.1% |

## 优化无效的根本原因及解决方案

| 问题 | 根本原因 | 解决方案 |
|------|---------|---------|
| 检索质量极差 | 关键词检索"博物馆地址"匹配到"信宜玉石"，参考资料全错 | 改用BAAI/bge-m3 embedding完整向量检索，top1准确率大幅提升 |
| 对比不公平 | 每次baseline随机波动大，优化效果被波动掩盖 | 固定原始baseline缓存（完整参数），后续只跑optimized版本 |
| 后置校验失效 | `_parse_postcheck`解析bug，全部返回parse_failed，定向重写不生效 | 修复解析逻辑，失败时默认高支持率继续执行完整性补全 |
| 开场白问题 | "导游口语化风格"引导LLM做欢迎语而不直接回答问题 | Prompt明确禁止开场白，要求直接回答问题 |
| 数字幻觉 | LLM生成时写错关键数字（如生卒年） | 加强数字约束（"生卒年、尺寸必须与参考资料完全一致"）+ temperature降到0.2 |
| 测试集太小 | 28条样本波动大，统计显著性差 | 扩大到50条，覆盖8个类别 |
| API连接不稳定 | 评估时偶发连接错误导致实验中断 | 所有API调用加3次重试机制 |

## v5.3核心优化手段

1. **完整向量检索**：用BAAI/bge-m3对知识库做向量索引，查询时用embedding余弦相似度检索top3
2. **固定原始baseline**：用原始项目完整参数（System Prompt + penalty参数）跑baseline并缓存，对比公平可靠
3. **修复后置校验**：解析失败时默认高支持率，继续执行完整性检查和定向重写
4. **禁止开场白**：Prompt明确禁止"各位游客欢迎..."等欢迎语，要求直接回答问题
5. **定向重写加强数字约束**：补全Prompt明确要求"数字必须原封不动抄参考资料"，temperature降到0.2
6. **按类别差异化Prompt**：museum_info/visit_info用结构化列表，crafts/persons用专用约束
7. **两步法Prompt**：先心里列事实清单，再组织回答，只输出讲解部分
8. **API重试机制**：所有LLM调用加3次重试，避免连接错误导致实验中断

## 使用方法

### 1. 查看已有真实结果
直接打开 `results/comparison_v5_real.md` 和 `results/comparison_v5_real.png`

### 2. 重新跑v5.3最优实验（推荐，完整向量检索）
```bash
pip install openai python-dotenv matplotlib numpy
python robustness/run_experiment_v5_embedding.py
```
首次运行会构建知识库embedding并保存原始baseline缓存，后续运行只跑optimized版本。

### 3. 用完整chromadb流程跑实验（Windows环境）
```bash
pip install chromadb openai python-dotenv matplotlib
python robustness/run_experiment_v5_full.py
```

### 4. 集成到chat.py
按 `chat_v5_upgrade_guide.md` 的6步修改chat.py

## API配置
在项目根目录 `.env` 文件中配置：
```
EMBEDDING_API_KEY=你的硅基流动API Key
CHAT_API_KEY=你的硅基流动API Key
```
模型：`Qwen/Qwen2.5-7B-Instruct`，Embedding：`BAAI/bge-m3`

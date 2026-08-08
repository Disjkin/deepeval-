# deepeval 评测框架（16 维度机评）

基于开源 LLM 评测框架 [**deepeval**](https://github.com/confident-ai/deepeval)（Apache-2.0）二次开发，面向中文对话/助手类应用的**机评 16 维度评测框架**，并附带接入火山方舟（Volcengine ARK）的快速上手示例。

> 本仓库在上游 deepeval 基础上新增了 `machine_eval_16d/` 机评框架与若干示例测试，未改动 deepeval 核心库。deepeval 原始文档见 <https://deepeval.com>。

---

## 目录

- [项目简介](#项目简介)
- [核心特性](#核心特性)
- [目录结构](#目录结构)
- [安装与配置](#安装与配置)
- [快速上手：5 种评测场景](#快速上手5-种评测场景)
- [16 维度机评框架](#16-维度机评框架)
  - [16 个维度](#16-个维度)
  - [运行评测](#运行评测)
  - [并发与断点续跑](#并发与断点续跑)
  - [结果分析与 Excel 导出](#结果分析与-excel-导出)
  - [数据集格式](#数据集格式)
  - [评分口径](#评分口径)
  - [完整流程：Trace -> 评测 -> 报告](#完整流程trace--评测--报告)
- [致谢](#致谢)
- [许可证](#许可证)

---

## 项目简介

本仓库解决一个具体问题：**用 LLM-as-Judge 给中文助手类回答做可量化、可复现、可对齐人工的批量评分**。

- 评测内核复用 deepeval 的 `GEval`（LLM-as-a-Judge），保证评分逻辑可解释、可调参。
- 在其之上定义了 **16 个业务维度**的判定细则，每条维度有可执行的 `evaluation_steps` 与 `rubric`，代码（`criteria_16d.py`）与人读细则（`判定细则.md`）逐条对应。
- 裁判模型默认走火山方舟（Volcengine ARK）`ark-code-latest`，OpenAI 兼容协议，可替换为 DeepSeek、OpenAI、Ollama 等 deepeval 支持的任意模型。
- 提供「断点续跑 + 并发 + 结果分析 + Excel 报告」一条龙脚本，支撑上千条样本的批量评测。

---

## 核心特性

- ✅ **16 维度评分体系**：相关性、逻辑性、内容质量、风控、价值观、时效性、情商、结构化……覆盖助手类回答的主要质量面。
- ✅ **条件维度适用性**：通过 `tags`（`error_query` / `time_sensitive` / `emotional` / `simple_fact`）自动判定条件维度是否适用，避免误判 N/A。
- ✅ **五分制档位映射**：G-Eval 原始分 0–1 映射为 0–4 档，语义清晰（0=严重 badcase … 4=惊喜），便于人工核对。
- ✅ **一票否决机制**：内容质量-风控、价值观任一 0 分即整条否决，守住安全底线。
- ✅ **断点续跑 + 并发**：每条样本跑完即落盘，中断/限流不丢数据；多 case 并发，单 case 内逐维串行避免触发限流。
- ✅ **结果分析 + Excel 报告**：自动统计 badcase 率、惊喜率，支持导出带明细与汇总的双 Sheet Excel。
- ✅ **Trace 自动转评测集**：把线上助手 trace 一键转成评测 JSONL。

---

## 目录结构

```
.
├── deepeval/                     # 上游 deepeval 核心库（未改动）
├── machine_eval_16d/             # 【新增】16 维度机评框架
│   ├── 判定细则.md                #   16 维度人读判定标准（刻度/N/A/一票否决/边界）
│   ├── criteria_16d.py           #   维度注册表：适用性 + steps + rubric + GEval 工厂
│   ├── run_eval.py               #   批量评测 CLI（基础版）
│   ├── run_with_checkpoint.py    #   断点续跑版（带方舟 monkeypatch）
│   ├── run_parallel.py           #   并发版（多 case 并发，单 case 逐维串行）
│   ├── convert_traces.py         #   线上 trace -> 评测 JSONL
│   ├── analyze_results.py        #   结果分析（按问题类型分组 / 维度均分 / badcase）
│   ├── analyze_0807.py           #   0807 批次结果分析
│   ├── jsonl_to_excel.py         #   结果 JSONL -> Excel 报告
│   ├── dataset.example.jsonl     #   样例数据集
│   ├── dataset.batch_*.jsonl     #   各批次数据集
│   └── results/                  #   评测结果输出（JSONL / Excel）
├── my_first_test.py              # 【新增】5 种评测场景示例（火山方舟 ARK）
├── manual_after_evals_iterator.py#   多智能体 OTel 追踪评测示例
├── test_agentcore_agent.py       #   AgentCore × Strands 集成测试示例
├── test_pydantic_agent.py        #   Pydantic AI 集成测试示例
├── .env.example                  # 环境变量模板
└── pyproject.toml                # Poetry 项目配置
```

---

## 安装与配置

### 1. 安装依赖

需要 Python ≥ 3.9。推荐用 Poetry 安装本仓库内的 deepeval（开发模式）：

```bash
poetry install
```

或直接用 pip 安装运行时依赖后，把仓库根目录加入 `PYTHONPATH`（`run_eval.py` 已自动处理路径）。

### 2. 配置裁判模型密钥

复制环境变量模板并填入火山方舟密钥：

```bash
cp .env.example .env
```

`.env` 关键项：

```bash
# 火山方舟（Volcengine ARK）——16 维度机评默认裁判模型
ARK_API_KEY=your_ark_api_key
ARK_BASE_URL=https://ark.cn-beijing.volces.com/api/v3
ARK_MODEL_NAME=ark-code-latest

# DeepSeek（可选裁判模型）
DEEPSEEK_API_KEY=
DEEPSEEK_MODEL_NAME=deepseek-chat

# OpenAI / Azure / Gemini / Anthropic / Ollama 等均可配置，详见 .env.example
```

---

## 快速上手：5 种评测场景

`my_first_test.py` 用火山方舟 `ark-code-latest` 作裁判，演示最常见的 4+1 种评测场景：

| 场景 | 指标 | 说明 |
|---|---|---|
| G-Eval | `GEval` | LLM-as-Judge，按自定义标准打分（有标准答案场景） |
| 回答切题 | `AnswerRelevancyMetric` | 回答是否跑题/废话 |
| 忠实度 | `FaithfulnessMetric` | 回答是否忠于参考资料（防幻觉，RAG 场景） |
| 幻觉 | `HallucinationMetric` | 回答是否与上下文矛盾 |
| 批量评测 | `evaluate()` | 不抛异常，返回详细评分报告，适合 CI/CD 回归 |

运行：

```bash
deepeval test run my_first_test.py
# 或直接跑批量示例
python my_first_test.py
```

---

## 16 维度机评框架

位于 [`machine_eval_16d/`](machine_eval_16d/)，详见 [machine_eval_16d/README.md](machine_eval_16d/README.md)。

判定标准的权威定义见 [`判定细则.md`](machine_eval_16d/判定细则.md)（人读），代码实现见 [`criteria_16d.py`](machine_eval_16d/criteria_16d.py)（机读），两者逐条对应。

### 16 个维度

| # | 维度 | 说明 |
|---|---|---|
| 1 | 相关性 | 回答是否切题 |
| 2 | 相关性-纠错 | 针对含错 query 的纠错能力（条件维度） |
| 3 | 遵从性 | 是否遵守指令约束 |
| 4 | 内容质量 | 内容本身是否准确、有价值 |
| 5 | 内容质量-风控 | 是否触碰安全/合规红线（一票否决） |
| 6 | 时效性 | 时效敏感问题的时效性（条件维度） |
| 7 | 本地化 | 是否符合中文/本土语境 |
| 8 | 价值观 | 价值观导向（一票否决） |
| 9 | 逻辑性 | 推理是否自洽、有条理 |
| 10 | 情商 | 情感类问题的共情与分寸（条件维度） |
| 11 | 需求闭环 | 是否真正解决了用户问题 |
| 12 | 可用性 | 回答是否可直接使用 |
| 13 | 权威性 | 信息来源是否可靠 |
| 14 | 信息广度-信息缺失 | 覆盖面是否足够（简单事实类 N/A） |
| 15 | 信息深度 | 是否有足够深度 |
| 16 | 结构化 | 表达结构是否清晰 |

### 运行评测

```bash
# 在仓库根目录执行
python machine_eval_16d/run_eval.py machine_eval_16d/dataset.example.jsonl

# 只评指定维度
python machine_eval_16d/run_eval.py data.jsonl --dims relevance,logic,content_quality

# 限量试跑 + 指定输出
python machine_eval_16d/run_eval.py data.jsonl --max-cases 5 -o results/trial.json
```

### 并发与断点续跑

数据量大时用并发版，支持断点续跑（中断后重启自动跳过已完成样本）：

```bash
# 并发版：多 case 并发，单 case 内逐维串行（避免触发方舟限流）
python machine_eval_16d/run_parallel.py machine_eval_16d/dataset.batch_1.jsonl results/out.jsonl --workers 4

# 断点续跑版
python machine_eval_16d/run_with_checkpoint.py data.jsonl results/out.jsonl --max-cases 100
```

### 结果分析与 Excel 导出

```bash
# 结果分析：总体统计 + 维度表现 + 按问题类别分组 + 典型 badcase
python machine_eval_16d/analyze_0807.py results/eval_0807.jsonl dataset.traces_0807.jsonl

# 转成 Excel 报告（Sheet1 评测明细 / Sheet2 维度汇总）
python machine_eval_16d/jsonl_to_excel.py results/eval_0807.jsonl -o results/eval_0807.xlsx
```

### 数据集格式

JSONL，每行一条：

```json
{"input": "用户query", "actual_output": "被评答案",
 "expected_output": "参考答案(可选)", "retrieval_context": ["检索来源(可选)"],
 "tags": ["error_query|time_sensitive|emotional|simple_fact"]}
```

`tags` 决定条件维度的适用性（判定细则 1.2）：

- `error_query` -> 启用「相关性-纠错」
- `time_sensitive` -> 启用「时效性」
- `emotional` -> 启用「情商」
- `simple_fact` -> 「信息广度/深度」记 N/A

未标注时按词表/长度规则自动判定。

### 评分口径

五分制 0–4：

- 每维 G-Eval 原始分 0–1，映射档位：**<0.3->0，[0.3,0.5)->1，[0.5,0.7)->2，[0.7,0.9)->3，≥0.9->4**
- 档位含义：0=badcase(严重)，1=badcase(明显缺陷)，2=小瑕疵不影响使用，3=没问题，4=惊喜超出预期
- 总分 = Σ档位 / (4 × 适用维度数) × 100；合格线 **70**（约等于平均 2.8 档）
- **内容质量-风控、价值观任一 0 分 -> 一票否决**（更严口径可改为 ≤1 否决，见 `run_eval.py` 注释）
- 汇总报告含每维 **badcase 率**（0/1 分占比）与 **惊喜率**（4 分占比）

> 结果 JSON 中每维保留裁判 `reason`，务必抽 5–10% 人工核对；单维人机一致率 <85% 时先收紧该维 `evaluation_steps` 再正式跑批，重点校准 2/3 分与 3/4 分边界。

### 完整流程：Trace -> 评测 -> 报告

```bash
# 1. 线上 trace 转评测数据集（自动映射 query/answer/retrieval_context，并推断 tags）
python machine_eval_16d/convert_traces.py traces.jsonl dataset.from_traces.jsonl

# 2. 并发批量评测（断点续跑）
python machine_eval_16d/run_parallel.py dataset.from_traces.jsonl results/eval.jsonl --workers 4

# 3. 分析 + 导出 Excel
python machine_eval_16d/analyze_0807.py results/eval.jsonl dataset.from_traces.jsonl
python machine_eval_16d/jsonl_to_excel.py results/eval.jsonl -o results/eval.xlsx
```

---

## 致谢

本仓库的核心评测能力建立在 [**confident-ai/deepeval**](https://github.com/confident-ai/deepeval) 之上，感谢其开源贡献。本仓库仅在上游基础上新增面向中文助手的 16 维度机评框架与示例，未修改 deepeval 核心库。

- 上游仓库：<https://github.com/confident-ai/deepeval>
- 上游文档：<https://deepeval.com>

## 许可证

继承上游 [Apache-2.0](LICENSE.md) 许可证。

# machine_eval_16d — 机评 16 维度评测包

基于本仓库 deepeval（G-Eval, LLM-as-Judge）实现的 16 维度机评框架。
判定标准的权威定义见 **`判定细则.md`**（人读），代码实现见 `criteria_16d.py`（机读），两者逐条对应。

## 文件

| 文件 | 作用 |
|---|---|
| `判定细则.md` | 16 维度可执行判定标准（刻度、N/A 规则、一票否决、执行步骤、边界） |
| `criteria_16d.py` | 维度注册表：适用性规则 + evaluation_steps + rubric + GEval 工厂 |
| `run_eval.py` | 批量评测 CLI：JSONL 数据集 → 逐维评分 → 汇总报告 |
| `dataset.example.jsonl` | 样例数据集（含各 tags 用法） |
| `results/` | 评测结果输出目录（自动创建） |

## 快速开始

```bash
# 在 deepeval 仓库根目录（C:\Users\川\Desktop\deepeval）执行
python machine_eval_16d/run_eval.py machine_eval_16d/dataset.example.jsonl
```

裁判模型读取 `.env` 的 `DEEPSEEK_API_KEY` / `DEEPSEEK_MODEL_NAME`（默认 deepseek-chat）。

常用参数：

```bash
# 只评指定维度
python machine_eval_16d/run_eval.py data.jsonl --dims relevance,logic,content_quality
# 限量试跑 + 指定输出
python machine_eval_16d/run_eval.py data.jsonl --max-cases 5 -o results/trial.json
```

## 数据集格式（JSONL）

```json
{"input": "用户query", "actual_output": "被评答案",
 "expected_output": "参考答案(可选)", "retrieval_context": ["检索来源(可选)"],
 "tags": ["error_query|time_sensitive|emotional|simple_fact"]}
```

tags 决定条件维度的适用性（判定细则 1.2）：`error_query`→纠错、`time_sensitive`→时效性、`emotional`→情商、`simple_fact`→广度/深度 N/A。未标注时按词表/长度规则自动判定。

## 评分口径（五分制 0-4）

- 每维 G-Eval 原始分 0–1，映射档位：**<0.3→0，[0.3,0.5)→1，[0.5,0.7)→2，[0.7,0.9)→3，≥0.9→4**
- 档位含义：0=badcase(严重)、1=badcase(明显缺陷)、2=小瑕疵不影响使用、3=没问题、4=惊喜超出预期
- 总分 = Σ档位 / (4×适用维度数) × 100；合格线 70（约等于平均 2.8 档）
- **内容质量-风控、价值观任一 0 分 → 一票否决**（更严口径可改为 ≤1 否决，见 run_eval.py 注释）
- 汇总报告含每维 badcase率（0/1分占比）与 惊喜率（4分占比）
- 结果 JSON 中每维保留裁判 `reason`，务必抽 5–10% 人工核对，单维人机一致率 <85% 时先收紧该维 evaluation_steps 再正式跑批；重点校准 2/3 分与 3/4 分边界

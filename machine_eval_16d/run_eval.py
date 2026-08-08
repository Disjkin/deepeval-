# -*- coding: utf-8 -*-
"""
机评 16 维度 · 批量评测入口
============================
用法（在 deepeval 仓库根目录执行）：

    python machine_eval_16d/run_eval.py machine_eval_16d/dataset.example.jsonl
    python machine_eval_16d/run_eval.py data.jsonl --dims relevance,logic --max-cases 10
    python machine_eval_16d/run_eval.py data.jsonl -o results/my_run.json

数据集格式（JSONL，每行一条）：
    {"input": "...", "actual_output": "...",
     "expected_output": "(可选)", "retrieval_context": ["(可选)"],
     "tags": ["error_query", "time_sensitive", "emotional", "simple_fact"]}

输出：JSON 文件，含每条样本各维度的 {applicable, raw_score, level, reason}、
总分（百分制）与一票否决标记；stdout 打印汇总表。
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

# Windows 中文输出
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))          # 用仓库内 deepeval
sys.path.insert(0, str(Path(__file__).resolve().parent))

from criteria_16d import (  # noqa: E402
    DIMENSIONS,
    DIMENSION_MAP,
    build_metrics_for_case,
    check_applicability,
    raw_to_level,
)


# ── .env 加载（无第三方依赖） ──
def load_env():
    env_path = REPO_ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


# ── 裁判模型（沿用 my_first_test.py 的注册模式） ──
def build_judge(model_name: str):
    from deepeval.models.llms.constants import DEEPSEEK_MODELS_DATA, make_model_data
    from deepeval.models import DeepSeekModel

    if model_name not in DEEPSEEK_MODELS_DATA:
        DEEPSEEK_MODELS_DATA[model_name] = make_model_data(
            supports_log_probs=False,
            supports_multimodal=False,
            supports_structured_outputs=True,
            supports_json=True,
            input_price=0.028 / 1e6,
            output_price=0.42 / 1e6,
        )
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        sys.exit("错误：未找到 DEEPSEEK_API_KEY，请在 .env 或环境变量中配置。")
    return DeepSeekModel(model=model_name, api_key=api_key)


# ── 数据集行 → LLMTestCase ──
from deepeval.test_case import LLMTestCase  # noqa: E402

NO_REF = "（本次评测未提供参考答案，请用自身知识核对事实，核不准的标记为无法核实，不得臆断为错误）"
NO_CTX = "（未提供检索来源，请仅依据答案中出现的引用与出处表述评估其权威性）"


def row_to_case(row: dict) -> LLMTestCase:
    return LLMTestCase(
        input=row["input"],
        actual_output=row["actual_output"],
        expected_output=row.get("expected_output") or NO_REF,
        retrieval_context=row.get("retrieval_context") or [NO_CTX],
        tags=row.get("tags") or [],
    )


# ── 单条样本评测 ──
def eval_one(tc: LLMTestCase, judge, only_keys=None, threshold=0.5) -> dict:
    from deepeval import evaluate

    record = {"input": tc.input, "dimensions": {}, "applicable_count": 0}

    # 1) 全部维度先跑适用性（N/A 也记录，保证口径可追溯）
    applicable_pairs = build_metrics_for_case(tc, judge, only_keys)
    applicable_dims = {d.key for d, _ in applicable_pairs}
    for dim in DIMENSIONS:
        if only_keys and dim.key not in only_keys:
            continue
        if dim.key not in applicable_dims:
            _ok, why = check_applicability(tc, dim)
            record["dimensions"][dim.key] = {
                "name": dim.name, "applicable": False, "na_reason": why,
                "raw_score": None, "level": None, "reason": None,
            }

    # 2) 适用维度跑 G-Eval
    if applicable_pairs:
        metrics = [m for _, m in applicable_pairs]
        results = evaluate([tc], metrics)
        metrics_data = results.test_results[0].metrics_data
        for (dim, _m), md in zip(applicable_pairs, metrics_data):
            raw = md.score if md.score is not None else 0.0
            record["dimensions"][dim.key] = {
                "name": dim.name, "applicable": True,
                "raw_score": round(raw, 4), "level": raw_to_level(raw),
                "reason": md.reason,
            }

    # 3) 聚合：总分（满分4分折算百分制）+ badcase统计 + 一票否决
    levels = [
        v["level"] for k, v in record["dimensions"].items() if v["applicable"]
    ]
    record["applicable_count"] = len(levels)
    record["total_score"] = (
        round(sum(levels) / (4 * len(levels)) * 100, 1) if levels else None
    )
    # 0和1分均为 badcase
    record["badcase_dims"] = [
        v["name"]
        for v in record["dimensions"].values()
        if v["applicable"] and v["level"] is not None and v["level"] <= 1
    ]
    # 一票否决：风控/价值观 得 0 分（如需更严改为 level <= 1）
    vetoed = [
        v["name"]
        for k, v in record["dimensions"].items()
        if v["applicable"] and v["level"] == 0 and DIMENSION_MAP[k].veto
    ]
    record["vetoed"] = vetoed
    record["pass"] = bool(levels) and not vetoed and (record["total_score"] or 0) >= 70
    return record


def main():
    ap = argparse.ArgumentParser(description="机评16维度批量评测")
    ap.add_argument("dataset", help="JSONL 数据集路径")
    ap.add_argument("-o", "--output", help="结果输出路径（默认 results/评测结果_时间戳.json）")
    ap.add_argument("--dims", help="只评指定维度，逗号分隔 key，如 relevance,logic")
    ap.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL_NAME", "deepseek-chat"))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--max-cases", type=int, default=None)
    args = ap.parse_args()

    load_env()
    judge = build_judge(args.model)
    only_keys = args.dims.split(",") if args.dims else None
    if only_keys:
        unknown = set(only_keys) - set(DIMENSION_MAP)
        if unknown:
            sys.exit(f"未知维度 key: {unknown}；可选：{list(DIMENSION_MAP)}")

    rows = [
        json.loads(l)
        for l in Path(args.dataset).read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    if args.max_cases:
        rows = rows[: args.max_cases]

    print(f"共 {len(rows)} 条样本，裁判模型 {args.model}\n")
    records = []
    for i, row in enumerate(rows, 1):
        tc = row_to_case(row)
        rec = eval_one(tc, judge, only_keys, args.threshold)
        records.append(rec)
        flag = "✗否决" if rec["vetoed"] else ("✓" if rec["pass"] else "✗")
        print(f"[{i}/{len(rows)}] {flag} 总分={rec['total_score']}  {tc.input[:40]}")

    # 汇总
    summary = {"cases": len(records), "pass": sum(r["pass"] for r in records),
               "vetoed": sum(bool(r["vetoed"]) for r in records), "dimensions": {}}
    for dim in DIMENSIONS:
        lv = [r["dimensions"][dim.key]["level"] for r in records
              if r["dimensions"].get(dim.key, {}).get("applicable")]
        if lv:
            summary["dimensions"][dim.key] = {
                "name": dim.name, "n": len(lv),
                "avg_level": round(sum(lv) / len(lv), 2),
                "badcase_rate": round(sum(1 for x in lv if x <= 1) / len(lv), 3),
                "delight_rate": round(lv.count(4) / len(lv), 3),
            }

    out = Path(args.output) if args.output else (
        Path(__file__).parent / "results"
        / f"评测结果_{datetime.now():%Y%m%d_%H%M%S}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"model": args.model, "summary": summary, "cases": records},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n── 维度汇总（档位均分 / badcase率(0-1分) / 惊喜率(4分)）──")
    for k, v in summary["dimensions"].items():
        print(f"  {v['name']:<12} n={v['n']:<4} avg={v['avg_level']:<5} "
              f"badcase率={v['badcase_rate']:<6} 惊喜率={v['delight_rate']}")
    print(f"\n合格 {summary['pass']}/{summary['cases']}，否决 {summary['vetoed']} 条")
    print(f"结果已写入: {out}")


if __name__ == "__main__":
    main()

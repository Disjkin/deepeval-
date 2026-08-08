# -*- coding: utf-8 -*-
"""
带代理禁用 + 断点续跑的评测包装器。
每跑完一条样本就追加写入结果 JSONL，中断后可续跑。

用法：
    python run_with_checkpoint.py <dataset.jsonl> <out.jsonl> [--dims ...] [--max-cases N]
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

# ── 关键：在导入 deepeval 之前禁用代理 ──
for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(k, None)
os.environ["NO_PROXY"] = "*"
# 方舟 ark-code-latest 路由到豆包推理模型（带 reasoning_content），单次调用较慢，
# 放宽 deepeval 单次尝试超时（秒），避免 88.5s 默认超时导致整批失败。
os.environ.setdefault("DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE", "300")

# Windows 中文输出
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from criteria_16d import (  # noqa: E402
    DIMENSIONS, DIMENSION_MAP, build_metrics_for_case,
    check_applicability, raw_to_level,
)
from deepeval.test_case import LLMTestCase  # noqa: E402

# ── 方舟 ark-code-latest 是推理模型，不支持 logprobs / n>1 ──
# deepeval 自带的 no_log_prob_support() 只识别 GPTModel/Azure，对 LiteLLMModel
# 误判为支持，导致 G-Eval 走 logprobs 路径被方舟拒绝。这里强制禁用 logprobs，
# 让 G-Eval 退回 schema(JSON) 打分路径。
import deepeval.metrics.g_eval.g_eval as _geval_mod  # noqa: E402
_geval_mod.no_log_prob_support = lambda model: True

# ── 方舟不支持 response_format=json_schema ──
# G-Eval 退回的 schema 路径会把 Pydantic schema 作为 response_format 传给 litellm，
# litellm 将其转成 {"type":"json_schema",...}，方舟 BadRequest 拒绝（实测）。
# 方舟支持 json_object 模式：这里改写 LiteLLMModel._generate / _a_generate，
# 把 response_format 从 schema 换成 {"type":"json_object"}——API 层只强制输出
# 合法 JSON，schema 形状仍由 G-Eval prompt 指定 + _parse_response 客户端校验
# （schema(**trim_and_load_json(content))）。
from deepeval.models import LiteLLMModel as _LiteLLM  # noqa: E402


def _ark_generate(self, prompt, schema=None):
    from litellm import completion
    params = self._completion_params(self._build_content(prompt))
    if schema:
        params["response_format"] = {"type": "json_object"}
    response = completion(**params)
    return self._parse_response(response, schema)


async def _ark_a_generate(self, prompt, schema=None):
    from litellm import acompletion
    params = self._completion_params(self._build_content(prompt))
    if schema:
        params["response_format"] = {"type": "json_object"}
    response = await acompletion(**params)
    return self._parse_response(response, schema)


_LiteLLM._generate = _ark_generate
_LiteLLM._a_generate = _ark_a_generate


def load_env():
    env_path = REPO_ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def build_judge(model_name: str):
    """裁判模型：火山方舟 ARK（OpenAI 兼容，经 LiteLLM 接入）。

    .env 需配置 ARK_API_KEY / ARK_BASE_URL / ARK_MODEL_NAME；
    model_name 参数保留以兼容 CLI，但默认读 ARK_MODEL_NAME。
    """
    from deepeval.models import LiteLLMModel

    api_key = os.environ.get("ARK_API_KEY")
    if not api_key:
        sys.exit("错误：未找到 ARK_API_KEY，请在 .env 中配置火山方舟密钥。")
    base_url = os.environ.get("ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/plan/v3")
    model_name = model_name or os.environ.get("ARK_MODEL_NAME", "ark-code-latest")
    # openai/ 前缀让 litellm 走 OpenAI 兼容协议打到自定义 base_url。
    # 关闭方舟推理模型的 thinking：ark-code-latest 默认生成长篇 reasoning_content，
    # 单维耗时可达 150s+；裁判只需直接打分，关掉后约 2-3s/维。
    return LiteLLMModel(
        model=f"openai/{model_name}",
        api_key=api_key,
        base_url=base_url,
        generation_kwargs={"extra_body": {"thinking": {"type": "disabled"}}},
    )


NO_REF = "（本次评测未提供参考答案，请用自身知识核对事实，核不准的标记为无法核实，不得臆断为错误）"
NO_CTX = "（未提供检索来源，请仅依据答案中出现的引用与出处表述评估其权威性）"


def row_to_case(row: dict) -> LLMTestCase:
    return LLMTestCase(
        input=row["input"], actual_output=row["actual_output"],
        expected_output=row.get("expected_output") or NO_REF,
        retrieval_context=row.get("retrieval_context") or [NO_CTX],
        tags=row.get("tags") or [],
    )


def eval_one(tc: LLMTestCase, judge, only_keys=None, threshold=0.5,
              max_retries=5, retry_delay=15) -> dict:
    # 逐维度串行 measure，避免 async 模式下一条样本 13 个维度同时并发触发
    # 方舟「System protection」限流；单维失败仅标记该维，不丢整条样本。
    record = {"input": tc.input, "dimensions": {}, "applicable_count": 0}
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

    for dim, metric in applicable_pairs:
        last_err = None
        for attempt in range(1, max_retries + 1):
            try:
                metric.measure(tc)
                raw = metric.score if metric.score is not None else 0.0
                record["dimensions"][dim.key] = {
                    "name": dim.name, "applicable": True,
                    "raw_score": round(raw, 4), "level": raw_to_level(raw),
                    "reason": metric.reason,
                }
                break
            except Exception as e:
                last_err = e
                # 限流/超时退避时间更长
                wait = retry_delay * attempt if attempt < max_retries else 0
                print(f"    ⚠ [{dim.name}] 第{attempt}次失败({type(e).__name__}): "
                      f"{str(e)[:80]}" + (f"，{wait}s 后重试" if wait else ""))
                if wait:
                    time.sleep(wait)
        else:
            record["dimensions"][dim.key] = {
                "name": dim.name, "applicable": True,
                "raw_score": None, "level": None,
                "reason": f"ERROR: {type(last_err).__name__}: {str(last_err)[:200]}",
            }

    levels = [v["level"] for k, v in record["dimensions"].items()
              if v["applicable"] and v["level"] is not None]
    record["applicable_count"] = len(levels)
    record["total_score"] = (
        round(sum(levels) / (4 * len(levels)) * 100, 1) if levels else None
    )
    vetoed = [
        v["name"] for k, v in record["dimensions"].items()
        if v["applicable"] and v["level"] == 0 and DIMENSION_MAP[k].veto
    ]
    record["vetoed"] = vetoed
    record["pass"] = bool(levels) and not vetoed and (record["total_score"] or 0) >= 70
    return record


def main():
    ap = argparse.ArgumentParser(description="机评16维度 - 断点续跑版")
    ap.add_argument("dataset", help="JSONL 数据集路径")
    ap.add_argument("output", help="输出 JSONL 路径（每行一条，追加写入）")
    ap.add_argument("--dims", help="只评指定维度，逗号分隔 key")
    ap.add_argument("--model", default=os.environ.get("ARK_MODEL_NAME", "ark-code-latest"))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--max-cases", type=int, default=None)
    ap.add_argument("--max-retries", type=int, default=3)
    args = ap.parse_args()

    load_env()
    judge = build_judge(args.model)
    only_keys = args.dims.split(",") if args.dims else None

    rows = [json.loads(l) for l in Path(args.dataset).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.max_cases:
        rows = rows[:args.max_cases]

    # 断点续跑：读取已完成行数
    out_path = Path(args.output)
    done = 0
    if out_path.exists():
        done = sum(1 for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip())
        print(f"续跑：已有 {done} 条结果，跳过")

    total = len(rows)
    for i, row in enumerate(rows, 1):
        if i <= done:
            continue
        tc = row_to_case(row)
        rec = eval_one(tc, judge, only_keys, args.threshold, max_retries=args.max_retries)
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        flag = "✗否决" if rec["vetoed"] else ("✓" if rec["pass"] else "✗")
        print(f"[{i}/{total}] {flag} 总分={rec['total_score']}  {tc.input[:40]}")

    # 汇总
    records = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    summary = {"cases": len(records), "pass": sum(r["pass"] for r in records),
               "vetoed": sum(bool(r["vetoed"]) for r in records), "dimensions": {}}
    for dim in DIMENSIONS:
        lv = [r["dimensions"][dim.key]["level"] for r in records
              if r["dimensions"].get(dim.key, {}).get("applicable")
              and r["dimensions"][dim.key].get("level") is not None]
        if lv:
            summary["dimensions"][dim.key] = {
                "name": dim.name, "n": len(lv),
                "avg_level": round(sum(lv) / len(lv), 2),
                "zero_rate": round(lv.count(0) / len(lv), 3),
            }
    print("\n── 维度汇总（档位均分 / 0分率）──")
    for k, v in summary["dimensions"].items():
        print(f"  {v['name']:<12} n={v['n']:<4} avg={v['avg_level']:<5} 0分率={v['zero_rate']}")
    print(f"\n合格 {summary['pass']}/{summary['cases']}，否决 {summary['vetoed']} 条")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
并发版评测运行器（复用 run_with_checkpoint 的裁判构建 + 16 维 eval_one）。

- 多 case 并发（ThreadPoolExecutor），每个 case 内部仍逐维度串行
  （保留原串行口径，避免单条样本 13 维同时打方舟触发限流）。
- 断点续跑：每条结果带 idx，重启时跳过已完成的 idx。
- 结果追加写入（带锁），中断/限流不丢已跑数据。

用法：
    python run_parallel.py <dataset.jsonl> <out.jsonl> [--workers N] [--max-cases N] [--dims ...]
"""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# 导入即应用方舟相关 monkeypatch（response_format=json_object、禁用 logprobs、
# 禁用 thinking、超时放宽等），并拿到 eval_one / build_judge / row_to_case。
from run_with_checkpoint import (  # noqa: E402
    load_env, build_judge, row_to_case, eval_one,
)
from criteria_16d import DIMENSIONS  # noqa: E402

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

_LOCK = threading.Lock()
_PRINT = threading.Lock()


def load_done(path: Path) -> set:
    """已完成的 case idx 集合（用于断点续跑）。"""
    done = set()
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            # 只把「至少有一个有效 level」的算作真正完成
            dims = rec.get("dimensions", {})
            if any(v.get("applicable") and v.get("level") is not None
                   for v in dims.values()):
                done.add(rec["idx"])
        except (json.JSONDecodeError, KeyError):
            continue
    return done


def run_case(idx, row, judge, only_keys, threshold, max_retries, out_path, total):
    tc = row_to_case(row)
    rec = eval_one(tc, judge, only_keys, threshold=threshold, max_retries=max_retries)
    rec["idx"] = idx
    line = json.dumps(rec, ensure_ascii=False) + "\n"
    with _LOCK:
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(line)
    flag = "✗否决" if rec["vetoed"] else ("✓" if rec["pass"] else "✗")
    with _PRINT:
        print(f"[{idx + 1}/{total}] {flag} 总分={rec['total_score']}  {tc.input[:40]}",
              flush=True)
    return rec


def summarize(records):
    summary = {"cases": len(records),
               "pass": sum(r["pass"] for r in records),
               "vetoed": sum(bool(r["vetoed"]) for r in records),
               "dimensions": {}}
    for dim in DIMENSIONS:
        lv = [r["dimensions"][dim.key]["level"] for r in records
              if r["dimensions"].get(dim.key, {}).get("applicable")
              and r["dimensions"][dim.key].get("level") is not None]
        if lv:
            summary["dimensions"][dim.key] = {
                "name": dim.name, "n": len(lv),
                "avg_level": round(sum(lv) / len(lv), 2),
                "zero_rate": round(lv.count(0) / len(lv), 3),
                "badcase_rate": round(sum(1 for x in lv if x <= 1) / len(lv), 3),
                "delight_rate": round(lv.count(4) / len(lv), 3),
            }
    return summary


def main():
    ap = argparse.ArgumentParser(description="机评16维度 - 并发断点续跑版")
    ap.add_argument("dataset", help="JSONL 数据集路径")
    ap.add_argument("output", help="输出 JSONL 路径（每行一条，追加写入）")
    ap.add_argument("--workers", type=int, default=5, help="并发 case 数")
    ap.add_argument("--dims", help="只评指定维度，逗号分隔 key")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--max-cases", type=int, default=None)
    ap.add_argument("--max-retries", type=int, default=3)
    args = ap.parse_args()

    load_env()
    judge = build_judge(None)
    only_keys = args.dims.split(",") if args.dims else None

    rows = [json.loads(l) for l in
            Path(args.dataset).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.max_cases:
        rows = rows[:args.max_cases]

    out_path = Path(args.output)
    done = load_done(out_path)
    if done:
        print(f"续跑：已完成 {len(done)} 条，跳过", flush=True)

    todo = [(i, r) for i, r in enumerate(rows) if i not in done]
    total = len(rows)
    print(f"待跑 {len(todo)} 条，并发 {args.workers}", flush=True)
    t0 = time.time()

    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_case, i, r, judge, only_keys, args.threshold,
                          args.max_retries, out_path, total): i
                for i, r in todo}
        for fut in as_completed(futs):
            try:
                records.append(fut.result())
            except Exception as e:
                i = futs[fut]
                with _PRINT:
                    print(f"[{i + 1}/{total}] ✗ case异常 {type(e).__name__}: {str(e)[:80]}",
                          flush=True)

    elapsed = time.time() - t0
    # 读取全部结果（含续跑的旧记录）做汇总
    all_records = [json.loads(l) for l in
                   out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    summary = summarize(all_records)

    print(f"\n── 完成 {len(records)} 条，耗时 {elapsed:.0f}s "
          f"({elapsed / max(len(records), 1):.1f}s/条) ──", flush=True)
    print("\n── 维度汇总（档位均分 / 0分率 / badcase率 / 惊喜率）──")
    for k, v in sorted(summary["dimensions"].items(),
                       key=lambda x: x[1]["avg_level"]):
        print(f"  {v['name']:<14} n={v['n']:<4} 均分={v['avg_level']:<5} "
              f"0分率={v['zero_rate']:<6} badcase={v['badcase_rate']:<6} "
              f"惊喜={v['delight_rate']}")
    print(f"\n合格 {summary['pass']}/{summary['cases']}，否决 {summary['vetoed']} 条")
    ts = [r["total_score"] for r in all_records if r.get("total_score") is not None]
    if ts:
        ts.sort()
        n = len(ts)
        print(f"总分：均值={sum(ts)/n:.1f}  中位={ts[n//2]}  "
              f"P25={ts[n//4]}  P75={ts[3*n//4]}  min={ts[0]} max={ts[-1]}")


if __name__ == "__main__":
    main()

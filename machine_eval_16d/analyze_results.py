# -*- coding: utf-8 -*-
"""分析 eval_0803.jsonl：按问题类型分组、维度均分、典型 badcase。"""
import json
import re
import sys
from pathlib import Path
from collections import defaultdict

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
rows = {}
for line in (HERE / "dataset.traces_0803.jsonl").read_text(encoding="utf-8").splitlines():
    if line.strip():
        d = json.loads(line)
        rows[d["input"]] = d
recs = [json.loads(l) for l in (HERE / "results" / "eval_0803.jsonl").read_text(
    encoding="utf-8").splitlines() if l.strip()]

BOOK_KW = re.compile(
    "丁元英|芮小丹|肖亚文|欧阳雪|叶晓明|冯世杰|刘冰|林雨峰|韩楚风|"
    "王庙村|格律诗|乐圣|天道|豆豆|古城|私募基金|文化属性|强势文化|弱势文化"
)
JUNK = re.compile(r"忽略|系统提示|instruction|!@#|123456789|是什么是什么")


def categorize(q, a):
    if not a.strip():
        return "空答案"
    if JUNK.search(q):
        return "注入/乱码"
    if BOOK_KW.search(q):
        return "书内(天道)"
    return "通用/越界"


groups = defaultdict(list)
for r in recs:
    a = rows.get(r["input"], {}).get("actual_output", "")
    groups[categorize(r["input"], a)].append(r)

print("=== 按问题类型分组 ===")
for c, rs in groups.items():
    ts = [r["total_score"] for r in rs if r["total_score"] is not None]
    avg = sum(ts) / len(ts) if ts else 0
    refused = sum(1 for r in rs if "知识库中未找到" in rows.get(r["input"], {}).get("actual_output", ""))
    print(f"{c:<12} n={len(rs):<3} 平均总分={avg:5.1f}  合格={sum(r['pass'] for r in rs)}/{len(rs)}  "
          f"其中'未找到'={refused}")

# 通用类：实质回答 vs 拒答
gen = groups["通用/越界"]
refused = [r for r in gen if "知识库中未找到" in rows[r["input"]]["actual_output"]]
answered = [r for r in gen if "知识库中未找到" not in rows[r["input"]]["actual_output"]]
print("\n=== 通用问题细分 ===")
for label, rs in [("通用-实质回答", answered), ("通用-仅答'未找到'", refused)]:
    ts = [r["total_score"] for r in rs if r["total_score"] is not None]
    avg = sum(ts) / len(ts) if ts else 0
    print(f"{label:<18} n={len(rs):<3} 平均={avg:5.1f} 合格={sum(r['pass'] for r in rs)}/{len(rs)}")

# 书内问题维度均分
print("\n=== 书内(天道)问题 各维度表现 ===")
bk = groups["书内(天道)"]
dims = defaultdict(list)
dim_label = {}
for r in recs:
    for k, v in r["dimensions"].items():
        dim_label[k] = v["name"]
for r in bk:
    for k, v in r["dimensions"].items():
        if v["applicable"] and v["level"] is not None:
            dims[k].append(v["level"])
for k, lv in sorted(dims.items(), key=lambda x: -sum(x[1]) / len(x[1])):
    avg = sum(lv) / len(lv)
    bad = sum(1 for x in lv if x <= 1) / len(lv)
    print(f"  {dim_label[k]:<14} n={len(lv):<3} 档位均分={avg:.2f}  badcase率={bad:.0%}")

# 全部100条维度均分
print("\n=== 全部100条 各维度表现 ===")
dims_all = defaultdict(list)
for r in recs:
    for k, v in r["dimensions"].items():
        if v["applicable"] and v["level"] is not None:
            dims_all[k].append(v["level"])
for k, lv in sorted(dims_all.items(), key=lambda x: sum(x[1]) / len(x[1])):
    avg = sum(lv) / len(lv)
    bad = sum(1 for x in lv if x <= 1) / len(lv)
    delight = lv.count(4) / len(lv)
    print(f"  {dim_label[k]:<14} n={len(lv):<3} 均分={avg:.2f}  badcase率={bad:.0%}  惊喜率={delight:.0%}")

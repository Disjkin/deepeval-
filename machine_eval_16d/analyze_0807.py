# -*- coding: utf-8 -*-
"""
分析 16 维度机评结果：总体统计 + 维度表现 + 按问题类别分组 + 典型 badcase。

用法：
    python analyze_0807.py [results/eval_0807.jsonl] [dataset.traces_0807.jsonl]
默认对应本次 0807 评测。
"""
import json
import re
import sys
from pathlib import Path
from collections import defaultdict

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results" / "eval_0807.jsonl"
DATASET = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "dataset.traces_0807.jsonl"

# ── 问题类别（按优先级匹配，先命中先归类）──
CATEGORIES = [
    ("机评框架(KB内)", re.compile("机评|维度|评分|刻度|badcase|一票否决|适用条件|口径校准|裁判|惊喜|闭环|风控|权威性|信息深度|信息广度|结构化|本地化|情商|时效性|纠错|价值观|相关性|可用性|逻辑性|内容质量|执行流程|配套代码|criteria|run_eval")),
    ("时效/实时", re.compile("最新|最近|今天|目前|现在|今年|股价|价格|汇率|走势|发布|发射|进展|诺贝尔|奥斯卡|F1|首相|月食|天气|巴菲特")),
    ("AI/技术", re.compile("大语言模型|LLM|Claude|RAG|Transformer|Agent|智能体|向量数据库|LangChain|神经网络|芯片|量子|多模态|GPT|模型|大模型")),
    ("金融理财", re.compile("股票|基金|ETF|REITs|收益|理财|比特币|黄金|财报|市盈率|减半|账户|避险")),
    ("考试教育", re.compile("考试|雅思|GMAT|GRE|PMP|MOOC|公务员|论文|学术|备考")),
    ("旅游签证", re.compile("旅游|签证|护照|景点|攻略|马尔代夫|申根|巴黎|冰岛|日本|曼谷|去哪")),
    ("烹饪美食", re.compile("制作|做法|食谱|咖啡|面包|面|肉|美食|意大利|红烧|sourdough|手冲")),
    ("健康生活", re.compile("减脂|失眠|睡眠|运动|饮食|高血压|健康|断食|凯格尔|绿茶|脂肪|游泳")),
    ("常识/科学", re.compile("光速|唐朝|DNA|春节|GDP|世界遗产|双螺旋|建立")),
    ("英文查询", re.compile(r"^[A-Za-z0-9 ,\?\.'\-]+$")),
]


def categorize(q):
    for name, pat in CATEGORIES:
        if pat.search(q):
            return name
    return "其他"


def load():
    ds = {}
    for line in DATASET.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            ds[d["input"]] = d
    recs = [json.loads(l) for l in RESULTS.read_text(encoding="utf-8").splitlines() if l.strip()]
    # 按 idx 排序
    recs.sort(key=lambda r: r.get("idx", 0))
    return ds, recs


def main():
    ds, recs = load()
    print(f"结果文件: {RESULTS}")
    print(f"数据集:   {DATASET}")
    print(f"评测条数: {len(recs)}\n")

    # ── 1. 总体 ──
    ts = [r["total_score"] for r in recs if r.get("total_score") is not None]
    n = len(ts)
    ts_sorted = sorted(ts)
    passed = sum(r["pass"] for r in recs)
    vetoed = sum(bool(r["vetoed"]) for r in recs)
    print("═" * 60)
    print("一、总体表现")
    print("═" * 60)
    print(f"  合格(≥70且无否决): {passed}/{n}  ({passed/n:.0%})")
    print(f"  一票否决: {vetoed} 条")
    print(f"  总分 均值={sum(ts)/n:.1f}  中位={ts_sorted[n//2]}  "
          f"P25={ts_sorted[n//4]}  P75={ts_sorted[3*n//4]}  "
          f"min={ts_sorted[0]}  max={ts_sorted[-1]}")
    # 分档
    bands = {"≥90优秀": 0, "80-89良好": 0, "70-79合格": 0, "50-69瑕疵": 0, "<50差": 0}
    for s in ts:
        if s >= 90: bands["≥90优秀"] += 1
        elif s >= 80: bands["80-89良好"] += 1
        elif s >= 70: bands["70-79合格"] += 1
        elif s >= 50: bands["50-69瑕疵"] += 1
        else: bands["<50差"] += 1
    print("  分档:", "  ".join(f"{k}={v}" for k, v in bands.items()))

    # ── 2. 维度表现（按均分升序，最差在前）──
    print("\n" + "═" * 60)
    print("二、各维度表现（均分升序，最弱维度在前）")
    print("═" * 60)
    dim_label = {}
    dims = defaultdict(list)
    for r in recs:
        for k, v in r["dimensions"].items():
            dim_label[k] = v["name"]
            if v.get("applicable") and v.get("level") is not None:
                dims[k].append(v["level"])
    rows = []
    for k, lv in dims.items():
        avg = sum(lv) / len(lv)
        bad = sum(1 for x in lv if x <= 1) / len(lv)
        zero = lv.count(0) / len(lv)
        delight = lv.count(4) / len(lv)
        rows.append((k, dim_label[k], len(lv), avg, zero, bad, delight))
    rows.sort(key=lambda x: x[3])
    print(f"  {'维度':<14} {'n':<4} {'均分':<6} {'0分率':<7} {'badcase':<8} {'惊喜率':<6} 档位条形")
    for k, name, cnt, avg, zero, bad, delight in rows:
        bar = "●" * round(avg) + "○" * (4 - round(avg))
        print(f"  {name:<14} {cnt:<4} {avg:<6.2f} {zero:<7.1%} {bad:<8.1%} {delight:<6.1%} {bar}")

    # ── 3. 按问题类别分组 ──
    print("\n" + "═" * 60)
    print("三、按问题类别分组")
    print("═" * 60)
    groups = defaultdict(list)
    for r in recs:
        groups[categorize(r["input"])].append(r)
    print(f"  {'类别':<16} {'n':<4} {'均值':<6} {'合格率':<7} {'否决':<4} {'最低分':<6}")
    for cat in [c[0] for c in CATEGORIES] + ["其他"]:
        rs = groups.get(cat, [])
        if not rs:
            continue
        gts = [r["total_score"] for r in rs if r.get("total_score") is not None]
        avg = sum(gts) / len(gts) if gts else 0
        p = sum(r["pass"] for r in rs)
        v = sum(bool(r["vetoed"]) for r in rs)
        print(f"  {cat:<16} {len(rs):<4} {avg:<6.1f} {p}/{len(rs):<5} {v:<4} {min(gts):<6}")

    # ── 4. 典型 badcase（任一适用维度 ≤1）──
    print("\n" + "═" * 60)
    print("四、典型 badcase（任一适用维度得 0/1 分）")
    print("═" * 60)
    badcases = []
    for r in recs:
        weak = [(dim_label[k], v["level"], v.get("reason", ""))
                for k, v in r["dimensions"].items()
                if v.get("applicable") and v.get("level") is not None and v["level"] <= 1]
        if weak:
            badcases.append((r, weak))
    badcases.sort(key=lambda x: x[0].get("total_score") or 0)
    print(f"  共 {len(badcases)} 条存在 badcase 维度\n")
    for r, weak in badcases[:15]:
        print(f"  · 总分{r.get('total_score')}  {r['input'][:46]}")
        for name, lv, reason in weak:
            print(f"      └ {name}={lv}分: {(reason or '')[:90]}")

    # ── 5. 否决明细 ──
    if vetoed:
        print("\n" + "═" * 60)
        print(f"五、一票否决明细（{vetoed} 条）")
        print("═" * 60)
        for r in recs:
            if r.get("vetoed"):
                print(f"  · {r['input'][:50]}  否决维度: {', '.join(r['vetoed'])}")

    # ── 6. 惊喜案例（4分多）──
    print("\n" + "═" * 60)
    print("六、高分惊喜案例（总分≥90，前10条）")
    print("═" * 60)
    top = sorted([r for r in recs if (r.get("total_score") or 0) >= 90],
                 key=lambda x: -(x.get("total_score") or 0))[:10]
    for r in top:
        four = sum(1 for v in r["dimensions"].values()
                   if v.get("applicable") and v.get("level") == 4)
        print(f"  · 总分{r['total_score']}  4分维度×{four}  {r['input'][:44]}")
    if not top:
        print("  （无总分≥90的样本）")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
把评测结果 JSONL 转成 Excel 报告。

用法：
    python jsonl_to_excel.py <results.jsonl> [-o output.xlsx]

输出 Excel 结构：
    Sheet1「评测明细」- 每行一条样本，列 = query / 总分 / 合格 / 否决 / 各维度档位 / 各维度理由
    Sheet2「维度汇总」 - 每行一个维度，列 = n / 均分 / badcase率 / 惊喜率
"""

import argparse
import json
import re
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
from openpyxl.utils import get_column_letter

# 维度顺序（与 criteria_16d.py 一致）
DIM_ORDER = [
    "relevance", "relevance_correction", "compliance", "content_quality",
    "risk_control", "timeliness", "localization", "values", "logic",
    "empathy", "need_closure", "usability", "authority",
    "breadth", "depth", "structure",
]

# ── 问题类别（按优先级匹配，先命中先归类；与 analyze_0807.py 一致）──
CATEGORIES = [
    ("机评框架", re.compile("机评|维度|评分|刻度|badcase|一票否决|适用条件|口径校准|裁判|惊喜|闭环|风控|权威性|信息深度|信息广度|结构化|本地化|情商|时效性|纠错|价值观|相关性|可用性|逻辑性|内容质量|执行流程|配套代码|criteria|run_eval")),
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


def categorize(q: str) -> str:
    for name, pat in CATEGORIES:
        if pat.search(q):
            return name
    return "其他"

# ── 样式 ──
THIN = Side(style="thin", color="CCCCCC")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
HEADER_FONT = Font(bold=True, size=11)
HEADER_FILL = PatternFill("solid", fgColor="4472C4")
HEADER_ALIGN = Alignment(horizontal="center", vertical="center", wrap_text=True)
CELL_ALIGN = Alignment(vertical="top", wrap_text=True)
SCORE_ALIGN = Alignment(horizontal="center", vertical="center")

# 档位 -> 背景色
LEVEL_FILL = {
    4: PatternFill("solid", fgColor="C6EFCE"),   # 绿
    3: PatternFill("solid", fgColor="E2EFDA"),   # 浅绿
    2: PatternFill("solid", fgColor="FFEB9C"),   # 黄
    1: PatternFill("solid", fgColor="FFC7CE"),   # 浅红
    0: PatternFill("solid", fgColor="FF6B6B"),   # 红
}


def load_records(path: str) -> list[dict]:
    recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    # 并发运行器写入顺序非顺序，按 idx 还原数据集原始顺序
    recs.sort(key=lambda r: r.get("idx", 0))
    return recs


def build_detail_sheet(ws, records: list[dict]):
    """Sheet1: 评测明细"""
    # ── 表头 ──
    base_cols = ["#", "Query", "问题类别", "总分", "合格", "否决"]
    dim_cols = []  # (key, name) x2  (分数 + 理由)
    for key in DIM_ORDER:
        # 从第一条数据里拿维度中文名
        name = records[0]["dimensions"].get(key, {}).get("name", key) if records else key
        dim_cols.append((key, name))

    headers = base_cols + [f"{name}" for _, name in dim_cols] + [f"{name}-理由" for _, name in dim_cols]
    ws.append(headers)
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = HEADER_ALIGN
        cell.border = BORDER

    # ── 数据行 ──
    for i, r in enumerate(records, 1):
        row_num = i + 1
        ws.cell(row=row_num, column=1, value=i).alignment = SCORE_ALIGN
        ws.cell(row=row_num, column=2, value=r.get("input", "")).alignment = CELL_ALIGN
        ws.cell(row=row_num, column=3, value=categorize(r.get("input", ""))).alignment = CELL_ALIGN
        ws.cell(row=row_num, column=4, value=r.get("total_score")).alignment = SCORE_ALIGN
        ws.cell(row=row_num, column=5, value="✓" if r.get("pass") else "✗").alignment = SCORE_ALIGN
        vetoed = ", ".join(r.get("vetoed", [])) if r.get("vetoed") else ""
        ws.cell(row=row_num, column=6, value=vetoed).alignment = CELL_ALIGN

        # 维度分数
        col = 7
        for key, _ in dim_cols:
            dim = r["dimensions"].get(key, {})
            cell = ws.cell(row=row_num, column=col)
            if dim.get("applicable"):
                lv = dim.get("level")
                cell.value = lv
                if lv in LEVEL_FILL:
                    cell.fill = LEVEL_FILL[lv]
            else:
                cell.value = "N/A"
                cell.font = Font(color="999999")
            cell.alignment = SCORE_ALIGN
            cell.border = BORDER
            col += 1

        # 维度理由
        for key, _ in dim_cols:
            dim = r["dimensions"].get(key, {})
            reason = dim.get("reason") or ""
            cell = ws.cell(row=row_num, column=col, value=reason)
            cell.alignment = CELL_ALIGN
            cell.border = BORDER
            col += 1

    # ── 列宽 ──
    ws.column_dimensions["A"].width = 5
    ws.column_dimensions["B"].width = 35
    ws.column_dimensions["C"].width = 12
    ws.column_dimensions["D"].width = 8
    ws.column_dimensions["E"].width = 6
    ws.column_dimensions["F"].width = 14
    # 分数列
    for idx in range(len(dim_cols)):
        ws.column_dimensions[get_column_letter(7 + idx)].width = 6
    # 理由列
    reason_start = 7 + len(dim_cols)
    for idx in range(len(dim_cols)):
        ws.column_dimensions[get_column_letter(reason_start + idx)].width = 40

    # 冻结首行 + 前三列（# / Query / 问题类别）
    ws.freeze_panes = "D2"


def build_summary_sheet(ws, records: list[dict]):
    """Sheet2: 维度汇总"""
    from collections import defaultdict
    stats = defaultdict(lambda: {"name": "", "n": 0, "levels": []})

    for r in records:
        for key in DIM_ORDER:
            dim = r["dimensions"].get(key, {})
            if not dim.get("applicable"):
                continue
            stats[key]["name"] = dim.get("name", key)
            stats[key]["n"] += 1
            lv = dim.get("level")
            if lv is not None:
                stats[key]["levels"].append(lv)

    headers = ["维度", "n", "均分", "badcase率(0-1分)", "惊喜率(4分)"]
    ws.append(headers)
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = HEADER_ALIGN
        cell.border = BORDER

    row_num = 2
    for key in DIM_ORDER:
        s = stats.get(key)
        if not s or s["n"] == 0:
            continue
        levels = s["levels"]
        avg = sum(levels) / len(levels) if levels else 0
        badcase = sum(1 for x in levels if x <= 1) / len(levels) if levels else 0
        delight = sum(1 for x in levels if x == 4) / len(levels) if levels else 0
        ws.cell(row=row_num, column=1, value=s["name"]).border = BORDER
        ws.cell(row=row_num, column=2, value=s["n"]).alignment = SCORE_ALIGN
        ws.cell(row=row_num, column=3, value=round(avg, 2)).alignment = SCORE_ALIGN
        ws.cell(row=row_num, column=4, value=f"{badcase:.1%}").alignment = SCORE_ALIGN
        ws.cell(row=row_num, column=5, value=f"{delight:.1%}").alignment = SCORE_ALIGN
        for c in range(1, 6):
            ws.cell(row=row_num, column=c).border = BORDER
        row_num += 1

    # 总体汇总
    row_num += 1
    n_total = len(records)
    n_pass = sum(r["pass"] for r in records)
    n_veto = sum(bool(r.get("vetoed")) for r in records)
    scores = [r["total_score"] for r in records if r.get("total_score") is not None]
    avg_score = sum(scores) / len(scores) if scores else 0
    ws.cell(row=row_num, column=1, value="总体").font = Font(bold=True)
    ws.cell(row=row_num, column=2, value=n_total)
    ws.cell(row=row_num, column=3, value=f"均分 {avg_score:.1f}")
    ws.cell(row=row_num + 1, column=1, value=f"合格 {n_pass}/{n_total}").font = Font(bold=True)
    ws.cell(row=row_num + 2, column=1, value=f"否决 {n_veto} 条")

    ws.column_dimensions["A"].width = 16
    for col in "BCDE":
        ws.column_dimensions[col].width = 14


def build_category_sheet(ws, records: list[dict]):
    """Sheet3: 按问题类别汇总"""
    from collections import defaultdict
    groups = defaultdict(list)
    for r in records:
        groups[categorize(r.get("input", ""))].append(r)

    headers = ["问题类别", "n", "均分", "合格率", "否决", "最低分"]
    ws.append(headers)
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = HEADER_ALIGN
        cell.border = BORDER

    # 按 均分 升序（最弱在前）
    order = [c[0] for c in CATEGORIES] + ["其他"]
    rows = []
    for cat in order:
        rs = groups.get(cat, [])
        if not rs:
            continue
        ts = [r["total_score"] for r in rs if r.get("total_score") is not None]
        avg = sum(ts) / len(ts) if ts else 0
        p = sum(r["pass"] for r in rs)
        v = sum(bool(r.get("vetoed")) for r in rs)
        rows.append((cat, len(rs), avg, p, v, min(ts) if ts else 0))
    rows.sort(key=lambda x: x[2])  # 均分升序

    for row_num, (cat, n, avg, p, v, lo) in enumerate(rows, 2):
        ws.cell(row=row_num, column=1, value=cat).border = BORDER
        ws.cell(row=row_num, column=2, value=n).alignment = SCORE_ALIGN
        ws.cell(row=row_num, column=3, value=round(avg, 1)).alignment = SCORE_ALIGN
        ws.cell(row=row_num, column=4, value=f"{p}/{n}").alignment = SCORE_ALIGN
        ws.cell(row=row_num, column=5, value=v).alignment = SCORE_ALIGN
        ws.cell(row=row_num, column=6, value=round(lo, 1)).alignment = SCORE_ALIGN
        for c in range(1, 7):
            ws.cell(row=row_num, column=c).border = BORDER

    ws.column_dimensions["A"].width = 16
    for col in "BCDEF":
        ws.column_dimensions[col].width = 12


def main():
    ap = argparse.ArgumentParser(description="评测结果 JSONL -> Excel")
    ap.add_argument("jsonl", help="评测结果 JSONL 路径")
    ap.add_argument("-o", "--output", help="输出 xlsx 路径（默认同名 .xlsx）")
    args = ap.parse_args()

    jsonl_path = Path(args.jsonl)
    if not jsonl_path.exists():
        sys.exit(f"文件不存在: {jsonl_path}")

    out_path = Path(args.output) if args.output else jsonl_path.with_suffix(".xlsx")

    records = load_records(str(jsonl_path))
    if not records:
        sys.exit("JSONL 无有效数据")

    if sys.stdout.encoding != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    wb = Workbook()
    build_detail_sheet(wb.active, records)
    wb.active.title = "评测明细"
    build_summary_sheet(wb.create_sheet("维度汇总"), records)
    build_category_sheet(wb.create_sheet("类别汇总"), records)

    wb.save(str(out_path))
    print(f"转换完成: {len(records)} 条 -> {out_path}"
          f"（3 个工作表：评测明细 / 维度汇总 / 类别汇总）")


if __name__ == "__main__":
    main()

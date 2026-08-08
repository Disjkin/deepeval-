# -*- coding: utf-8 -*-
"""
把「个人知识库助手」的 traces JSONL 转成 run_eval.py 要求的评测 JSONL 格式。

字段映射（对齐 2026-08 实际 trace 结构）：
    traces                                -> 评测框架
    query                                 -> input
    answer                                -> actual_output
    steps[rerank].outputs.chunks[*]       -> retrieval_context（知识库片段）
    steps[web_search].outputs.results[*]  -> retrieval_context（联网结果，若有）
    (无)                                  -> expected_output（留空，框架用自身知识核对）
    query / used_web_search 自动推断       -> tags

retrieval_context 同时纳入知识库与联网结果，每条前缀标明来源：
    [知识库] 来源.pdf#chunk_id: 片段正文
    [联网] 标题 (URL): 摘要
这样权威/忠实类维度能正确判断答案的来源依据。

用法：
    python convert_traces.py <traces.jsonl> <out.jsonl>
"""

import json
import re
import sys
from pathlib import Path

# 与 criteria_16d.py 保持一致的词表
TIMELY_WORDS = re.compile(
    "最新|最近|目前|现在|今天|昨天|明天|今年|明年|上周|本周|新闻|热点|"
    "股价|价格|汇率|油价|天气|赛程|比分|政策|新规|税率|现状|实时|deadline|版本"
)
EMOTION_WORDS = re.compile(
    "难过|伤心|焦虑|抑郁|失恋|分手|压力大|崩溃|委屈|生气|愤怒|失眠|吵架|"
    "孤独|寂寞|被裁|失业|迷茫|想不开|痛苦|害怕|恐惧|emo"
)
# 开放探讨词：含这些的 query 不算 simple_fact
OPEN_WORDS = re.compile("怎么|如何|为什么|评价|对比|看法|意思|哪些|详细|介绍|分析|怎样")
# 常见错别字/错误实体（保守匹配）
ERROR_PATTERNS = [
    re.compile(r"菲尔兹将"),
    re.compile(r"将获"),
    re.compile(r"因该"),
    re.compile(r"以经"),
]


def infer_tags(query: str, used_web_search: bool) -> list:
    tags = []
    # 时效性：只用词表判定，不用 used_web_search（该 flag 对非时效 query 也常开）
    if TIMELY_WORDS.search(query):
        tags.append("time_sensitive")
    if EMOTION_WORDS.search(query):
        tags.append("emotional")
    # 简单事实型：query ≤ 12 字、以？结尾、不含开放探讨词
    if len(query) <= 12 and query.rstrip().endswith(("？", "?")) and not OPEN_WORDS.search(query):
        tags.append("simple_fact")
    for pat in ERROR_PATTERNS:
        if pat.search(query):
            tags.append("error_query")
            break
    return tags


def _find_step(steps, name):
    for s in steps:
        if s.get("name") == name:
            return s
    return None


def convert_row(row: dict) -> dict:
    steps = row.get("steps", [])
    retrieval_context = []

    # 1) 知识库：rerank 后的 chunks（没有则退回 hybrid_retrieve 的候选）
    rk = _find_step(steps, "rerank") or _find_step(steps, "hybrid_retrieve")
    if rk:
        for c in (rk.get("outputs") or {}).get("chunks", []):
            snippet = (c.get("snippet") or "").strip()
            if not snippet:
                continue
            source = c.get("source", "未知来源")
            cid = c.get("chunk_id")
            tag = f"[知识库] {source}" + (f"#{cid}" if cid is not None else "")
            retrieval_context.append(f"{tag}: {snippet}")

    # 2) 联网搜索结果（若有）
    ws = _find_step(steps, "web_search")
    if ws:
        for r in (ws.get("outputs") or {}).get("results", []):
            snippet = (r.get("snippet") or "").strip()
            title = (r.get("title") or "").strip()
            url = (r.get("url") or "").strip()
            if not snippet:
                continue
            retrieval_context.append(f"[联网] {title} ({url}): {snippet}")

    tags = infer_tags(row.get("query", ""), row.get("used_web_search", False))

    return {
        "input": row.get("query", ""),
        "actual_output": row.get("answer", "") or "",
        "retrieval_context": retrieval_context,
        "tags": tags,
    }


def main():
    if len(sys.argv) != 3:
        sys.exit(f"用法: python {Path(__file__).name} <traces.jsonl> <out.jsonl>")
    src, dst = sys.argv[1], sys.argv[2]
    n, skipped, empty_ans, ctx_counts = 0, 0, 0, []
    with open(src, encoding="utf-8") as fin, open(dst, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("status") != "ok":
                skipped += 1
                continue
            out = convert_row(row)
            if not out["actual_output"]:
                empty_ans += 1
            ctx_counts.append(len(out["retrieval_context"]))
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
            n += 1
    avg_ctx = sum(ctx_counts) / len(ctx_counts) if ctx_counts else 0
    print(f"转换完成：{n} 条 -> {dst}（跳过 status≠ok {skipped} 条，空答案 {empty_ans} 条）")
    print(f"  平均 retrieval_context 条数：{avg_ctx:.1f}")


if __name__ == "__main__":
    main()

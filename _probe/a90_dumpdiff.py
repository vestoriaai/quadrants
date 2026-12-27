#!/usr/bin/env python
"""A90 归因窗: QD_GRAPH_DUMP 文本 diff — base vs 变体的整步图拓扑对照.

输入: 两个 dump 文件(各含 '=== step-capture #N ===' + [qd-graph-dump] 段)。
输出: 节点清单 diff(按 type+name 序列) + 边 diff + 计数汇总。
"""
from __future__ import annotations

import re
import sys


def parse_dump(path):
    graphs = []  # list of dict: {label, depth, nodes: [(idx, type, name)], edges: [(from,to)]}
    cur = None
    for line in open(path):
        line = line.rstrip("\n")
        if line.startswith("[qd-graph-dump] graph="):
            m = re.match(r"\[qd-graph-dump\] graph=(\S+) label=(\S+) depth=(\d+) nodes=(\d+) edges=(\d+)", line)
            cur = {"ptr": m.group(1), "label": m.group(2), "depth": int(m.group(3)),
                   "nodes": [], "edges": [], "n_nodes": int(m.group(4)), "n_edges": int(m.group(5))}
            graphs.append(cur)
        elif line.startswith("  n[") and cur is not None:
            m = re.match(r"  n\[(\d+)\] (\S+)\s+(.*)", line)
            cur["nodes"].append((int(m.group(1)), m.group(2), m.group(3)))
        elif line.startswith("  e[") and cur is not None:
            m = re.match(r"  e\[(\d+)\] n\[(\d+)\] -> n\[(\d+)\]", line)
            cur["edges"].append((int(m.group(2)), int(m.group(3))))
    return graphs


def seg_summary(graphs):
    """Return whole-graph node signature sequence: list of (type, name)."""
    whole = next((g for g in graphs if g["label"] == "whole"), None)
    body = next((g for g in graphs if g["label"] == "while-body"), None)
    out = {}
    if whole:
        out["whole_nodes"] = [(t, n) for _, t, n in whole["nodes"]]
        out["whole_edges"] = whole["edges"]
        out["n_nodes"] = len(whole["nodes"])
        out["n_edges"] = len(whole["edges"])
    if body:
        out["body_nodes"] = [(t, n) for _, t, n in body["nodes"]]
        out["body_edges"] = body["edges"]
        out["body_n_nodes"] = len(body["nodes"])
    return out


def type_count(nodes):
    from collections import Counter
    return Counter(t for _, t in nodes)


def main(a_path, b_path):
    A = seg_summary(parse_dump(a_path))
    B = seg_summary(parse_dump(b_path))
    print(f"A ({a_path}): whole nodes={A.get('n_nodes')} edges={A.get('n_edges')} body nodes={A.get('body_n_nodes')}")
    print(f"   type counts whole: {dict(type_count(A['whole_nodes']))}")
    print(f"   type counts body:  {dict(type_count(A['body_nodes']))}")
    print(f"B ({b_path}): whole nodes={B.get('n_nodes')} edges={B.get('n_edges')} body nodes={B.get('body_n_nodes')}")
    print(f"   type counts whole: {dict(type_count(B['whole_nodes']))}")
    print(f"   type counts body:  {dict(type_count(B['body_nodes']))}")
    an = A["whole_nodes"]
    bn = B["whole_nodes"]
    import difflib
    same_body = A.get("body_nodes") == B.get("body_nodes")
    print(f"body node sequence identical: {same_body}")
    if an != bn:
        print("=== whole-graph node sequence diff ===")
        for line in difflib.unified_diff([f"{t} {n}" for t, n in an], [f"{t} {n}" for t, n in bn],
                                         lineterm="", n=2, fromfile="A", tofile="B"):
            print(line)
    else:
        print("whole-graph node sequence identical")
    if A["whole_edges"] != B["whole_edges"]:
        print("=== edge list diff ===")
        print("A edges:", A["whole_edges"])
        print("B edges:", B["whole_edges"])
    else:
        print("edge list identical")
    # 边拓扑结构分析: 入度/出度分布 + 条件节点前驱数
    for tag, S in (("A", A), ("B", B)):
        nodes = S["whole_nodes"]
        edges = S["whole_edges"]
        indeg = [0] * len(nodes)
        outdeg = [0] * len(nodes)
        for f, t in edges:
            outdeg[f] += 1
            indeg[t] += 1
        cond = [i for i, (t, n) in enumerate(nodes) if t == "CONDITIONAL"]
        print(f"{tag}: indeg histogram={sorted(set(indeg))} max_out={max(outdeg)} "
              f"roots={[i for i, d in enumerate(indeg) if d == 0]} "
              f"cond_node={[(i, nodes[i][1]) for i in cond]} "
              f"cond_indeg={[indeg[i] for i in cond]} post_after_cond={len(nodes) - (cond[0] + 1) if cond else '?'}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

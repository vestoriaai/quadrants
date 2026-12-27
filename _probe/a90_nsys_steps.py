#!/usr/bin/env python
"""A90 nsys 精化: 稳态步 (末 5 步) op 级时间线对比 — base vs gatepre.

步切分 = 间隙 >250us (整步图 replay 步间 host 空隙)。
每步输出: op 数, span, kernel 时间和, memcpy 时间和, 最大 10 个 op 间隙
(间隙 ns, 后继 op 类型+大小/名)。
用法: a90_nsys_steps.py <base.sqlite> <gatepre.sqlite>
"""
from __future__ import annotations

import collections
import sqlite3
import statistics
import sys


def load_ops(path):
    con = sqlite3.connect(path)
    cur = con.cursor()
    tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    kt = "CUPTI_ACTIVITY_KIND_KERNEL"
    mt = "CUPTI_ACTIVITY_KIND_MEMCPY"
    ops = []
    for st, en in cur.execute(f"SELECT start, end FROM {kt}"):
        ops.append((st, en, "K", "k"))
    for st, en, b, ck in cur.execute(f"SELECT start, end, bytes, copyKind FROM {mt}"):
        ops.append((st, en, f"M{ck}", f"m{b}B"))
    ops.sort(key=lambda r: r[0])
    return ops


def split_steps(ops, gap_ns=250_000):
    steps = []
    cur = [ops[0]]
    for i in range(1, len(ops)):
        if ops[i][0] - cur[-1][1] > gap_ns:
            steps.append(cur)
            cur = [ops[i]]
        else:
            cur.append(ops[i])
    steps.append(cur)
    return [s for s in steps if len(s) >= 100]


def step_report(ops):
    span = ops[-1][1] - ops[0][0]
    ksum = sum(e - s for s, e, t, n in ops if t == "K")
    msum = sum(e - s for s, e, t, n in ops if t.startswith("M"))
    gaps = []
    for i in range(1, len(ops)):
        gaps.append((ops[i][0] - ops[i - 1][1], ops[i]))
    gaps.sort(reverse=True)
    return {"n": len(ops), "span": span, "ksum": ksum, "msum": msum,
            "n_memcpy": sum(1 for o in ops if o[2].startswith("M")),
            "gaps": gaps}


for path in sys.argv[1:3]:
    ops = load_ops(path)
    steps = split_steps(ops)
    print(f"== {path}: ops={len(ops)} steps(>=100 ops)={len(steps)}")
    tail = steps[-5:] if len(steps) >= 5 else steps
    for i, s in enumerate(tail):
        r = step_report(s)
        print(f"  step[-{len(tail)-i}]: n={r['n']} span={r['span']/1e3:.1f}us ksum={r['ksum']/1e3:.1f}us "
              f"msum={r['msum']/1e3:.1f}us memcpy_n={r['n_memcpy']} gap_total={(r['span']-r['ksum']-r['msum'])/1e3:.1f}us")
    agg_n = statistics.median([r["n"] for r in (step_report(s) for s in tail)])
    agg_span = statistics.median([step_report(s)["span"] for s in tail])
    agg_gap = statistics.median([step_report(s)["span"] - step_report(s)["ksum"] - step_report(s)["msum"] for s in tail])
    print(f"  MEDIAN tail5: span={agg_span/1e3:.1f}us gap_total={agg_gap/1e3:.1f}us")
    # 间隙落点桶: 最大 12 个间隙的后继 op
    r = step_report(tail[-1])
    print("  top gaps (last step):")
    for g, op in r["gaps"][:12]:
        print(f"    {g/1e3:8.1f}us → next={op[2]}/{op[3]}")

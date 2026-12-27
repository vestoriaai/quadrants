#!/usr/bin/env python
"""A90 归因窗: nsys sqlite 时间线分析 — whole-graph 回放步内间隙定位.

输入: nsys profile --trace=cuda 输出的 .sqlite (nsys export sqlite)。
输出:
  - 每步 (cuGraphLaunch 周期) 的 kernel/memcpy 区间总数与总耗时
  - 相邻 GPU op 间隙 (gap) 直方图: gap 按落点分桶 (pre / while / post 按 kernel 名启发)
  - 步墙时间 vs kernel 执行时间和 → gap 总额
用法: python a90_nsys_analyze.py <rep.sqlite> [--step-window-ms 2]
"""
from __future__ import annotations

import argparse
import collections
import sqlite3
import sys

AP = argparse.ArgumentParser()
AP.add_argument("sqlite")
AP.add_argument("--top", type=int, default=25)
args = AP.parse_args()

con = sqlite3.connect(args.sqlite)
cur = con.cursor()

# 表名探测 (nsys 版本差异)
tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}
ktable = "CUPTI_ACTIVITY_KIND_KERNEL" if "CUPTI_ACTIVITY_KIND_KERNEL" in tables else "KERNEL"
mtable = "CUPTI_ACTIVITY_KIND_MEMCPY" if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables else "MEMCPY"
print(f"tables: kernel={ktable} memcpy={mtable}")

# kernel 区间: start,end,name (nsys: StringIds)
names = {}
for sid, val in cur.execute("SELECT id, value FROM StringIds"):
    names[sid] = val

rows = []
for st, en, sid in cur.execute(f"SELECT start, end, demangledName FROM {ktable}"):
    rows.append((st, en, "K", names.get(sid) or f"sid{sid}"))
try:
    for st, en, bytes_, copy_type in cur.execute(f"SELECT start, end, bytes, copyKind FROM {mtable}"):
        rows.append((st, en, "M", f"memcpy[{bytes_}B kind{copy_type}]"))
except sqlite3.Error:
    pass
rows.sort(key=lambda r: r[0])
print(f"total GPU ops: {len(rows)}")

if not rows:
    raise SystemExit("no gpu ops")

# 步切分: 以 graph launch 后第一个 op 为界不可靠 — 改用大间隙 (>2ms 空闲) 分段
gaps = []
big_breaks = [0]
for i in range(1, len(rows)):
    g = rows[i][0] - rows[i - 1][1]
    gaps.append((g, i))
    if g > 2_000_000:  # 2ms in ns
        big_breaks.append(i)
big_breaks.append(len(rows))
print(f"segments (idle >2ms): {len(big_breaks) - 1}")

# 每段 = 一次 graph launch (whole step) 的执行区间
seg_stats = []
for s in range(len(big_breaks) - 1):
    lo, hi = big_breaks[s], big_breaks[s + 1]
    if hi - lo < 50:
        continue  # 忽略碎段 (启动杂音)
    span = rows[hi - 1][1] - rows[lo][0]
    ksum = sum(r[1] - r[0] for r in rows[lo:hi] if r[2] == "K")
    msum = sum(r[1] - r[0] for r in rows[lo:hi] if r[2] == "M")
    seg_stats.append((lo, hi, len(rows[lo:hi]), span, ksum, msum))
print(f"step-like segments (>=50 ops): {len(seg_stats)}")
if seg_stats:
    import statistics
    for label, idx in ((0, 2), (1, 3), (2, 4)):
        pass
    n_ops = [s[2] for s in seg_stats]
    spans = [s[3] for s in seg_stats]
    ksums = [s[4] for s in seg_stats]
    msums = [s[5] for s in seg_stats]
    print(f"ops/seg: med={statistics.median(n_ops):.0f} [{min(n_ops)}-{max(n_ops)}]")
    print(f"span/seg: med={statistics.median(spans)/1e3:.1f}us [{min(spans)/1e3:.1f}-{max(spans)/1e3:.1f}]")
    print(f"kexec/seg: med={statistics.median(ksums)/1e3:.1f}us")
    print(f"memcpy/seg: med={statistics.median(msums)/1e3:.2f}us")
    gap_total = statistics.median(spans) - statistics.median(ksums) - statistics.median(msums)
    print(f"gap-total/seg (span - kexec - memcpy): {gap_total/1e3:.1f}us")

# 间隙直方图: 落点按其后的 kernel 名粗分桶
print("== top gaps (>=10us) by following-op name ==")
big = [g for g in gaps if g[0] >= 10_000]
bucket = collections.Counter()
bucket_us = collections.defaultdict(float)
for g, i in big:
    nm = rows[i][3][:48] if i < len(rows) else "?"
    bucket[nm] += 1
    bucket_us[nm] += g
for nm, c in bucket.most_common(args.top):
    print(f"  {c:5d}x total={bucket_us[nm]/1e3:9.1f}us  after-gap→ {nm}")

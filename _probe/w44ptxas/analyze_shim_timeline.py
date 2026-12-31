#!/usr/bin/env python3
"""W44 R5: shim 时间线分析 — Σptxas / 在飞峰值 / 池利用率证据。
usage: analyze_shim_timeline.py <shim_log> <run_start_ns> <run_end_ns>
行格式 (ptxas_shim.sh): END_NS START_NS RC <argv...>
"""
import re
import sys


def main():
    log, r0, r1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    comp = []
    for ln in open(log):
        p = ln.split()
        if len(p) < 4:
            continue
        end, start, rc = int(p[0]), int(p[1]), int(p[2])
        if "--version" in ln:
            continue
        comp.append((start, end, rc))
    comp.sort()
    durs = [(e - s) / 1e6 for s, e, _ in comp]
    # sweep for max in-flight
    events = []
    for s, e, _ in comp:
        events.append((s, 1))
        events.append((e, -1))
    events.sort()
    cur = peak = 0
    for _, d in events:
        cur += d
        peak = max(peak, cur)
    span_wall = (r1 - r0) / 1e9
    overlap_sum = sum(durs) / 1000.0
    rc_bad = [c for c in comp if c[2] != 0]
    print(f"n={len(comp)} sum_ptxas_s={overlap_sum:.2f} peak_inflight={peak} "
          f"wall_s={span_wall:.2f} ptxas_share={100*overlap_sum/span_wall:.1f}% rc_nonzero={len(rc_bad)}")
    ds = sorted(durs)
    if ds:
        print(f"p50={ds[len(ds)//2]:.1f}ms p90={ds[int(len(ds)*0.9)]:.1f}ms max={ds[-1]:.0f}ms")


if __name__ == "__main__":
    main()

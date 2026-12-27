#!/usr/bin/env python
"""A90 perf contention check: did foreign processes share the GPU during a run?

argv[1] = file with comma/space-separated pid snapshots taken during the run.
argv[2] = this harness's shell pid (its bench children are ours).
Output: CLEAN | <foreign pids csv> | UNKNOWN (empty sample file).
"""
import os
import sys

try:
    raw = open(sys.argv[1]).read().strip()
except OSError:
    print("UNKNOWN")
    raise SystemExit
pids = set()
for chunk in raw.replace(",", " ").split():
    if chunk.isdigit():
        pids.add(int(chunk))
if not pids:
    print("UNKNOWN")
    raise SystemExit
# 我们的进程树: harness shell pid (argv[2]) 的全部后代
ours = set()
try:
    harness = int(sys.argv[2])
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/status") as f:
                txt = f.read()
            for line in txt.splitlines():
                if line.startswith("PPid:"):
                    pp = int(line.split()[1])
                    break
            else:
                continue
        except OSError:
            continue
        # 收集祖先链上含 harness 的进程
        cur = pp
        seen = 0
        while cur > 1 and seen < 16:
            if cur == harness:
                ours.add(int(pid))
                break
            try:
                with open(f"/proc/{cur}/status") as f:
                    for line in f:
                        if line.startswith("PPid:"):
                            cur = int(line.split()[1])
                            break
            except OSError:
                break
            seen += 1
except ValueError:
    pass
foreign = sorted(p - ours for p in pids)
if not foreign:
    print("CLEAN")
else:
    print(",".join(str(p) for p in foreign))

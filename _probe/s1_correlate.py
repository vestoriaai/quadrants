#!/usr/bin/env python3
"""S1 对账: 从轮日志提取旗值(gpu VA 形态)并在 QD_ALLOC_LOG 事件流中反查归属.

新格式(插装构建): <seq> <t_us> <kind> <addr> <size> <slot_id>
  kind: A=alloc, D=dealloc 入队, S=提交携带 frees, F=objc release, R=flush 丢弃
旧格式(b4e8ebe7 wheel): A <addr> <size> / F <addr> 0
用法: s1_correlate.py <round.log> [alloc.log]
"""
import re
import sys


def u64_from_slots(s0, s1):
    return (int(s1) << 32) | int(s0)


def main():
    log = open(sys.argv[1], errors="replace").read()
    alloc_log = sys.argv[2] if len(sys.argv) > 2 else None

    events = []
    if alloc_log:
        for line in open(alloc_log, errors="replace"):
            p = line.split()
            if not p:
                continue
            if len(p) >= 6 and p[2] in "ADFSR":  # new format
                events.append((int(p[0]), int(p[1]), p[2], int(p[3]), int(p[4]), p[5]))
            elif p[0] in ("A", "F", "D", "S", "R") and len(p) >= 2:  # old format
                events.append((None, None, p[0], int(p[1]), int(p[2]) if len(p) > 2 else 0, None))
    events.sort(key=lambda e: (e[0] is None, e[0] if e[0] is not None else 0))

    # 旗值: poll 行 slot0/slot1 组成 u64
    polls = re.findall(r"\[adstack_flag\] poll#(\d+) first=(\d+) seq_ok=(\w+) slot0=(\d+) slot1=(\d+) canary=(\w+) slot2=(\d+) flaggpu=(\d+)", log)
    if not polls:  # 旧 wheel 无 first/flaggpu 字段
        polls = [(m[0], "?", m[1], m[2], m[3], m[4], "?", "?") for m in
                 re.findall(r"\[adstack_flag\] poll#(\d+) seq_ok=(\w+) slot0=(\d+) slot1=(\d+) canary=(\w+)", log)]
    print(f"polls: {len(polls)}, alloc events: {len(events)}")

    addr_index = {}
    for i, e in enumerate(events):
        addr_index.setdefault(e[3], []).append(i)

    def lookup(val):
        hits_exact = addr_index.get(val, [])
        hits_range = []
        for addr, idxs in addr_index.items():
            for i in idxs:
                e = events[i]
                if e[2] == "A" and addr <= val < addr + max(e[4], 1):
                    hits_range.append(i)
        return hits_exact, hits_range

    bad = [p for p in polls if p[2] == "NO" or p[5] == "NO"]
    for p in bad:
        pn, first, seq_ok, s0, s1, can, slot2, flaggpu = p
        val = u64_from_slots(s0, s1)
        print(f"\npoll#{pn} first={first} seq_ok={seq_ok} canary={can} slot0={s0} slot1={s1} "
              f"-> u64=0x{val:x} flaggpu={flaggpu}")
        if val:
            hx, hr = lookup(val)
            for i in hx:
                print(f"  EXACT hit: {events[i]}")
            for i in hr:
                print(f"  RANGE hit: {events[i]}")
            if not hx and not hr:
                print("  no alloc/free event matches this address")
        # 前后 12 个事件上下文
        anchor = None
        for i, e in enumerate(events):
            if e[3] == val and val:
                anchor = i
        if anchor is not None:
            lo, hi = max(0, anchor - 6), min(len(events), anchor + 6)
            print("  context:")
            for e in events[lo:hi]:
                mark = " <==" if e[3] == val else ""
                print(f"    {e}{mark}")


if __name__ == "__main__":
    main()

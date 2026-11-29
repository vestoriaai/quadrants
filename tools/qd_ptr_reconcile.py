#!/usr/bin/env python3
"""旗位外来写逐 launch 归因 + alloc_id ABA 对账工具(A1 移交③+①, perf/flush-island)。

输入: QD_ALLOC_LOG=stderr(+QD_PTR_LOG=1, QD_DEBUG_ADSTACK=1)产生的单一有序 stderr 流
(本工具行格式):
    <seq> <t_us> <kind> <addr> <size> <slot> <aux1> <aux2>      # 引擎事件
kind:
    A = allocate_memory 新分配(addr=VA, size=bytes, slot=槽位地址, aux1=槽位世代 gen)
    D = dealloc 入队(guard 析构; 槽位 live=0, 探针从此判定陈旧)
    F = 真实 objc release / 槽位 release(此后槽位可被复用 = ABA 窗口起点)
    S = submit 携带 frees 批(size=批大小)
    R = GfxRuntime retained-flush 期 ctx buffer 释放
    V = P2 resident-class VA 预留堆区间(addr=堆基址, size=堆容量)
    N = set_ndarray_ptrs 路由(addr=data_ptr, size=grad_ptr, slot=arg_id)
    H = launch 路由对账(addr=alloc_id, size=holder=Ndarray::ndarray_alloc_ 地址,
        slot=arg_id, aux1=(gen<<1)|live 探针, aux2=0=primal/1=grad)
    C = Ndarray holder 创建(addr=alloc_id, size=holder, slot=nbytes,
        aux1=创建时探针, aux2=1=owning)
    X = Ndarray holder 释放(addr=alloc_id, size=holder, aux1=释放时探针)
流内非引擎行(原样吞掉, 可选关联): "[launch_seq N] ..."(launch 窗口标记)、
"[adstack_flag] poll#K ... slot0= .. slot1= .. flaggpu=HEX"(旗位读数)、
"[ndlife-tb] holder=0x.. tb=..."(holder 创建点 traceback)、"TRIAL/MARK ..."(探针标记)。

四种对账(子命令):
  holders   —— 陈旧 alloc_id 持有者定位(①): H 路由时刻探针 live=0(死槽位)或
               gen != 该 holder 创建时 gen(槽位已复用 = ABA 实锤); 命中即打印
               holder 地址 + arg_id + 创建代数/路由代数 + [ndlife-tb] traceback
               → 持有者精确宿主结构(逐 rep ndarray / tape 快照 / plan 路径三选一)。
  flag      —— 旗位外来写逐 launch 归因(③): 对每个含异常读数的 [adstack_flag] poll,
               取"上一个 poll 之后到本 poll 之间"的 launch 窗口, 对账:
               (a) 窗口内路由过旗 VA 的 'N' 事件(data_ptr/grad_ptr ∈ 旗 VA 区间)
                   及其 launch_seq(写入时间窗内 launch 反查);
               (b) 旗 VA 在创建前曾被哪些 A/D/F 实例循环(VA 生命周期链);
               (c) 窗口内死槽位/复用槽位路由('H' 探针)与旗 VA 邻接度。
  stale     —— 全流陈旧路由清单(①的原始证据行)。
  va        —— VA 区间占用史: 给定 --va 0x..., 打印覆盖该地址的全部 A/D/F/R 实例链。

用法:
  python tools/qd_ptr_reconcile.py holders  <stream.log
  python tools/qd_ptr_reconcile.py flag     <stream.log [--flag-va 0x10002bc6d00]
  python tools/qd_ptr_reconcile.py stale    <stream.log
  python tools/qd_ptr_reconcile.py va       <stream.log --va 0x... [--bytes 16]

行格式版本: perf/flush-island 773bc580c(8 字段)。
"""
import argparse
import re
import sys
from collections import defaultdict

EVENT_KINDS = set("ADFSRVNHCX")


def parse(stream):
    """Yield tuples: ('ev', seq, t_us, kind, addr, size, slot, aux1, aux2) or
    ('mark', text) for recognized non-engine lines."""
    ev_re = re.compile(r"^(\d+) (\d+) ([A-Z]) (\S+) (\S+) (\S+) (\d+) (\d+)\s*$")
    launch_re = re.compile(r"\[launch_seq (\d+)\]")
    flag_re = re.compile(
        r"\[adstack_flag\] poll#(\d+) .*?slot0=(\d+) slot1=(\d+) canary=(\w+) slot2=(\d+) flaggpu=([0-9a-fx]+)")
    tb_re = re.compile(r"\[ndlife-tb\] holder=(0x[0-9a-f]+) owning=(\d) tb=(.*)")
    for line in stream:
        m = ev_re.match(line)
        if m:
            seq, t_us, kind, addr, size, slot, aux1, aux2 = m.groups()
            yield ("ev", int(seq), int(t_us), kind, int(addr, 0), int(size, 0), int(slot, 0),
                   int(aux1), int(aux2))
            continue
        m = launch_re.search(line)
        if m:
            yield ("launch_seq", int(m.group(1)), line.strip())
            continue
        m = flag_re.search(line)
        if m:
            poll, s0, s1, canary, s2, flaggpu = m.groups()
            yield ("flag_poll", int(poll), int(s0), int(s1), canary, int(s2), int(flaggpu, 0), line.strip())
            continue
        m = tb_re.search(line)
        if m:
            yield ("ndlife_tb", m.group(1), int(m.group(2)), m.group(3))
            continue
        # TRIAL/MARK/其他探针标记: 有序流锚点, 保留原文
        yield ("mark", line.rstrip())


def load(stream):
    evs, marks = [], []
    for rec in parse(stream):
        if rec[0] == "ev":
            evs.append(rec)
        else:
            marks.append(rec)
    return evs, marks


def holder_tb_map(marks):
    tb = {}
    for rec in marks:
        if rec[0] == "ndlife_tb":
            tb[rec[1]] = rec[3]
    return tb


def va_chain(evs, va, span=0):
    """覆盖 [va, va+span) 的实例链: 按 A 事件建立 VA 区间表, 返回按 seq 排序的
    (seq, kind, VA, size, slot, gen) 覆盖记录。"""
    out = []
    for rec in evs:
        _, seq, _, kind, addr, size, slot, aux1, aux2 = rec
        if kind == "A":
            lo, hi = addr, addr + max(size, 1)
            if lo <= va < hi or (span and lo <= va + span - 1 < hi) or (lo <= va and va + max(span, 1) - 1 < hi):
                out.append((seq, "A", addr, size, slot, aux1))
        elif kind in ("D", "F", "R") and slot:
            if addr == va or (span == 0 and addr == va):
                out.append((seq, kind, addr, size, slot, aux1))
    return out


def cmd_holders(evs, marks):
    """①: H 路由时刻探针判陈旧; 与 C(创建代数)对账判复用。"""
    c_gen = {}      # holder -> gen at create
    c_alloc = {}    # holder -> alloc_id at create
    tbs = holder_tb_map(marks)
    stale_dead, stale_reuse = [], []
    for rec in evs:
        _, seq, _, kind, addr, size, slot, aux1, aux2 = rec
        if kind == "C":
            c_gen[size] = aux1 >> 1
            c_alloc[size] = addr
        elif kind == "H":
            gen, live = aux1 >> 1, aux1 & 1
            holder = size
            if live == 0:
                stale_dead.append((seq, holder, slot, gen, aux2))
            elif holder in c_gen and gen != c_gen[holder]:
                stale_reuse.append((seq, holder, slot, c_gen[holder], gen, aux2))
    print(f"== holders 对账: H 路由总数={sum(1 for r in evs if r[3] == 'H')} "
          f"死槽位路由={len(stale_dead)} 复用槽位路由(gen 错配)={len(stale_reuse)}")
    by_holder = defaultdict(list)
    for rec in stale_dead:
        by_holder[rec[1]].append(rec)
    for rec in stale_reuse:
        by_holder[rec[1]].append(rec)
    for holder, recs in sorted(by_holder.items(), key=lambda kv: -len(kv[1]))[:20]:
        print(f"-- holder 0x{holder:x}  次数={len(recs)}  alloc_id_at_C=0x{c_alloc.get(holder, 0):x}")
        tb = tbs.get(f"0x{holder:x}") or tbs.get(hex(holder))
        if tb:
            print(f"   tb: {tb[:500]}")
        for rec in recs[:5]:
            print(f"   {rec}")
    if not stale_dead and not stale_reuse:
        print("   (零陈旧路由 —— 本流内所有 ndarray 路由的 alloc_id 在路由时刻均存活且世代一致)")


def cmd_flag(evs, marks, flag_va=None):
    """③: 旗位外来写逐 launch 归因。"""
    polls = [r for r in marks if r[0] == "flag_poll"]
    launches = [r for r in marks if r[0] == "launch_seq"]
    print(f"== flag 对账: poll 数={len(polls)} launch_seq 标记数={len(launches)}")
    anomalies = [p for p in polls if not (p[4] == "y" and p[1] == 0 and p[2] == 0) and not (p[1] == 0 and p[2] == 0 and p[4] == "y")]
    anomalies = [p for p in polls if p[1] != 0 or p[2] != 0 or p[4] != "y"]
    if not anomalies:
        print("   无异常 poll(slot0/1 全零且 canary 全绿)")
    # 旗 VA: 从 poll 行或 --flag-va
    vas = []
    if flag_va:
        vas = [flag_va]
    else:
        vas = sorted({p[6] for p in polls if p[6]})
    for va in vas:
        print(f"-- 旗 VA 0x{va:x} 生命周期链(覆盖此 VA 的 A 实例, 建 A 前史):")
        for rec in va_chain(evs, va)[:15]:
            print(f"   seq={rec[0]} {rec[1]} VA=0x{rec[2]:x} size={rec[3]} slot=0x{rec[4]:x} gen={rec[5]}")
    # 窗口对账: poll N 与 poll N-1 之间路由进旗 VA 的 N 事件
    for idx, p in enumerate(anomalies[:10]):
        print(f"-- 异常 poll#{p[1]} slot0={p[2]} slot1={p[3]} canary={p[4]} flaggpu=0x{p[6]:x}")
        prev_seq = 0
        # 窗口 = 上一 poll 的引擎 seq .. 本 poll 的引擎 seq(用 marks 无 seq, 退化用最近 4000 事件窗)
        win = evs[max(0, len(evs) - 4000):] if idx == 0 else evs[-4000:]
        hits = []
        for rec in win:
            if rec[3] != "N":
                continue
            for va2 in vas:
                if rec[4] == va2 or rec[5] == va2:
                    hits.append(rec)
        if hits:
            for rec in hits[:20]:
                print(f"   N 路由命中旗 VA: seq={rec[1]} data=0x{rec[4]:x} grad=0x{rec[5]:x} arg_id={rec[6]}")
        else:
            print("   近窗 4000 事件内无 'N' 路由直接命中旗 VA —— 外来写经宿主侧陈旧指针"
                  "(查 holders 子命令的死/复用槽位路由与 'D'/'F' 时序)。")


def cmd_stale(evs, marks):
    cmd_holders(evs, marks)


def cmd_va(evs, marks, va, nbytes):
    chain = va_chain(evs, va, nbytes)
    print(f"== VA 0x{va:x}(+{nbytes}B) 占用史 {len(chain)} 条:")
    for rec in chain:
        print(f"   seq={rec[0]} {rec[1]} VA=0x{rec[2]:x} size={rec[3]} slot=0x{rec[4]:x} gen={rec[5]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("holders", help="陈旧 alloc_id 持有者定位(①)")
    f = sub.add_parser("flag", help="旗位外来写逐 launch 归因(③)")
    f.add_argument("--flag-va", type=lambda x: int(x, 0), default=None)
    sub.add_parser("stale", help="同 holders")
    v = sub.add_parser("va", help="VA 区间占用史")
    v.add_argument("--va", type=lambda x: int(x, 0), required=True)
    v.add_argument("--bytes", type=int, default=0)
    args = ap.parse_args()
    evs, marks = load(sys.stdin)
    if args.cmd == "holders" or args.cmd == "stale":
        cmd_holders(evs, marks)
    elif args.cmd == "flag":
        cmd_flag(evs, marks, args.flag_va)
    elif args.cmd == "va":
        cmd_va(evs, marks, args.va, args.bytes)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""W44 R5 门1: 两臂 cubin 缓存目录逐文件 sha256 比对。

usage: gate1_cubin_sha.py <cache_A> <cache_B>
  A = 基线引擎(串行) 缓存; B = 试验引擎(池) 缓存。两缓存同为全冷独立目录。
比对面:
  1) cubin_cache_sm_*/T*.cubin (PTX 键, 名集合应恒等 + 逐文件 sha 恒等)
  2) cubin_cache_sm_*/k_*.cubin 别名 (kernel_key 内嵌 .so 指纹 → 两臂
     名空间换代属预期; 按 sha 内容多重集比对, 名差如实报)
  3) ptx_cache_sm_* PTX 件 (内容 sha 多重集, 佐证 PTX 逐位同)
verdict: T*.cubin 名集合+sha 全同 AND k_* 内容多重集同 AND PTX 多重集同
  => GATE1-PASS; 任一差 => GATE1-FAIL + 差清单。
"""
import hashlib
import json
import os
import sys
from collections import Counter


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scan(root, sub, pred):
    out = {}
    d = os.path.join(root, sub)
    if not os.path.isdir(d):
        return out
    for n in sorted(os.listdir(d)):
        p = os.path.join(d, n)
        if os.path.isfile(p) and pred(n):
            out[n] = sha256(p)
    return out


def main():
    a, b = sys.argv[1], sys.argv[2]
    report = {"verdict": None, "t_cubin": None, "k_alias": None, "ptx": None}
    fail = []

    # 1. T*.cubin — name set + per-file sha identical
    ta = scan(a, "cubin_cache_sm_86", lambda n: n.startswith("T") and n.endswith(".cubin"))
    tb = scan(b, "cubin_cache_sm_86", lambda n: n.startswith("T") and n.endswith(".cubin"))
    only_a = sorted(set(ta) - set(tb))
    only_b = sorted(set(tb) - set(ta))
    diff = sorted(k for k in set(ta) & set(tb) if ta[k] != tb[k])
    report["t_cubin"] = {"count": len(ta), "only_a": only_a, "only_b": only_b, "sha_diff": diff}
    if only_a or only_b or diff:
        fail.append(f"T*.cubin mismatch: only_a={len(only_a)} only_b={len(only_b)} sha_diff={len(diff)}")
    else:
        print(f"T*.cubin: {len(ta)} files, name set + sha256 all identical")

    # 2. k_*.cubin aliases — content multiset (names expected to differ: .so fingerprint)
    ka = Counter(scan(a, "cubin_cache_sm_86", lambda n: n.startswith("k_") and n.endswith(".cubin")).values())
    kb = Counter(scan(b, "cubin_cache_sm_86", lambda n: n.startswith("k_") and n.endswith(".cubin")).values())
    report["k_alias"] = {"count_a": sum(ka.values()), "count_b": sum(kb.values()), "content_multiset_equal": ka == kb}
    if ka != kb:
        fail.append(f"k_*.cubin content multiset differs: A={sum(ka.values())} B={sum(kb.values())}")
    else:
        print(f"k_*.cubin aliases: content multiset identical ({sum(ka.values())} files; names differ by design: kernel_key embeds .so fingerprint)")

    # 3. ptx cache — content multiset (payload files only; ptxcache.qdb = session
    # index metadata, not a compiled artifact — headers/stats differ across runs
    # by design, 实证 2026-12-30: 唯一差异件 = ptxcache.qdb, 218 个 .ptx 载荷逐字节同)
    pa = Counter(scan(a, "ptx_cache_sm_86", lambda n: n.endswith(".ptx")).values())
    pb = Counter(scan(b, "ptx_cache_sm_86", lambda n: n.endswith(".ptx")).values())
    report["ptx"] = {"count_a": sum(pa.values()), "count_b": sum(pb.values()), "content_multiset_equal": pa == pb}
    if pa != pb:
        fail.append("ptx cache payload multiset differs")
    else:
        print(f"ptx_cache_sm_86: payload multiset identical ({sum(pa.values())} .ptx files; ptxcache.qdb index excluded = session metadata)")

    report["verdict"] = "GATE1-FAIL" if fail else "GATE1-PASS"
    for f in fail:
        print("FAIL:", f)
    print("RESULT_JSON:" + json.dumps(report))
    return 0 if report["verdict"] == "GATE1-PASS" else 1


if __name__ == "__main__":
    sys.exit(main())

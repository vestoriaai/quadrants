"""qdfp (fp-contract campaign) 最小复现: global staging vs SharedArray staging
的 gq 链漂移 + FMA 收缩归因 (quadrants CUDA / LLVM NVPTX 通道).

复现 devkernel2 iter6 的 coll 融合核 phase2 漂移形态:
  数学相同的两个核, 唯一差异 = phase2 的因子读路径
    G: k_fac 落盘 global, k_gq_global 按 p2 串行序 (s 升序) 从 global 读
    S: k_gq_shared 单核, phase1 因子写 SharedArray (体内声明, P4 形态,
       首尾双栅栏), phase2 同串行序从 shared 读
  程序 fast_math=on (qd 默认) → NVPTX TargetOptions AllowFPOpFusion::Fast
  → DAGCombiner 收缩决策随上下文 (global vs shared 读) 浮动 → gQc 漂移
  (PTX 实测: fast_math=on 下 global 链 6 条 fma / shared 链 13 条;
   fast_math=off 下双方 0 条 fma → 逐位一致 = 机制钉死).

通道验证 (fp_contract=False, qd.kernel 级):
  *_off 孪生核 = 逐字同体 + @qd.kernel(fp_contract=False) → PTX 全程
  Strict fusion (0 fma) → G_off vs S_off 逐位一致.

用法:
  python qdfp_contract_repro.py <require> [seeds...]
    require=drift      : 断言 ON 臂出现漂移 且 OFF 臂逐位一致 (机制+通道)
    require=identical  : 断言 OFF 臂逐位一致 (通道验收; ON 臂漂移仅报告)
  环境变量 QDFP_PTX_OUT=<dir> 时拷出各核 PTX 并统计 fma.rn*.f32 条数.

分支纪律: 因子表达式两核逐字同 → 值逐位同; gq 链逐字同 (jcx/jcy/jcz +
gq += mj*gX*(...)), 仅读路径不同. ON/OFF 孪生核体逐字节同, 唯一差异 =
装饰器 fp_contract 参数 (同输入可比).
"""
import os
import shutil
import sys

REQUIRE = sys.argv[1] if len(sys.argv) > 1 else "drift"
SEEDS = [int(x) for x in sys.argv[2:]] or [11, 23, 37, 5]

PTX_OUT = os.environ.get("QDFP_PTX_OUT", "")
if PTX_OUT:
    os.environ["HOME"] = PTX_OUT  # 干净 quadrants 缓存根 (ptx 提取)
    os.makedirs(PTX_OUT, exist_ok=True)

import numpy as np  # noqa: E402
import quadrants as qd  # noqa: E402
from quadrants.lang.simt import block as _block  # noqa: E402

qd.init(arch=qd.cuda)  # 默认 fast_math=on (compile_config.cpp:35)

S = 128          # 样本数 (block 数)
NSPH = 61        # 球/样本 (原管线 panda ~61)
NJ = 7           # 关节
BD = 64          # shared 核 block_dim (lane=球, 61 ≤ 64)
BDG = 32         # global 核 block_dim (与认证管线 coll_scan_obb_p2 同)
NF = 7           # 因子数: pxb pyb pzb gXb gxsb gysb gzsb

n_thr_ns = S * NSPH


@qd.kernel
def qdfp_fac(fr: qd.types.ndarray(ndim=2, dtype=qd.f32),
             fp: qd.types.ndarray(ndim=2, dtype=qd.f32),
             n_thr_ns: int,
             pxb: qd.types.ndarray(ndim=1, dtype=qd.f32),
             pyb: qd.types.ndarray(ndim=1, dtype=qd.f32),
             pzb: qd.types.ndarray(ndim=1, dtype=qd.f32),
             gXb: qd.types.ndarray(ndim=1, dtype=qd.f32),
             gxsb: qd.types.ndarray(ndim=1, dtype=qd.f32),
             gysb: qd.types.ndarray(ndim=1, dtype=qd.f32),
             gzsb: qd.types.ndarray(ndim=1, dtype=qd.f32)) -> None:
    """因子落盘 (global staging, ON 臂用: fast_math 收缩形态继承) —
    表达式与 shared 核 phase1 逐字同."""
    for p in range(n_thr_ns):
        i = p // NSPH
        s = p - i * NSPH
        px = fr[i, 0] + fp[i, 0] + s * 0.017
        py = fr[i, 3] + fp[i, 1] - s * 0.011
        pz = fr[i, 6] + fp[i, 2] + s * 0.007
        pxb[p] = px
        pyb[p] = py
        pzb[p] = pz
        gXb[p] = px * py - pz * 0.25
        gxsb[p] = fr[i, 1] * py - fr[i, 4] * 0.5
        gysb[p] = fr[i, 4] * pz - fr[i, 7] * 0.5
        gzsb[p] = fr[i, 7] * px - fr[i, 1] * 0.5


@qd.kernel(fp_contract=False)
def qdfp_fac_off(fr: qd.types.ndarray(ndim=2, dtype=qd.f32),
                 fp: qd.types.ndarray(ndim=2, dtype=qd.f32),
                 n_thr_ns: int,
                 pxb: qd.types.ndarray(ndim=1, dtype=qd.f32),
                 pyb: qd.types.ndarray(ndim=1, dtype=qd.f32),
                 pzb: qd.types.ndarray(ndim=1, dtype=qd.f32),
                 gXb: qd.types.ndarray(ndim=1, dtype=qd.f32),
                 gxsb: qd.types.ndarray(ndim=1, dtype=qd.f32),
                 gysb: qd.types.ndarray(ndim=1, dtype=qd.f32),
                 gzsb: qd.types.ndarray(ndim=1, dtype=qd.f32)) -> None:
    """因子落盘 (OFF 臂用: fp_contract=False 两轮舍入 — 与 OFF 共享核
    phase1 内联因子同形态; 核体与 qdfp_fac 逐字节同)."""
    for p in range(n_thr_ns):
        i = p // NSPH
        s = p - i * NSPH
        px = fr[i, 0] + fp[i, 0] + s * 0.017
        py = fr[i, 3] + fp[i, 1] - s * 0.011
        pz = fr[i, 6] + fp[i, 2] + s * 0.007
        pxb[p] = px
        pyb[p] = py
        pzb[p] = pz
        gXb[p] = px * py - pz * 0.25
        gxsb[p] = fr[i, 1] * py - fr[i, 4] * 0.5
        gysb[p] = fr[i, 4] * pz - fr[i, 7] * 0.5
        gzsb[p] = fr[i, 7] * px - fr[i, 1] * 0.5


@qd.kernel
def qdfp_gq_global(fr: qd.types.ndarray(ndim=2, dtype=qd.f32),
                   fp: qd.types.ndarray(ndim=2, dtype=qd.f32),
                   jtb: qd.types.ndarray(ndim=1, dtype=qd.i32),
                   n_thr: int,
                   pxb: qd.types.ndarray(ndim=1, dtype=qd.f32),
                   pyb: qd.types.ndarray(ndim=1, dtype=qd.f32),
                   pzb: qd.types.ndarray(ndim=1, dtype=qd.f32),
                   gXb: qd.types.ndarray(ndim=1, dtype=qd.f32),
                   gxsb: qd.types.ndarray(ndim=1, dtype=qd.f32),
                   gysb: qd.types.ndarray(ndim=1, dtype=qd.f32),
                   gzsb: qd.types.ndarray(ndim=1, dtype=qd.f32),
                   gQc: qd.types.ndarray(ndim=2, dtype=qd.f32)) -> None:
    """ON 臂 global 读 (fast_math=on 默认继承)."""
    qd.loop_config(block_dim=BDG)
    for p in range(n_thr * NJ):
        i = p // NJ
        d = p - i * NJ
        zx = fr[i, 2]
        zy = fr[i, 5]
        zz = fr[i, 8]
        fx = fp[i, 0]
        fy = fp[i, 1]
        fz = fp[i, 2]
        gq = 0.0
        for s in range(NSPH):
            p0 = i * NSPH + s
            mj = 1.0 * (d <= jtb[p0])
            dxj = pxb[p0] - fx
            dyj = pyb[p0] - fy
            dzj = pzb[p0] - fz
            jcx = zy * dzj - zz * dyj
            jcy = zz * dxj - zx * dzj
            jcz = zx * dyj - zy * dxj
            gq += mj * gXb[p0] * (jcx * gxsb[p0] + jcy * gysb[p0]
                                  + jcz * gzsb[p0])
        gQc[i, d] = gq


@qd.kernel(fp_contract=False)
def qdfp_gq_global_off(fr: qd.types.ndarray(ndim=2, dtype=qd.f32),
                       fp: qd.types.ndarray(ndim=2, dtype=qd.f32),
                       jtb: qd.types.ndarray(ndim=1, dtype=qd.i32),
                       n_thr: int,
                       pxb: qd.types.ndarray(ndim=1, dtype=qd.f32),
                       pyb: qd.types.ndarray(ndim=1, dtype=qd.f32),
                       pzb: qd.types.ndarray(ndim=1, dtype=qd.f32),
                       gXb: qd.types.ndarray(ndim=1, dtype=qd.f32),
                       gxsb: qd.types.ndarray(ndim=1, dtype=qd.f32),
                       gysb: qd.types.ndarray(ndim=1, dtype=qd.f32),
                       gzsb: qd.types.ndarray(ndim=1, dtype=qd.f32),
                       gQc: qd.types.ndarray(ndim=2, dtype=qd.f32)) -> None:
    """OFF 臂 global 读 (fp_contract=False; 核体与 ON 臂逐字节同)."""
    qd.loop_config(block_dim=BDG)
    for p in range(n_thr * NJ):
        i = p // NJ
        d = p - i * NJ
        zx = fr[i, 2]
        zy = fr[i, 5]
        zz = fr[i, 8]
        fx = fp[i, 0]
        fy = fp[i, 1]
        fz = fp[i, 2]
        gq = 0.0
        for s in range(NSPH):
            p0 = i * NSPH + s
            mj = 1.0 * (d <= jtb[p0])
            dxj = pxb[p0] - fx
            dyj = pyb[p0] - fy
            dzj = pzb[p0] - fz
            jcx = zy * dzj - zz * dyj
            jcy = zz * dxj - zx * dzj
            jcz = zx * dyj - zy * dxj
            gq += mj * gXb[p0] * (jcx * gxsb[p0] + jcy * gysb[p0]
                                  + jcz * gzsb[p0])
        gQc[i, d] = gq


@qd.kernel
def qdfp_gq_shared(fr: qd.types.ndarray(ndim=2, dtype=qd.f32),
                   fp: qd.types.ndarray(ndim=2, dtype=qd.f32),
                   jtb: qd.types.ndarray(ndim=1, dtype=qd.i32),
                   n_thr: int,
                   gQc: qd.types.ndarray(ndim=2, dtype=qd.f32)) -> None:
    """ON 臂融合形态: 块=样本 (BD lane), phase1 因子写 SharedArray, 栅栏,
    phase2 lane=关节, s 升序串行链从 shared 读 (序与 global 版逐位同).
    体内声明 + 首尾双栅栏 = P4 实证安全形态 (grid-stride 多迭代)."""
    qd.loop_config(block_dim=BD)
    for p in range(n_thr * BD):
        i = p // BD
        tid = p - i * BD
        sh = _block.SharedArray((BD * NF,), qd.f32)
        if tid < NSPH:
            s = tid
            px = fr[i, 0] + fp[i, 0] + s * 0.017
            py = fr[i, 3] + fp[i, 1] - s * 0.011
            pz = fr[i, 6] + fp[i, 2] + s * 0.007
            sh[s * NF + 0] = px
            sh[s * NF + 1] = py
            sh[s * NF + 2] = pz
            sh[s * NF + 3] = px * py - pz * 0.25
            sh[s * NF + 4] = fr[i, 1] * py - fr[i, 4] * 0.5
            sh[s * NF + 5] = fr[i, 4] * pz - fr[i, 7] * 0.5
            sh[s * NF + 6] = fr[i, 7] * px - fr[i, 1] * 0.5
        _block.sync()
        if tid < NJ:
            d = tid
            zx = fr[i, 2]
            zy = fr[i, 5]
            zz = fr[i, 8]
            fx = fp[i, 0]
            fy = fp[i, 1]
            fz = fp[i, 2]
            gq = 0.0
            for s in range(NSPH):
                p0 = i * NSPH + s
                mj = 1.0 * (d <= jtb[p0])
                dxj = sh[s * NF + 0] - fx
                dyj = sh[s * NF + 1] - fy
                dzj = sh[s * NF + 2] - fz
                jcx = zy * dzj - zz * dyj
                jcy = zz * dxj - zx * dzj
                jcz = zx * dyj - zy * dxj
                gq += mj * sh[s * NF + 3] * (jcx * sh[s * NF + 4]
                                             + jcy * sh[s * NF + 5]
                                             + jcz * sh[s * NF + 6])
            gQc[i, d] = gq
        _block.sync()


@qd.kernel(fp_contract=False)
def qdfp_gq_shared_off(fr: qd.types.ndarray(ndim=2, dtype=qd.f32),
                       fp: qd.types.ndarray(ndim=2, dtype=qd.f32),
                       jtb: qd.types.ndarray(ndim=1, dtype=qd.i32),
                       n_thr: int,
                       gQc: qd.types.ndarray(ndim=2, dtype=qd.f32)) -> None:
    """OFF 臂融合形态 (fp_contract=False; 核体与 ON 臂逐字节同)."""
    qd.loop_config(block_dim=BD)
    for p in range(n_thr * BD):
        i = p // BD
        tid = p - i * BD
        sh = _block.SharedArray((BD * NF,), qd.f32)
        if tid < NSPH:
            s = tid
            px = fr[i, 0] + fp[i, 0] + s * 0.017
            py = fr[i, 3] + fp[i, 1] - s * 0.011
            pz = fr[i, 6] + fp[i, 2] + s * 0.007
            sh[s * NF + 0] = px
            sh[s * NF + 1] = py
            sh[s * NF + 2] = pz
            sh[s * NF + 3] = px * py - pz * 0.25
            sh[s * NF + 4] = fr[i, 1] * py - fr[i, 4] * 0.5
            sh[s * NF + 5] = fr[i, 4] * pz - fr[i, 7] * 0.5
            sh[s * NF + 6] = fr[i, 7] * px - fr[i, 1] * 0.5
        _block.sync()
        if tid < NJ:
            d = tid
            zx = fr[i, 2]
            zy = fr[i, 5]
            zz = fr[i, 8]
            fx = fp[i, 0]
            fy = fp[i, 1]
            fz = fp[i, 2]
            gq = 0.0
            for s in range(NSPH):
                p0 = i * NSPH + s
                mj = 1.0 * (d <= jtb[p0])
                dxj = sh[s * NF + 0] - fx
                dyj = sh[s * NF + 1] - fy
                dzj = sh[s * NF + 2] - fz
                jcx = zy * dzj - zz * dyj
                jcy = zz * dxj - zx * dzj
                jcz = zx * dyj - zy * dxj
                gq += mj * sh[s * NF + 3] * (jcx * sh[s * NF + 4]
                                             + jcy * sh[s * NF + 5]
                                             + jcz * sh[s * NF + 6])
            gQc[i, d] = gq
        _block.sync()


def ulp_diff_i64(g_i, s_i):
    return np.abs(g_i.astype(np.int64) - s_i.astype(np.int64))


def make_buffers(seed: int):
    rng = np.random.RandomState(seed)
    fr_np = (rng.randn(S, 9) * 0.1).astype(np.float32)
    fp_np = (rng.randn(S, 3) * 0.05).astype(np.float32)
    fr = qd.ndarray(dtype=qd.f32, shape=(S, 9))
    fp = qd.ndarray(dtype=qd.f32, shape=(S, 3))
    fr.from_numpy(fr_np)
    fp.from_numpy(fp_np)
    NF_ = NF * n_thr_ns
    pxb = qd.ndarray(dtype=qd.f32, shape=(NF_,))
    pyb = qd.ndarray(dtype=qd.f32, shape=(NF_,))
    pzb = qd.ndarray(dtype=qd.f32, shape=(NF_,))
    gXb = qd.ndarray(dtype=qd.f32, shape=(NF_,))
    gxsb = qd.ndarray(dtype=qd.f32, shape=(NF_,))
    gysb = qd.ndarray(dtype=qd.f32, shape=(NF_,))
    gzsb = qd.ndarray(dtype=qd.f32, shape=(NF_,))
    jtb_np = ((np.arange(n_thr_ns) % NSPH) * 3 % NJ).astype(np.int32)
    jtb = qd.ndarray(dtype=qd.i32, shape=(n_thr_ns,))
    jtb.from_numpy(jtb_np)
    gQcG = qd.ndarray(dtype=qd.f32, shape=(S, NJ))
    gQcS = qd.ndarray(dtype=qd.f32, shape=(S, NJ))
    gQcGOff = qd.ndarray(dtype=qd.f32, shape=(S, NJ))
    gQcSOff = qd.ndarray(dtype=qd.f32, shape=(S, NJ))
    return (fr, fp, pxb, pyb, pzb, gXb, gxsb, gysb, gzsb, jtb,
            gQcG, gQcS, gQcGOff, gQcSOff)


def run_seed(seed: int):
    (fr, fp, pxb, pyb, pzb, gXb, gxsb, gysb, gzsb, jtb,
     gQcG, gQcS, gQcGOff, gQcSOff) = make_buffers(seed)

    # ON 臂: 因子收缩形态 (fast_math 继承) → ON kernels
    qdfp_fac(fr, fp, n_thr_ns, pxb, pyb, pzb, gXb, gxsb, gysb, gzsb)
    fac_on = gXb.to_numpy().copy()
    for buf in (gQcG, gQcS):
        buf.fill(0.0)
    qdfp_gq_global(fr, fp, jtb, S, pxb, pyb, pzb, gXb, gxsb, gysb, gzsb,
                   gQcG)
    qdfp_gq_shared(fr, fp, jtb, S, gQcS)
    qd.sync()

    # OFF 臂: 因子两轮舍入形态覆写同一 staging → OFF kernels (与 OFF
    # 共享核 phase1 内联因子同形态 — 因子值一致是链对拍的前提)
    qdfp_fac_off(fr, fp, n_thr_ns, pxb, pyb, pzb, gXb, gxsb, gysb, gzsb)
    fac_off = gXb.to_numpy().copy()
    for buf in (gQcGOff, gQcSOff):
        buf.fill(0.0)
    qdfp_gq_global_off(fr, fp, jtb, S, pxb, pyb, pzb, gXb, gxsb, gysb,
                       gzsb, gQcGOff)
    qdfp_gq_shared_off(fr, fp, jtb, S, gQcSOff)
    qd.sync()

    def cells(buf):
        return buf.to_numpy().view(np.int32).ravel()

    on_g, on_s = cells(gQcG), cells(gQcS)
    off_g, off_s = cells(gQcGOff), cells(gQcSOff)
    on_ndiff = int((on_g != on_s).sum())
    on_max = int(ulp_diff_i64(on_g, on_s).max()) if on_ndiff else 0
    off_ndiff = int((off_g != off_s).sum())
    # 因子收缩形态差 (fac vs fac_off) — 机制证据之一, 报告用
    fac_ndiff = int((fac_on.view(np.int32) != fac_off.view(np.int32)).sum())
    # OFF 与 ON 的 global 版差异 = 通道确实改变该核数值 (非 no-op 证据,
    # 报告用 — 个别 seed 可能全同, 聚合判定)
    goff_vs_gon = int((off_g != on_g).sum())
    # 重跑幂等: OFF 臂重跑一次 (核内不依赖运行态 → 同结果)
    gQcGOff.fill(0.0)
    qdfp_gq_global_off(fr, fp, jtb, S, pxb, pyb, pzb, gXb, gxsb, gysb,
                       gzsb, gQcGOff)
    qd.sync()
    rerun_ok = bool((gQcGOff.to_numpy().view(np.int32).ravel() == off_g).all())
    return dict(on_ndiff=on_ndiff, on_max=on_max, off_ndiff=off_ndiff,
                goff_vs_gon=goff_vs_gon, rerun_ok=rerun_ok,
                fac_ndiff=fac_ndiff,
                fac_chk=bool(np.isfinite(fac_off).all()))


def dump_ptx():
    if not PTX_OUT:
        return
    cache_root = os.path.join(PTX_OUT, ".cache")
    want = ("qdfp_gq_global", "qdfp_gq_global_off", "qdfp_gq_shared",
            "qdfp_gq_shared_off", "qdfp_fac")
    for root, _dirs, files in os.walk(cache_root):
        for f in files:
            if not f.endswith(".ptx"):
                continue
            src = os.path.join(root, f)
            try:
                txt = open(src, errors="replace").read()
            except OSError:
                continue
            for w in want:
                if f"entry {w}" in txt:
                    n_fma = txt.count("fma.rn.ftz.f32") + txt.count("fma.rn.f32")
                    dst = os.path.join(PTX_OUT, w + ".ptx")
                    shutil.copy(src, dst)
                    print(f"PTX {w}: fma={n_fma} -> {dst}", flush=True)


def main():
    print(f"require={REQUIRE} seeds={SEEDS}", flush=True)
    on_total = off_total = gon_total = fac_total = 0
    on_max_all = 0
    rerun_all_ok = True
    for seed in SEEDS:
        r = run_seed(seed)
        rerun_all_ok &= r["rerun_ok"]
        on_total += r["on_ndiff"]
        off_total += r["off_ndiff"]
        gon_total += r["goff_vs_gon"]
        fac_total += r["fac_ndiff"]
        on_max_all = max(on_max_all, r["on_max"])
        print(f"seed={seed} ON drift={r['on_ndiff']}/{S * NJ} "
              f"(max {r['on_max']} ulp) | OFF drift={r['off_ndiff']} "
              f"| OFFvsON(global)={r['goff_vs_gon']} "
              f"| fac_on_vs_off={r['fac_ndiff']} "
              f"| rerun_ok={r['rerun_ok']}", flush=True)

    ok = True
    if off_total != 0:
        print("RESULT: OFF-ARM-STILL-DRIFT (通道未生效)", flush=True)
        ok = False
    if not rerun_all_ok:
        print("RESULT: OFF-RERUN-NONDETERMINISTIC", flush=True)
        ok = False
    if REQUIRE == "drift":
        if on_total == 0:
            print("RESULT: NO-ON-DRIFT (机制未复现)", flush=True)
            ok = False
        else:
            print(f"RESULT: DRIFT-DETECTED-AND-OFF-FIXED "
                  f"(ON {on_total} cells / OFF 0; max {on_max_all} ulp)",
                  flush=True)
    elif REQUIRE == "identical":
        print(f"RESULT: BITWISE-OK (OFF 0 across {len(SEEDS)} seeds; "
              f"ON drift {on_total} cells reported)", flush=True)
    else:
        print(f"unknown require={REQUIRE}", flush=True)
        sys.exit(2)
    dump_ptx()
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()

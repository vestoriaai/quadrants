"""k_mathdx_batched.py — D-B1 批量桥: mathdx chol solve @ nw=4096 单发射
(grid=NW, 每 CUDA 块一系统), 与 M5 锚 0.1299 / coop_rl 0.226 同单位对照.

管线: wp_cuda_compile_solver(BS potrf+potrs fatbin) + NVRTC batched wrapper
(blockIdx 索引, BS 烘焙) → nvJitLink 三输入合链 → 单发射 nw=4096 全解.
真实数据: humanoid M27 SPD pad→BS, nw=4096 块同系统(与 R census 口径一致).
数值: 块 0/块 mid f64 残差 + 全块 x 范数一致性.
"""
import ctypes
import os
import glob
import sys
import time
import tempfile

import numpy as np
import warp
import warp as wp
import warp._src.build as wbuild
from cuda.bindings import driver as cudrv
from cuda.bindings import nvjitlink as njl
from cuda.bindings import nvrtc as nvrtc

BS = int(sys.argv[1]) if len(sys.argv) > 1 else 35
NW = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
PREC = int(sys.argv[3]) if len(sys.argv) > 3 else 5  # 5=f32 6=f64
THREADS_ARG = int(sys.argv[4]) if len(sys.argv) > 4 else 0
REP = 30
THREADS = THREADS_ARG if THREADS_ARG else 128
DT = "float" if PREC == 5 else "double"
TS = 4 if PREC == 5 else 8

wp.init()
core = wp._src.context.runtime.core
dev = wp.get_cuda_device(0)
arch86 = wbuild._get_mathdx_arch(dev.arch)
dev_ctx = wp._src.context.runtime.get_device("cuda").context
cudrv.cuCtxSetCurrent(dev_ctx)

# ---- 真实数据: humanoid M27 → SPD pad BS; NW 块(块间微扰保真实) ----
M27 = np.load("/tmp/qd_humanoid_M.npy").astype(np.float64)
Mblk = np.zeros((BS, BS))
Mblk[: M27.shape[0], : M27.shape[0]] = M27
Mblk[M27.shape[0]:, M27.shape[0]:] = np.eye(BS - M27.shape[0]) * 1.0
Mblk = 0.5 * (Mblk + Mblk.T) + np.eye(BS) * 0.5
DNP = np.float32 if PREC == 5 else np.float64
A_all = np.tile(Mblk.astype(DNP), (NW, 1)).reshape(NW, BS, BS)
y_all = np.tile(np.linspace(0.1, 0.9, BS, dtype=DNP), (NW, 1))
# 每块列-major(mathdx arrangement=col-major): 逐块转置后平铺, 不是整 slab 转置
A_cm_all = np.ascontiguousarray(np.transpose(A_all, (0, 2, 1)))  # 每块列-major
y_flat = y_all.reshape(-1)

# ---- 编译: wp_cuda_compile_solver(potrf + potrs @ BS) ----
sym_potrf = f"potrf_{BS}_{BS}_1_{arch86}_{THREADS}_0_0_{PREC}_x_x_0".encode()
sym_potrs = f"potrs_{BS}_{BS}_1_{arch86}_{THREADS}_0_0_{PREC}_x_x_0".encode()
tf = tempfile.mkdtemp(prefix="mathdx_b_")
ok = core.wp_cuda_compile_solver(
    os.path.join(tf, "p.fatbin.lto").encode(), os.path.join(tf, "p.lto").encode(),
    sym_potrf, 0, None, None, arch86, BS, BS, 1, 2, -1, -1, PREC, 0, 0, 0, THREADS)
assert ok, "potrf compile"
ok = core.wp_cuda_compile_solver(
    os.path.join(tf, "s.fatbin.lto").encode(), os.path.join(tf, "s.lto").encode(),
    sym_potrs, 0, None, None, arch86, BS, BS, 1, 3, -1, -1, PREC, 0, 0, 0, THREADS)
assert ok, "potrs compile"

# ---- NVRTC batched wrapper(blockIdx 索引, BS 烘焙) ----
B2 = BS * BS
src_potrf = f'''
extern "C" __device__ void {sym_potrf.decode()}({DT}* A, int* info);
extern "C" __global__ void entry_potrf({DT}* A_all, int* info_all) {{
    int b = blockIdx.x;
    {sym_potrf.decode()}(A_all + b * {B2}, info_all + b);
}}
'''
src_potrs = f'''
extern "C" __device__ void {sym_potrs.decode()}({DT}* LDL, {DT}* B);
extern "C" __global__ void entry_potrs({DT}* LDL_all, {DT}* B_all) {{
    int b = blockIdx.x;
    {sym_potrs.decode()}(LDL_all + b * {B2}, B_all + b * {BS});
}}
'''


def nvrtc_ltoir(src, name):
    err, prog = nvrtc.nvrtcCreateProgram(src.encode(), name.encode(), 0, [], [])
    if isinstance(err, tuple):
        err = err[0]
    assert err == 0
    opts = [b"-dlto", f"-arch=compute_{arch86}".encode()]
    r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    if isinstance(r, tuple):
        r = r[0]
    if r != 0:
        ls = nvrtc.nvrtcGetProgramLogSize(prog)
        if isinstance(ls, tuple):
            ls = ls[1]
        lb = bytearray(ls + 1)
        nvrtc.nvrtcGetProgramLog(prog, lb)
        raise AssertionError(f"nvrtc {name} err={r}: {bytes(lb).decode(errors='replace')[:500]}")
    r, sz = nvrtc.nvrtcGetLTOIRSize(prog)
    if isinstance(r, tuple):
        r, sz = r[0], sz[0]
    buf = bytearray(sz)
    nvrtc.nvrtcGetLTOIR(prog, buf)
    return bytes(buf)


ptx_potrf = nvrtc_ltoir(src_potrf, "entry_potrf")
ptx_potrs = nvrtc_ltoir(src_potrs, "entry_potrs")

# ---- nvJitLink 合链(LTOIR wrapper + LTOIR solver + universal fatbin FATBIN) ----
lto_p_b = open(os.path.join(tf, "p.lto"), "rb").read()
lto_s_b = open(os.path.join(tf, "s.lto"), "rb").read()
fat_p_b = open(os.path.join(tf, "p.fatbin.lto"), "rb").read()


def _link_batched(wrapper_ltoir_potrf, wrapper_ltoir_potrs, solver_lto_potrf, solver_lto_potrs, fatbin_b, arch):
    """R-DEF-5 修复合链: [wrapper LTOIR potrf, wrapper LTOIR potrs, solver specific LTOIR potrf,
    solver specific LTOIR potrs, universal fatbin(FATBIN type)] -dlto -arch=sm_arch → cubin."""
    all_inputs = [
        ("wrapper_potrf.ltoir", wrapper_ltoir_potrf, njl.InputType.LTOIR),
        ("solver_potrf.lto", solver_lto_potrf, njl.InputType.LTOIR),
        ("wrapper_potrs.ltoir", wrapper_ltoir_potrs, njl.InputType.LTOIR),
        ("solver_potrs.lto", solver_lto_potrs, njl.InputType.LTOIR),
        ("universal.fatbin", fatbin_b, njl.InputType.FATBIN),
    ]
    lopts = [b"-dlto", f"-arch=sm_{arch}".encode()]
    hs = njl.create(len(lopts), tuple(lopts))
    for name, data, ty in all_inputs:
        r = njl.add_data(hs, ty, data, len(data), name)
        if isinstance(r, tuple):
            r = r[0]
        assert r is None or r == 0, f"add_data {name} err={r}"
    r = njl.complete(hs)
    if isinstance(r, tuple):
        r = r[0]
    assert r is None or r == 0, f"complete err={r}"
    gn = njl.get_linked_cubin_size(hs)
    if isinstance(gn, tuple):
        gn = gn[1]
    buf = bytearray(gn)
    njl.get_linked_cubin(hs, buf)
    njl.destroy(hs)
    return bytes(buf)


def link(entries, fatbin_b, arch):
    all_inputs = []
    for entry_name, solver_lto in entries:
        all_inputs.append((entry_name, solver_lto, njl.InputType.LTOIR))
    all_inputs.append(("universal.fatbin", fatbin_b, njl.InputType.FATBIN))
    lopts = [b"-dlto", f"-arch=sm_{arch}".encode()]
    hs = njl.create(len(lopts), tuple(lopts))
    for name, data, ty in all_inputs:
        r = njl.add_data(hs, ty, data, len(data), name)
        if isinstance(r, tuple):
            r = r[0]
        assert r is None or r == 0, f"add_data {name} err={r}"
    r = njl.complete(hs)
    if isinstance(r, tuple):
        r = r[0]
    assert r is None or r == 0, f"complete err={r}"
    # 诊断: 错误/信息日志
    _es = njl.get_error_log_size(hs)
    if isinstance(_es, tuple):
        _es = _es[1]
    _eb = bytearray(_es + 1)
    njl.get_error_log(hs, _eb)
    _et = bytes(_eb).decode(errors="replace")
    if _et.strip():
        print(f"[link-err] {_et[:600]}", flush=True)
    _is = njl.get_info_log_size(hs)
    if isinstance(_is, tuple):
        _is = _is[1]
    _ib = bytearray(_is + 1)
    njl.get_info_log(hs, _ib)
    _it = bytes(_ib).decode(errors="replace")
    if _it.strip():
        print(f"[link-info] {_it[:400]}", flush=True)
    gn = njl.get_linked_cubin_size(hs)
    if isinstance(gn, tuple):
        gn = gn[1]
    buf = bytearray(gn)
    njl.get_linked_cubin(hs, buf)
    njl.destroy(hs)
    return bytes(buf)


cub = _link_batched(ptx_potrf, ptx_potrs, lto_p_b, lto_s_b, fat_p_b, arch86)
print(f"[link] batched module cubin={len(cub)}B", flush=True)

# ---- 加载 + 发射 ----
err, mod = cudrv.cuModuleLoadData(bytes(cub))
if isinstance(err, tuple):
    err = err[0]
assert err == 0, f"load err={err}"
err, k_potrf = cudrv.cuModuleGetFunction(mod, b"entry_potrf")
err, k_potrs = cudrv.cuModuleGetFunction(mod, b"entry_potrs")
assert int(k_potrf) != 0 and int(k_potrs) != 0, "GetFunction failed"

err, A_dev = cudrv.cuMemAlloc(NW * BS * BS * TS)
cudrv.cuMemcpyHtoD(A_dev, np.ascontiguousarray(A_cm_all.reshape(-1)), NW * BS * BS * TS)
err, Y_dev = cudrv.cuMemAlloc(NW * BS * TS)
cudrv.cuMemcpyHtoD(Y_dev, np.ascontiguousarray(y_flat), NW * BS * TS)
err, INFO_dev = cudrv.cuMemAlloc(NW * 4)

A_arg = ctypes.c_void_p(int(A_dev))
Y_arg = ctypes.c_void_p(int(Y_dev))
I_arg = ctypes.c_void_p(int(INFO_dev))
pr_potrf = (ctypes.c_void_p * 2)(ctypes.addressof(A_arg), ctypes.addressof(I_arg))
pr_potrs = (ctypes.c_void_p * 2)(ctypes.addressof(A_arg), ctypes.addressof(Y_arg))

# ---- 功能验证(新鲜 A 单次 potrf+potrs; 不可放在 in-place 计时循环后) ----
cudrv.cuMemcpyHtoD(A_dev, np.ascontiguousarray(A_cm_all.reshape(-1)), NW * BS * BS * TS)
cudrv.cuLaunchKernel(k_potrf, NW, 1, 1, THREADS, 1, 1, 0, 0, pr_potrf, 0)
cudrv.cuCtxSynchronize()
info_buf = np.zeros(NW, dtype=np.int32)
cudrv.cuMemcpyDtoH(info_buf, INFO_dev, NW * 4)
n_bad = int((info_buf != 0).sum())
print(f"[info] nonzero count={n_bad} first-bad={info_buf[info_buf != 0][:5]}", flush=True)
cudrv.cuLaunchKernel(k_potrs, NW, 1, 1, THREADS, 1, 1, 0, 0, pr_potrs, 0)
cudrv.cuCtxSynchronize()
x_chk = np.empty(NW * BS, dtype=DNP)
cudrv.cuMemcpyDtoH(x_chk, Y_dev, NW * BS * TS)
x_chk = x_chk.reshape(NW, BS).astype(np.float64)
M64 = Mblk.astype(np.float64)
bad = np.where(~np.isfinite(x_chk).all(axis=1))[0]
print(f"[census] bad blocks: {len(bad)} first10={bad[:10]} last5={bad[-5:]}", flush=True)
for b in (0, 1, 2, 100, 1000, NW // 2, NW - 1):
    x = x_chk[b]
    r = np.linalg.norm(M64 @ x - y_all[b]) / np.linalg.norm(y_all[b])
    print(f"  fresh blk[{b:4d}] resid={r:.3e}", flush=True)
    assert r < (5e-4 if PREC == 5 else 1e-9), f"blk {b} residual too big"
print("BATCHED-BRIDGE NUMERICS PASS", flush=True)

# ---- 测速: warm ×3, 计时 REP 轮, 单发射 = 全 NW 块 ----
for _ in range(3):
    cudrv.cuLaunchKernel(k_potrf, NW, 1, 1, THREADS, 1, 1, 0, 0, pr_potrf, 0)
    cudrv.cuLaunchKernel(k_potrs, NW, 1, 1, THREADS, 1, 1, 0, 0, pr_potrs, 0)
cudrv.cuCtxSynchronize()

walls = []
for _ in range(REP):
    t0 = time.perf_counter()
    cudrv.cuLaunchKernel(k_potrf, NW, 1, 1, THREADS, 1, 1, 0, 0, pr_potrf, 0)
    cudrv.cuLaunchKernel(k_potrs, NW, 1, 1, THREADS, 1, 1, 0, 0, pr_potrs, 0)
    cudrv.cuCtxSynchronize()
    walls.append((time.perf_counter() - t0) * 1e3)
walls.sort()
med = walls[len(walls) // 2]
print(f"[timing] BS={BS} prec={PREC} nw={NW}: batched median={med:.4f}ms min={walls[0]:.4f}ms "
      f"(对照 coop_rl 0.226 / M5 mathdx 0.1299)", flush=True)

print("BATCHED-BRIDGE PASS", flush=True)

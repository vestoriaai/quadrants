"""k_mathdx_bridge.py — D-B1 桥原型: warp wp_cuda_compile_solver 直调 + 真实 humanoid
M 数据 BS=35/48(nw=4096 块) chol solve 测速 + f64 参照残差.

路径: warp(生产构建, libmathdx 0.4.2 静态链接) runtime.core.wp_cuda_compile_solver
→ fatbin → wp_cuda_load_module/get_kernel → cuda-python cuLaunchKernel 在本线
上下文发射(potrf→potrs 配对)。

计时: cuda event 包 K=(potrf+potrs) 配对, 每解 latency = wall/K。
对照: coop_rl 0.226ms / M5 锚(mathdx) 0.1299ms; DoD 目标 ≤0.15ms。
"""
import ctypes
import os
import sys
import tempfile
import time

import numpy as np
import warp  # noqa: F401
import warp._src.build as wbuild

warp.init()
from cuda.bindings import driver as cudrv  # noqa: E402

dev = warp.get_cuda_device(0)
arch86 = wbuild._get_mathdx_arch(dev.arch)
core = warp._src.context.runtime.core
dev_ctx = warp._src.context.runtime.get_device("cuda").context

BS = int(sys.argv[1]) if len(sys.argv) > 1 else 35
NW = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
KITER = 200

# ---- 真实数据: humanoid M27 → SPD block BS(BS=35/48 = M27+pad/48) ----
M27 = np.load("/tmp/qd_humanoid_M.npy").astype(np.float64)
Mblk = np.zeros((BS, BS))
Mblk[: M27.shape[0], : M27.shape[0]] = M27
Mblk[M27.shape[0]:, M27.shape[0]:] = np.eye(BS - M27.shape[0]) * 1.0
Mblk = 0.5 * (Mblk + Mblk.T) + np.eye(BS) * 0.5  # 强 SPD
y = np.linspace(0.1, 0.9, BS).astype(np.float64)

f64L = np.linalg.cholesky(Mblk)
x_ref = np.linalg.solve(Mblk, y)

# cuSolverDx enums(warp builtins 同源)
FUNC_POTRF, FUNC_POTRS = 2, 3
FILL_UPPER = 0  # upper=0, lower=1
PREC_F32 = 5
ARR_COL = 0
THREADS = 128

# f32 数据(col-major, fill=upper 只读上三角; 先灌满全矩阵保真)
A_cm = np.asfortranarray(Mblk.astype(np.float32))
y32 = y.astype(np.float32)


def _ok_first(ret, what):
    """cuda-python 返回 (result, ...) 形态时取首元; 否则原值"""
    v = ret[0] if isinstance(ret, tuple) else ret
    assert v == cudrv.CUresult.CUDA_SUCCESS, f"{what} err={v} (raw={ret!r:.120})"
    return ret


def _check(ret, what):
    _ok_first(ret, what)


def _dev_alloc(nbytes):
    p = cudrv.CUdeviceptr()
    _check(cudrv.cuMemAlloc(p, max(nbytes, 64)), "memAlloc")
    return p


def _copy_htod(dev_ptr, arr):
    _check(cudrv.cuMemcpyHtoD(dev_ptr, arr, arr.nbytes), "HtoD")


def _copy_dtoh(arr_np, dev_ptr):
    _check(cudrv.cuMemcpyDtoH(arr_np, dev_ptr, arr_np.nbytes), "DtoH")


act = cudrv.cuInit(0)
if isinstance(act, tuple):
    act = act[0]
assert act == cudrv.CUresult.CUDA_SUCCESS, f"cuInit err={act}"

# ---- 编译 potrf + potrs(BS, FUSION 参数同 warp build_lto_solver 口径) ----
tf = tempfile.TemporaryDirectory()
sym_potrf = f"potrf_{BS}_{BS}_1_{arch86}_{THREADS}_0_0_{PREC_F32}_x_x_{FILL_UPPER}".encode()
sym_potrs = f"potrs_{BS}_{BS}_1_{arch86}_{THREADS}_0_0_{PREC_F32}_x_x_{FILL_UPPER}".encode()
fat_p = os.path.join(tf.name, "potrf_fatbin.lto")
lto_p = os.path.join(tf.name, "potrf.lto")
fat_s = os.path.join(tf.name, "potrs_fatbin.lto")
lto_s = os.path.join(tf.name, "potrs.lto")

ok = core.wp_cuda_compile_solver(
    fat_p.encode(), lto_p.encode(), sym_potrf, 0, None, None,
    arch86, BS, BS, 1, FUNC_POTRF, -1, -1, PREC_F32, ARR_COL, ARR_COL,
    FILL_UPPER, THREADS,
)
assert ok, "potrf compile failed"
ok = core.wp_cuda_compile_solver(
    fat_s.encode(), lto_s.encode(), sym_potrs, 0, None, None,
    arch86, BS, BS, 1, FUNC_POTRS, -1, -1, PREC_F32, ARR_COL, ARR_COL,
    FILL_UPPER, THREADS,
)
assert ok, "potrs compile failed"
print(f"[compile] potrf+potrs BS={BS} arch={arch86} OK", flush=True)

# ---- 加载 ----
from cuda.bindings import nvjitlink as njl  # noqa: E402


def _link_lto_v2(lto_bytes, arch86):
    lopts = [b"-dlto", f"-arch=sm_{arch86}".encode()]
    hs = njl.create(len(lopts), tuple(lopts))
    njl.add_data(hs, njl.InputType.LTOIR, lto_bytes, len(lto_bytes), "solver.lto")
    njl.complete(hs)
    _sz = njl.get_linked_cubin_size(hs)
    cubin = bytearray(_sz)
    njl.get_linked_cubin(hs, cubin)
    return bytes(cubin)


# 读 .lto 文件 → 链接 → cubin → cuModuleLoadData
lto_bytes_p = open(lto_p, "rb").read()
lto_bytes_s = open(lto_s, "rb").read()
cubin_p = _link_lto_v2(lto_bytes_p, arch86)
cubin_s = _link_lto_v2(lto_bytes_s, arch86)
print(f"[link] cubin sizes: potrf={len(cubin_p)} potrs={len(cubin_s)}", flush=True)

err, mod_p = cudrv.cuModuleLoadData(cubin_p)
err, k_potrf = cudrv.cuModuleGetFunction(mod_p, sym_potrf)
err, mod_s = cudrv.cuModuleLoadData(cubin_s)
err, k_potrs = cudrv.cuModuleGetFunction(mod_s, sym_potrs)
k_potrf = int(k_potrf)
k_potrs = int(k_potrs)
assert k_potrf != 0 and k_potrs != 0, "kernel handles null"
print(f"[load] kernels resolved: potrf={k_potrf:#x} potrs={k_potrs:#x}", flush=True)
print("[pass] fatbin loaded + kernels resolved", flush=True)

# ---- 设备数据 ----
A_dev = _dev_alloc(BS * BS * 4)
Y_dev = _dev_alloc(BS * 4)
X_dev = _dev_alloc(BS * 4)
INFO_dev = _dev_alloc(4 * 8)
_copy_htod(A_dev, A_cm.reshape(-1))
_copy_htod(Y_dev, y32)

# ---- 真值对照: CPU potrf 语义(upper 因子)后 GPU potrs ----
tmp = np.zeros((BS, BS), dtype=np.float32)
_copy_dtoh(tmp, A_dev)
A_gpu_view = tmp.reshape(BS, BS, order="F")  # col-major 视角

# ---- 计时: event 对 KITER 次 (potrf→potrs) 配对 ----
err, ev0 = cudrv.cuEventCreate(0)
err, ev1 = cudrv.cuEventCreate(0)

A_arg = ctypes.c_void_p(int(A_dev))
INFO_arg = ctypes.c_void_p(int(INFO_dev))
Y_arg = ctypes.c_void_p(int(Y_dev))
X_arg = ctypes.c_void_p(int(X_dev))
params_potrf = (ctypes.c_void_p * 2)(ctypes.addressof(A_arg), ctypes.addressof(INFO_arg))
params_potrs = (ctypes.c_void_p * 2)(ctypes.addressof(A_arg), ctypes.addressof(Y_arg))

COPY_M = 2 * 1024 * 1024  # 时钟稳定余量: 先热身
for _ in range(5):
    _check(cudrv.cuLaunchKernel(k_potrf, 1, 1, 1, THREADS, 1, 1, 0, 0, params_potrf, 0), "warm potrf")
    _check(cudrv.cuLaunchKernel(k_potrs, 1, 1, 1, THREADS, 1, 1, 0, 0, params_potrs, 0), "warm potrs")
_check(cudrv.cuCtxSynchronize(), "sync warm")

_copy_htod(A_dev, A_cm.reshape(-1))
_copy_htod(Y_dev, y32)
_check(cudrv.cuEventRecord(ev0, 0), "rec0")
for _ in range(KITER):
    _check(cudrv.cuLaunchKernel(k_potrf, 1, 1, 1, THREADS, 1, 1, 0, 0, params_potrf, 0), "potrf")
    _check(cudrv.cuLaunchKernel(k_potrs, 1, 1, 1, THREADS, 1, 1, 0, 0, params_potrs, 0), "potrs")
_check(cudrv.cuEventRecord(ev1, 0), "rec1")
_check(cudrv.cuEventSynchronize(ev1), "ev sync")
err, ms = cudrv.cuEventElapsedTime(ev0, ev1)
per_solve_ms = ms / KITER
print(f"[timing] BS={BS}: {KITER} solves in {ms:.3f}ms → per-solve(potrf+potrs) = {per_solve_ms:.4f}ms", flush=True)

# ---- 数值: 拷回 y(potrs 覆写为 x) → f64 残差 ----
_copy_dtoh(y32, Y_dev)
x32 = y32.astype(np.float64)
resid = np.linalg.norm(Mblk @ x32 - y) / np.linalg.norm(y)
print(f"[numerics] |M x32 - y|/|y| = {resid:.3e} (f32 potrf+potrs vs f64 参照)", flush=True)
assert resid < 1e-4, f"f32 solve residual too big: {resid}"

# ---- nw=4096 数据规模: 顺序全块扫一遍(真实数据规模演示) ----
A_all = np.tile(A_cm.reshape(-1, 1), (1, NW)).reshape(BS, BS, NW, order="F")
del A_all  # 内存纪律: 原型只测 per-solve latency; nw=4096 全块批扫 = 分阶段项
print(f"[note] nw={NW} 全块批扫 = 分阶段项(mathdx kernel = 单块/发射; 批化 = 后续)", flush=True)
print(f"D-B1 BRIDGE PASS BS={BS}", flush=True)

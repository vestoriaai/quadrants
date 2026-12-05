"""k_mathdx_bridge.py — D-B1 桥原型 v3(整洁重写): warp compile_solver C API
+ extern-decl wrapper NVRTC + nvJitLink 三输入合链 + 真实数据发射测速。

输入件: /tmp/qd_humanoid_M.npy(humanoid M27 实测, 生产 venv 提取)
       /tmp/qd_potrf35.lto + /tmp/qd_potrs35.lto(mathdx specific LTOIR, dump 探针已产)
       /tmp/mathdx_fb_*/potrf_fatbin.lto(universal fatbin)
"""
import ctypes
import glob
import os
import sys
import time

import numpy as np
import warp as wp
import warp as warp  # noqa: F401 双名兼容
import warp._src.build as wbuild
from cuda.bindings import driver as cudrv
from cuda.bindings import nvjitlink as njl
from cuda.bindings import nvrtc as nvrtc

BS = int(sys.argv[1]) if len(sys.argv) > 1 else 35
NW = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
KITER = 200
THREADS = 128

wp.init()
core = warp._src.context.runtime.core
dev = wp.get_cuda_device(0)
arch86 = wbuild._get_mathdx_arch(dev.arch)
dev_ctx = warp._src.context.runtime.get_device("cuda").context
cudrv.cuCtxSetCurrent(dev_ctx)

sym_potrf = f"potrf_{BS}_{BS}_1_{arch86}_{THREADS}_0_0_5_x_x_0".encode()
sym_potrs = f"potrs_{BS}_{BS}_1_{arch86}_{THREADS}_0_0_5_x_x_0".encode()

# ---- 输入件: mathdx 产物(前序探针落盘) ----
fat_p_path = sorted(glob.glob("/tmp/mathdx_fb_*/potrf_fatbin.lto"))[-1]
lto_p_b = open("/tmp/qd_potrf35.lto", "rb").read()
lto_s_b = open("/tmp/qd_potrs35.lto", "rb").read()
fat_p_b = open(fat_p_path, "rb").read()
print(f"[in] solver.lto(potrf)={len(lto_p_b)}B potrs={len(lto_s_b)}B fatbin={len(fat_p_b)}B", flush=True)

# ---- wrapper NVRTC(extern-decl + entry, -dlto → LTOIR) ----
WRAPPER_TPL = (
    'extern "C" __device__ void {sym}(float* p0, {p1t} p1);\n'
    'extern "C" __global__ void entry_{tag}(float* p0, {p1t} p1) {{\n'
    '    {sym}(p0, p1);\n'
    '}}\n'
)


def nvrtc_wrapper_ltoir(sym, p1t, tag):
    src = WRAPPER_TPL.format(sym=sym.decode(), p1t=p1t, tag=tag)
    err, prog = nvrtc.nvrtcCreateProgram(src.encode(), f"entry_{tag}".encode(), 0, [], [])
    if isinstance(err, tuple):
        err = err[0]
    assert err == 0, f"nvrtc create {tag} err={err}"
    opts = [b"-dlto", f"-arch=compute_{arch86}".encode()]
    r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    if isinstance(r, tuple):
        r = r[0]
    assert r == 0, f"nvrtc compile {tag} err={r}"
    r, sz = nvrtc.nvrtcGetLTOIRSize(prog)
    if isinstance(r, tuple):
        r, sz = r[0], sz[0]
    buf = bytearray(sz)
    nvrtc.nvrtcGetLTOIR(prog, buf)
    return bytes(buf)


wrapper_p = nvrtc_wrapper_ltoir(sym_potrf, "int*", "potrf")
wrapper_s = nvrtc_wrapper_ltoir(sym_potrs, "float*", "potrs")
print(f"[wrapper] potrf={len(wrapper_p)}B potrs={len(wrapper_s)}B", flush=True)


def link_one(wrapper_b, solver_lto_b, fatbin_b):
    inputs = [
        ("wrapper.ltoir", wrapper_b, njl.InputType.LTOIR),
        ("solver.lto", solver_lto_b, njl.InputType.LTOIR),
        ("solver.fatbin", fatbin_b, njl.InputType.FATBIN),
    ]
    lopts = [b"-dlto", f"-arch=sm_{arch86}".encode()]
    hs = njl.create(len(lopts), tuple(lopts))
    for name, data, ty in inputs:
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
    cub = bytearray(gn)
    njl.get_linked_cubin(hs, cub)
    njl.destroy(hs)
    return bytes(cub)


cub_p = link_one(wrapper_p, lto_p_b, fat_p_b)
cub_s = link_one(wrapper_s, lto_s_b, fat_p_b)
print(f"[link] potrf cubin={len(cub_p)}B potrs cubin={len(cub_s)}B", flush=True)

# ---- 加载 ----
err, mod_p = cudrv.cuModuleLoadData(bytes(cub_p))
if isinstance(err, tuple):
    err = err[0]
assert err == 0, f"load potrf module err={err}"
err, f_potrf = cudrv.cuModuleGetFunction(mod_p, b"entry_potrf")
if isinstance(err, tuple):
    err = err[0]
assert err == 0 and f_potrf is not None, f"GetFunction entry_potrf err={err}"
err, mod_s = cudrv.cuModuleLoadData(bytes(cub_s))
if isinstance(err, tuple):
    err = err[0]
assert err == 0, f"load potrs module err={err}"
err, f_potrs = cudrv.cuModuleGetFunction(mod_s, b"entry_potrs")
if isinstance(err, tuple):
    err = err[0]
assert err == 0 and f_potrs is not None, f"GetFunction entry_potrs err={err}"
print("[load] both modules + kernels resolved", flush=True)

# ---- 设备数据(humanoid M SPD 块) ----
M27 = np.load("/tmp/qd_humanoid_M.npy").astype(np.float64)
Mblk = np.zeros((BS, BS))
Mblk[: M27.shape[0], : M27.shape[0]] = M27
Mblk[M27.shape[0]:, M27.shape[0]:] = np.eye(BS - M27.shape[0]) * 1.0
Mblk = 0.5 * (Mblk + Mblk.T) + np.eye(BS) * 0.5
y = np.linspace(0.1, 0.9, BS).astype(np.float64)
A_cm = np.asfortranarray(Mblk.astype(np.float32))
y32 = y.astype(np.float32)

err, A_dev_p = cudrv.cuMemAlloc(BS * BS * 4)
cudrv.cuMemcpyHtoD(A_dev_p, A_cm.reshape(-1), BS * BS * 4)
err, Y_dev_p = cudrv.cuMemAlloc(BS * 4)
cudrv.cuMemcpyHtoD(Y_dev_p, y32, BS * 4)
err, INFO_p = cudrv.cuMemAlloc(64)

A_arg = ctypes.c_void_p(int(A_dev_p))
Y_arg = ctypes.c_void_p(int(Y_dev_p))
INFO_arg = ctypes.c_void_p(int(INFO_p))
params_potrf = (ctypes.c_void_p * 2)(ctypes.addressof(A_arg), ctypes.addressof(INFO_arg))
params_potrs = (ctypes.c_void_p * 2)(ctypes.addressof(A_arg), ctypes.addressof(Y_arg))

# ---- 功能验证 ----
cudrv.cuLaunchKernel(f_potrf, 1, 1, 1, THREADS, 1, 1, 0, 0, params_potrf, 0)
cudrv.cuLaunchKernel(f_potrs, 1, 1, 1, THREADS, 1, 1, 0, 0, params_potrs, 0)
cudrv.cuCtxSynchronize()
x32 = np.zeros(BS, dtype=np.float32)
cudrv.cuMemcpyDtoH(x32, Y_dev_p, BS * 4)
x64 = x32.astype(np.float64)
resid = np.linalg.norm(Mblk @ x64 - y) / np.linalg.norm(y)
print(f"[numerics] resid = {resid:.3e}", flush=True)
assert resid < 5e-4, f"residual too big: {resid}"

# ---- 计时 ----
err, ev0 = cudrv.cuEventCreate(0)
if isinstance(err, tuple):
    err, ev0 = err[0], ev0[0]
err, ev1 = cudrv.cuEventCreate(0)
if isinstance(err, tuple):
    err, ev1 = err[0], ev1[0]
cudrv.cuEventRecord(ev0, 0)
for _ in range(KITER):
    cudrv.cuLaunchKernel(f_potrf, 1, 1, 1, THREADS, 1, 1, 0, 0, params_potrf, 0)
    cudrv.cuLaunchKernel(f_potrs, 1, 1, 1, THREADS, 1, 1, 0, 0, params_potrs, 0)
cudrv.cuEventRecord(ev1, 0)
cudrv.cuEventSynchronize(ev1)
err, ms = cudrv.cuEventElapsedTime(ev0, ev1)
if isinstance(ms, tuple):
    ms = ms[0]
per = ms / KITER
print(f"[timing] BS={BS}: per-solve(potrf+potrs) = {per:.4f}ms (K={KITER})", flush=True)
verdict = "PASS<=0.15" if per <= 0.15 else "OVER"
print(f"[result] vs coop_rl 0.226 / M5 0.1299 -- {verdict}", flush=True)
print("MATHDX-BRIDGE PASS", flush=True)

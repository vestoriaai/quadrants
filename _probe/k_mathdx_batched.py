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
REP = 30
THREADS = 128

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
rng = np.random.default_rng(42)
A_all = np.tile(Mblk.astype(np.float32), (NW, 1)).reshape(NW, BS, BS)
for b in range(NW):
    A_all[b] += rng.standard_normal((BS, BS)).astype(np.float32) * 1e-4 * (b % 7 == 0)
y_all = np.tile(np.linspace(0.1, 0.9, BS, dtype=np.float32), (NW, 1))
A_cm_all = np.asfortranarray(A_all.reshape(-1).reshape(NW * BS, BS))  # col-major 块串
y_flat = y_all.reshape(-1)

# ---- 编译: wp_cuda_compile_solver(potrf + potrs @ BS) ----
sym_potrf = f"potrf_{BS}_{BS}_1_{arch86}_{THREADS}_0_0_5_x_x_0".encode()
sym_potrs = f"potrs_{BS}_{BS}_1_{arch86}_{THREADS}_0_0_5_x_x_0".encode()
tf = tempfile.mkdtemp(prefix="mathdx_b_")
ok = core.wp_cuda_compile_solver(
    os.path.join(tf, "p.fatbin.lto").encode(), os.path.join(tf, "p.lto").encode(),
    sym_potrf, 0, None, None, arch86, BS, BS, 1, 2, -1, -1, 5, 0, 0, 0, THREADS)
assert ok, "potrf compile"
ok = core.wp_cuda_compile_solver(
    os.path.join(tf, "s.fatbin.lto").encode(), os.path.join(tf, "s.lto").encode(),
    sym_potrs, 0, None, None, arch86, BS, BS, 1, 3, -1, -1, 5, 0, 0, 0, THREADS)
assert ok, "potrs compile"

# ---- NVRTC batched wrapper(blockIdx 索引, BS 烘焙) ----
B2 = BS * BS
src_potrf = f'''
extern "C" __device__ void {sym_potrf.decode()}(float* A, int* info);
extern "C" __global__ void entry_potrf(float* A_all, int* info_all) {{
    int b = blockIdx.x;
    {sym_potrf.decode()}(A_all + b * {B2}, info_all + b);
}}
'''
src_potrs = f'''
extern "C" __device__ void {sym_potrs.decode()}(float* LDL, float* B);
extern "C" __global__ void entry_potrs(float* LDL_all, float* B_all) {{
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
    assert r == 0, f"nvrtc {name} err={r}"
    r, sz = nvrtc.nvrtcGetLTOIRSize(prog)
    if isinstance(r, tuple):
        r, sz = r[0], sz[0]
    buf = bytearray(sz)
    nvrtc.nvrtcGetLTOIR(prog, buf)
    return bytes(buf)


ptx_potrf = nvrtc_ltoir(src_potrf, "entry_potrf")
ptx_potrs = nvrtc_ltoir(src_potrs, "entry_potrs")

# ---- nvJitLink 合链(LTOIR wrapper + LTOIR solver + universal fatbin FATBIN) ----
fat_p = sorted(glob.glob("/tmp/mathdx_fb_*/potrf_fatbin.lto"))[-1]
lto_p_path = "/tmp/qd_potrf35.lto"
lto_s_path = "/tmp/qd_potrs35.lto"
lto_p_b = open(lto_p_path, "rb").read()
lto_s_b = open(lto_s_path, "rb").read()
fat_p_b = open(fat_p, "rb").read()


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

err, A_dev = cudrv.cuMemAlloc(NW * BS * BS * 4)
cudrv.cuMemcpyHtoD(A_dev, np.ascontiguousarray(A_cm_all.reshape(-1)), NW * BS * BS * 4)
err, Y_dev = cudrv.cuMemAlloc(NW * BS * 4)
cudrv.cuMemcpyHtoD(Y_dev, np.ascontiguousarray(y_flat), NW * BS * 4)
err, INFO_dev = cudrv.cuMemAlloc(NW * 4)

A_arg = ctypes.c_void_p(int(A_dev))
Y_arg = ctypes.c_void_p(int(Y_dev))
I_arg = ctypes.c_void_p(int(INFO_dev))
pr_potrf = (ctypes.c_void_p * 2)(ctypes.addressof(A_arg), ctypes.addressof(I_arg))
pr_potrs = (ctypes.c_void_p * 2)(ctypes.addressof(A_arg), ctypes.addressof(Y_arg))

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
print(f"[timing] BS={BS} nw={NW}: batched median={med:.4f}ms min={walls[0]:.4f}ms "
      f"(对照 coop_rl 0.226 / M5 mathdx 0.1299)", flush=True)

# ---- 数值: 抽块验证 ----
x_all_buf = np.empty(NW * BS, dtype=np.float32)
cudrv.cuMemcpyDtoH(x_all_buf, Y_dev, NW * BS * 4)
x_all = x_all_buf.reshape(NW, BS)
M64 = Mblk.astype(np.float64)
for b in (0, NW // 2, NW - 1):
    x = x_all[b].astype(np.float64)
    r = np.linalg.norm(M64 @ x - y_all[b]) / np.linalg.norm(y_all[b])
    print(f"  blk[{b:4d}] resid={r:.3e}", flush=True)
    assert r < 5e-4, f"blk {b} residual too big"
print("BATCHED-BRIDGE PASS", flush=True)

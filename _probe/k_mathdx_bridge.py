"""k_mathdx_bridge.py — D-B1 桥原型 v2: extern-decl wrapper PTX + nvJitLink 合链.

架构(warp 生产同构, 免 mathdx 头文件):
  1. core.wp_cuda_compile_solver → solver universal fatbin(libmathdx 设备库 +
     solver device function, 符号 = warp 格式 potrf_35_35_1_...).
  2. NVRTC 编译 wrapper PTX: extern __device__ 声明 solver device fn +
     __global__ entry 转发(参数透传)。
  3. nvJitLink 合链 [wrapper PTX + solver fatbin] → cubin → entry 可发射。
真实数据: humanoid M27(SPD)pad 到 BS(35/48), nw=4096 块逐块测速 + f64 包络。
"""
import ctypes

size_t_max = (1 << 64) - 1
import os
import sys
import tempfile

import numpy as np
import warp  # noqa: F401
import warp._src.build as wbuild
from cuda.bindings import driver as cudrv
from cuda.bindings import nvjitlink as njl
from cuda.bindings import nvrtc as nvrtc

warp.init()
core = warp._src.context.runtime.core
dev = warp.get_cuda_device(0)
arch86 = wbuild._get_mathdx_arch(dev.arch)
dev_ctx = warp._src.context.runtime.get_device("cuda").context
cudrv.cuCtxSetCurrent(dev_ctx)  # cuda-python 调用与 warp 同上下文

BS = int(sys.argv[1]) if len(sys.argv) > 1 else 35
NW = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
KITER = 200
FUNC_POTRF, FUNC_POTRS = 2, 3
FILL_UPPER = 0
PREC_F32 = 5
ARR_COL = 0
THREADS = 128

M27 = np.load("/tmp/qd_humanoid_M.npy").astype(np.float64)
Mblk = np.zeros((BS, BS))
Mblk[: M27.shape[0], : M27.shape[0]] = M27
Mblk[M27.shape[0]:, M27.shape[0]:] = np.eye(BS - M27.shape[0]) * 1.0
Mblk = 0.5 * (Mblk + Mblk.T) + np.eye(BS) * 0.5
y = np.linspace(0.1, 0.9, BS).astype(np.float64)
x_ref = np.linalg.solve(Mblk, y)
A_cm = np.asfortranarray(Mblk.astype(np.float32))
y32 = y.astype(np.float32)


def _nvrtc_wrapper_ptx(dev_fn, param_ctype, entry_name):
    """extern __device__ 声明 + __global__ entry 转发(参数透传, 免 mathdx 头)."""
    parts = [p.strip() for p in param_ctype.split(",")]
    base = parts[0].split()[:-1]  # 类型词
    typed = []
    for i, part in enumerate(parts):
        typed.append(f"{part} p{i}")
    param_ctype_named = ", ".join(typed)
    param_names = ", ".join(f"p{i}" for i in range(len(parts)))
    src_tpl = '''extern "C" __device__ void {dev_fn}({param_ctype_named});
extern "C" __global__ void {entry_name}({param_ctype_named}) {{
    {dev_fn}({param_names});
}}
'''
    src = src_tpl.format(dev_fn=dev_fn, param_ctype_named=param_ctype_named, entry_name=entry_name,
                         param_names=param_names)
    err, prog = nvrtc.nvrtcCreateProgram(src.encode(), entry_name.encode(), 0, [], [])
    if isinstance(err, tuple):
        err = err[0]
    assert err == 0, f"nvrtc create err={err}"
    opts = []  # R-DEF-5 族: wrapper 走 PTX(非 LTOIR)以 PTX+LTOIR 混合合链
    r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    if isinstance(r, tuple):
        r = r[0]
    if r != 0:
        r2, log = nvrtc.nvrtcGetProgramLogSize(prog)
        logbuf = bytearray(log + 1)
        nvrtc.nvrtcGetProgramLog(prog, logbuf)
        raise AssertionError(f"nvrtc compile err={r}: {bytes(logbuf).decode(errors='replace')[:300]}")
    r, sz = nvrtc.nvrtcGetPTXSize(prog)
    if isinstance(r, tuple):
        r, sz = r[0], sz[0]
    buf = bytearray(sz)
    nvrtc.nvrtcGetPTX(prog, buf)
    return bytes(buf)


def _link(wrapper_src, entry_name, solver_lto_bytes, fatbin_bytes, arch, out_dir):
    """生产路径: core.wp_cuda_compile_program(NVRTC wrapper + nvJitLink 合链
    [solver.lto LTOIR + universal fatbin 设备库]) → 输出 cubin 文件路径。"""
    out_path = os.path.join(out_dir, f"linked_{entry_name}.cubin")
    inputs = [solver_lto_bytes, fatbin_bytes]
    arr_lto = (ctypes.c_char_p * len(inputs))(*inputs)
    arr_sz = (ctypes.c_size_t * len(inputs))(*[len(x) for x in inputs])
    arr_ty = (ctypes.c_int * len(inputs))(*([0, 0]))  # nvJitLinkInputType.LTOIR
    inc_dir = os.path.join(out_dir, "inc")
    os.makedirs(inc_dir, exist_ok=True)
    result = core.wp_cuda_compile_program(
        wrapper_src.encode(), entry_name.encode(), arch, b"", inc_dir.encode(), 0, None,
        False, 3, False, False, False, False, False, False, False,
        out_path.encode(), inc_dir.encode(),
        ctypes.c_size_t(1), ctypes.cast(arr_lto, ctypes.POINTER(ctypes.c_char_p)),
        ctypes.cast(arr_sz, ctypes.POINTER(ctypes.c_size_t)),
        ctypes.cast(arr_ty, ctypes.POINTER(ctypes.c_int)),
    )
    if result == 0 or result == size_t_max:
        raise AssertionError(f"wp_cuda_compile_program failed, result={result}")
    return open(out_path, "rb").read()


def _mk_bridge(bs, threads=THREADS):
    sym_potrf = f"potrf_{bs}_{bs}_1_{arch86}_{threads}_0_0_{PREC_F32}_x_x_{FILL_UPPER}"
    sym_potrs = f"potrs_{bs}_{bs}_1_{arch86}_{threads}_0_0_{PREC_F32}_x_x_{FILL_UPPER}"
    tf = tempfile.TemporaryDirectory()
    tfd = tf.name
    fat_p = os.path.join(tfd, "potrf_fatbin.lto")
    fat_s = os.path.join(tfd, "potrs_fatbin.lto")
    lto_p = os.path.join(tfd, "p.lto")
    lto_s = os.path.join(tfd, "s.lto")
    ok = core.wp_cuda_compile_solver(
        fat_p.encode(), lto_p.encode(), sym_potrf.encode(), 0, None, None,
        arch86, bs, bs, 1, FUNC_POTRF, -1, -1, PREC_F32, ARR_COL, ARR_COL, FILL_UPPER, threads)
    assert ok, "potrf compile"
    ok = core.wp_cuda_compile_solver(
        fat_s.encode(), lto_s.encode(), sym_potrs.encode(), 0, None, None,
        arch86, bs, bs, 1, FUNC_POTRS, -1, -1, PREC_F32, ARR_COL, ARR_COL, FILL_UPPER, threads)
    assert ok, "potrs compile"
    fat_p_b = open(fat_p, "rb").read()
    fat_s_b = open(fat_s, "rb").read()
    lto_p_b = open(lto_p, "rb").read()
    lto_s_b = open(lto_s, "rb").read()

    # 生产路径合链: engine 内部 NVRTC 编译 wrapper C 源 + nvJitLink 合链
    # [solver .lto LTOIR + universal fatbin](wp_cuda_compile_program, 与
    # warp tile kernel 生产链接同码路径)。
    src_potrf = (
        'extern "C" __device__ void ' + sym_potrf + '(float* p0, int* p1);\n'
        'extern "C" __global__ void entry_potrf(float* p0, int* p1) {\n'
        '    ' + sym_potrf + '(p0, p1);\n'
        '}\n'
    )
    src_potrs = (
        'extern "C" __device__ void ' + sym_potrs + '(float* p0, float* p1);\n'
        'extern "C" __global__ void entry_potrs(float* p0, float* p1) {\n'
        '    ' + sym_potrs + '(p0, p1);\n'
        '}\n'
    )
    cub_p = _link(src_potrf, "entry_potrf", lto_p_b, fat_p_b, arch86, tfd)
    cub_s = _link(src_potrs, "entry_potrs", lto_s_b, fat_s_b, arch86, tfd)
    err, mod_p = cudrv.cuModuleLoadData(cub_p)
    # 符号探测: entry 名与裸 solver 名都试
    for nm in (f"entry_potrf_{bs}".encode(), sym_potrf.encode()):
        r, kf = cudrv.cuModuleGetFunction(mod_p, nm)
        kf_i = int(kf) if kf is not None else 0
        print(f"[probe] mod_p try {nm.decode()!r}: err={r} handle={kf_i:#x}", flush=True)
    err, mod_s = cudrv.cuModuleLoadData(cub_s)
    for nm in (f"entry_potrs_{bs}".encode(), sym_potrs.encode()):
        r, kf = cudrv.cuModuleGetFunction(mod_s, nm)
        kf_i = int(kf) if kf is not None else 0
        print(f"[probe] mod_s try {nm.decode()!r}: err={r} handle={kf_i:#x}", flush=True)
    err, f_potrf = cudrv.cuModuleGetFunction(mod_p, f"entry_potrf_{bs}".encode())
    err, f_potrs = cudrv.cuModuleGetFunction(mod_s, f"entry_potrs_{bs}".encode())
    return int(f_potrf), int(f_potrs)


def _dev_alloc(nbytes):
    err, p = cudrv.cuMemAlloc(max(nbytes, 64))
    assert err == 0 and int(p) != 0, f"alloc failed err={err}"
    return p


def _copy_htod(dev_ptr, arr):
    cudrv.cuMemcpyHtoD(dev_ptr, arr, arr.nbytes)


def _copy_dtoh(arr_np, dev_ptr):
    cudrv.cuMemcpyDtoH(arr_np, dev_ptr, arr_np.nbytes)


A_dev = _dev_alloc(BS * BS * 4)
Y_dev = _dev_alloc(BS * 4)
INFO_dev = _dev_alloc(64)
_copy_htod(A_dev, A_cm.reshape(-1))
_copy_htod(Y_dev, y32)

f_potrf, f_potrs = _mk_bridge(BS)
print(f"[bridge] BS={BS} potrf={f_potrf:#x} potrs={f_potrs:#x}", flush=True)

A_arg = ctypes.c_void_p(int(A_dev))
Y_arg = ctypes.c_void_p(int(Y_dev))
INFO_arg = ctypes.c_void_p(int(INFO_dev))
params_potrf = (ctypes.c_void_p * 2)(ctypes.addressof(A_arg), ctypes.addressof(INFO_arg))
params_potrs = (ctypes.c_void_p * 2)(ctypes.addressof(Y_arg), ctypes.addressof(A_arg))

for _ in range(5):
    cudrv.cuLaunchKernel(f_potrf, 1, 1, 1, THREADS, 1, 1, 0, 0, params_potrf, 0)
    cudrv.cuLaunchKernel(f_potrs, 1, 1, 1, THREADS, 1, 1, 0, 0, params_potrs, 0)
cudrv.cuCtxSynchronize()

x32 = np.zeros(BS, dtype=np.float32)
_copy_dtoh(x32, Y_dev)
x64 = x32.astype(np.float64)
resid = np.linalg.norm(Mblk @ x64 - y) / np.linalg.norm(y)
print(f"[numerics] BS={BS} resid = {resid:.3e}", flush=True)
assert resid < 5e-4, f"residual too big {resid}"

_copy_htod(Y_dev, y32)
err, ev0 = cudrv.cuEventCreate(0)
err, ev1 = cudrv.cuEventCreate(0)
cudrv.cuEventRecord(ev0, 0)
for _ in range(KITER):
    cudrv.cuLaunchKernel(f_potrf, 1, 1, 1, THREADS, 1, 1, 0, 0, params_potrf, 0)
    cudrv.cuLaunchKernel(f_potrs, 1, 1, 1, THREADS, 1, 1, 0, 0, params_potrs, 0)
cudrv.cuEventRecord(ev1, 0)
cudrv.cuEventSynchronize(ev1)
err, ms = cudrv.cuEventElapsedTime(ev0, ev1)
print(f"[timing] BS={BS}: per-solve(potrf+potrs) = {ms / KITER:.4f}ms  (K={KITER})", flush=True)
verdict = "PASS≤0.15" if ms / KITER <= 0.15 else f"OVER({ms / KITER:.3f})"
print(f"[result] vs coop_rl 0.226 / M5 mathdx 锚 0.1299 — {verdict}", flush=True)

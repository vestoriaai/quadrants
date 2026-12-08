"""k_mathdx_linkmatrix.py — R-DEF-5/合链矩阵: wrapper×solver 输入组合系统扫描.

输入件(前序已产): /tmp/mathdx_fb_*/potrf_fatbin.lto(universal fatbin)
+ /tmp/qd_potrf35.lto(specific LTOIR) + NVRTC wrapper(PTX 与 LTOIR 双形态).
组合: {PTX, LTOIR} wrapper × {LTOIR, FATBIN} solver × {有/无 fatbin} × {-dlto}.
判定: complete 成功 + GetFunction(entry_potrf_35) 非空 → 可发射组合.
"""
import ctypes
import glob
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
cudrv.cuCtxSetCurrent(dev_ctx)

BS = 35
SYMBOL = f"potrf_{BS}_{BS}_1_{arch86}_128_0_0_5_x_x_0"
ENTRY = "entry_potrf_35"

WRAPPER_SRC = (
    'extern "C" __device__ void ' + SYMBOL + '(float* p0, int* p1);\n'
    'extern "C" __global__ void ' + ENTRY + '(float* p0, int* p1) {\n'
    '    ' + SYMBOL + '(p0, p1);\n'
    '}\n'
)


def nvrtc_wrapper(lto_mode):
    src = WRAPPER_SRC
    err, prog = nvrtc.nvrtcCreateProgram(src.encode(), ENTRY.encode(), 0, [], [])
    if isinstance(err, tuple):
        err = err[0]
    assert err == 0, f"nvrtc create {err}"
    opts = [b"-arch=compute_86"]
    if lto_mode:
        opts.append(b"-dlto")
    r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    if isinstance(r, tuple):
        r = r[0]
    if r != 0:
        return None, f"nvrtc compile err={r}"
    if lto_mode:
        r, sz = nvrtc.nvrtcGetLTOIRSize(prog)
        buf = bytearray(sz)
        nvrtc.nvrtcGetLTOIR(prog, buf)
    else:
        r, sz = nvrtc.nvrtcGetPTXSize(prog)
        buf = bytearray(sz)
        nvrtc.nvrtcGetPTX(prog, buf)
    return bytes(buf), None


def _unwrap(v):
    return v[0] if isinstance(v, tuple) else v


fatbin_path = sorted(glob.glob("/tmp/mathdx_fb_*/potrf_fatbin.lto"))[-1]
fatbin_b = open(fatbin_path, "rb").read()
solver_lto_b = open("/tmp/qd_potrf35.lto", "rb").read()
print(f"[in] fatbin={len(fatbin_b)}B solver_lto={len(solver_lto_b)}B", flush=True)

wrapper_ptx, e1 = nvrtc_wrapper(False)
wrapper_ltoir, e2 = nvrtc_wrapper(True)
assert wrapper_ptx and wrapper_ltoir, f"wrapper nvrtc fail: {e1} {e2}"
print("[in] wrapper PTX + LTOIR ready", flush=True)


def link(inputs, opts):
    hs = njl.create(len(opts), tuple(opts))
    for name, data, ty in inputs:
        r = njl.add_data(hs, ty, data, len(data), name)
        if isinstance(r, tuple):
            r = r[0]
        # void 函数成功返回 None; 非零 result = 失败
        if r is not None and r != 0:
            log = b""
            try:
                _s = njl.get_error_log_size(hs)
                if isinstance(_s, tuple):
                    _s = _s[1]
                lb = bytearray(_s + 1)
                njl.get_error_log(hs, lb)
                log = bytes(lb)
            except Exception:
                pass
            njl.destroy(hs)
            return None, f"add_data {name} ty={ty} err={r} log={log[:120]}"
    r = njl.complete(hs)
    if isinstance(r, tuple):
        r = r[0]
    if r is not None and r != 0:
        log = b""
        try:
            _s = njl.get_error_log_size(hs)
            if isinstance(_s, tuple):
                _s = _s[1]
            lb = bytearray(_s + 1)
            njl.get_error_log(hs, lb)
            log = bytes(lb)
        except Exception:
            pass
        njl.destroy(hs)
        return None, f"complete err={r} log={log[:200]}"
    gn = njl.get_linked_cubin_size(hs)
    if isinstance(gn, tuple):
        gn = gn[1]
    buf = bytearray(gn)
    njl.get_linked_cubin(hs, buf)
    njl.destroy(hs)
    return bytes(buf), None


CASES = [
    ("A wrapperPTX+solverLTOIR -dlto", [("wrapper.ptx", wrapper_ptx, njl.InputType.PTX), ("solver.lto", solver_lto_b, njl.InputType.LTOIR)], [b"-dlto", b"-arch=sm_86"]),
    ("B wrapperLTOIR+solverLTOIR -dlto", [("wrapper.ltoir", wrapper_ltoir, njl.InputType.LTOIR), ("solver.lto", solver_lto_b, njl.InputType.LTOIR)], [b"-dlto", b"-arch=sm_86"]),
    ("C wrapperLTOIR+solverLTOIR+fatbinFATBIN -dlto", [("wrapper.ltoir", wrapper_ltoir, njl.InputType.LTOIR), ("solver.lto", solver_lto_b, njl.InputType.LTOIR), ("solver.fatbin", fatbin_b, njl.InputType.FATBIN)], [b"-dlto", b"-arch=sm_86"]),
    ("D wrapperPTX+solverLTOIR+fatbinFATBIN -dlto", [("wrapper.ptx", wrapper_ptx, njl.InputType.PTX), ("solver.lto", solver_lto_b, njl.InputType.LTOIR), ("solver.fatbin", fatbin_b, njl.InputType.FATBIN)], [b"-dlto", b"-arch=sm_86"]),
    ("E wrapperPTX+fatbinFATBIN nonLTO", [("wrapper.ptx", wrapper_ptx, njl.InputType.PTX), ("solver.fatbin", fatbin_b, njl.InputType.FATBIN)], []),
]

winners = []
for name, inputs, opts in CASES:
    try:
        cubin, err = link(inputs, opts)
    except Exception as e:
        cubin, err = None, f"EXC {type(e).__name__}: {str(e)[:100]}"
    if cubin is None:
        print(f"[{name}] LINK-FAIL: {err}", flush=True)
        continue
    err, mod = cudrv.cuModuleLoadData(cubin)
    if isinstance(err, tuple):
        err = err[0]
    if err != 0:
        print(f"[{name}] LOAD-FAIL err={err}", flush=True)
        continue
    r, kf = cudrv.cuModuleGetFunction(mod, ENTRY.encode())
    if isinstance(r, tuple):
        r = r[0]
    if r != 0 or kf is None:
        print(f"[{name}] NO-ENTRY (GetFunction {r})", flush=True)
        continue
    print(f"[{name}] ENTRY FOUND handle={int(kf):#x} → WINNER", flush=True)
    winners.append((name, mod, int(kf)))

print(f"MATRIX DONE: winners={len(winners)}", flush=True)
for name, mod, kf in winners:
    print(f"  WINNER: {name} kf={kf:#x}", flush=True)

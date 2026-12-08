"""k_mathdx_fatbin.py — D-B1 加载路径判定: wp_cuda_compile_solver 产物解剖.

产出 potrf@BS 的 _fatbin.lto + .lto 到 /tmp/mathdx_fb/, cuobjdump 解剖:
fatbin 内有无 PTX entry / ELF .text FUNC → 决定直载 PTX 或 wrapper 路线.
"""
import os
import sys
import tempfile

import numpy as np
import warp  # noqa: F401
import warp._src.build as wbuild

warp.init()
core = warp._src.context.runtime.core
dev = warp.get_cuda_device(0)
arch = wbuild._get_mathdx_arch(dev.arch)
BS = int(sys.argv[1]) if len(sys.argv) > 1 else 35
FUNC_POTRF = 2
FILL_UPPER = 0
PREC_F32 = 5
THREADS = 128

tf = tempfile.mkdtemp(prefix="mathdx_fb_")
sym = f"potrf_{BS}_{BS}_1_{arch}_{THREADS}_0_0_{PREC_F32}_x_x_{FILL_UPPER}".encode()
fat = os.path.join(tf, "potrf_fatbin.lto")
lto = os.path.join(tf, "potrf.lto")
ok = core.wp_cuda_compile_solver(
    fat.encode(), lto.encode(), sym, 0, None, None,
    arch, BS, BS, 1, FUNC_POTRF, -1, -1, PREC_F32, 0, 0, FILL_UPPER, THREADS,
)
assert ok, "compile failed"
print(f"[fb] dir={tf}", flush=True)
print(f"[fb] sym={sym.decode()}", flush=True)

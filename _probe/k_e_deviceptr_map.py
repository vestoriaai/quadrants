"""k_e_deviceptr_map.py — 缺陷E 差分探针: 孪生/scratch 设备指针 × [cap-br] args 对齐.

在 probe_fg_twinprobe 基础上打印 euler 五件套孪生 + euler_qacc scratch 的
设备指针(prog.get_ndarray_data_ptr_as_int)与 id(), 与 QD_CAPTURE_BACKTRACE
的 [cap-br] p28/f4/fast 行的 args 值对齐 → 定位 qacc 拷贝对走哪个柄/scratch,
以及它与其他拷贝的 scratch 共享关系.
"""
import os, sys

os.environ.update(QD_ARCH="cuda", QD_WS_REUSE="1", QD_PIPELINE_CACHE="1",
                  QD_PLAN_AD="0", QD_STEP_GRAPH="0",
                  QD_BPTT_ROLLIFT="0", QD_FWD_GRAPH="1",
                  QD_FWD_GRAPH_DEBUG="0",
                  QD_LAUNCHER_PERSISTENT_SCRATCH="1",
                  PYTHONPATH="/home/qwe/src/test_mj/repos/mujoqo")
import numpy as np
import quadrants as qd
qd.init(arch=qd.cuda, opt_level=0, cfg_optimization=False,
        advanced_optimization=False, ad_stack_experimental_enabled=True,
        ad_stack_size=256, num_compile_threads=1)
from mujoco_qd._src.bptt_test import _BpttCase, HumanoidXmlPath
from mujoco_qd._src import ad_step_bridge as _bridge
from quadrants.lang import impl

case = _BpttCase(64, HumanoidXmlPath)
T = 1
prog = impl.get_runtime().prog


def dptr(a):
    try:
        return hex(prog.get_ndarray_data_ptr_as_int(a.arr))
    except Exception as e:
        return f"ERR{type(e).__name__}:{str(e)[:40]}"


def _stat(name, v):
    try:
        a = np.abs(v.to_numpy().astype(np.float64))
        print(f"    {name}: max={a.max():.4e} nnz={(a>0).sum()}/{a.size} dev={dptr(v)} id={id(v):#x}", flush=True)
    except Exception as e:
        print(f"    {name}: ERR {type(e).__name__} {str(e)[:60]}", flush=True)


case.fused_backward(T)  # warm

qd_ = case.qd
case.reset(case.S0)
case._set_target(case.S0)
case.L.fill(0.0)
with qd_.ad.Tape(loss=case.L) as tape:
    ok = _bridge.cycle_forward(case.m, case.d, case.mjw.step, T, tape)
    case.loss_terminal(case.d.qvel, case.tgt, case.L)
    print(f"[in-tape] cycle_forward={ok}", flush=True)
    br = _bridge._SESSIONS.get((id(case.m), id(case.d)))
    if br and getattr(br, "_dry_eulers", None):
        # T-instance 协议(L1): _dry_eulers = [euler 五件套 dict × T]
        for k_step, e_dict in enumerate(br._dry_eulers):
            if not e_dict:
                continue
            print(f"  [in-tape] DRY euler twins[step {k_step}]:", flush=True)
            for k, v in e_dict.items():
                _stat(f"euler{T and '.' or ''}{k}[{k_step}]", v)
        qacc_scr = None
        for k, entry in getattr(case.d, "_qd_scratch", {}).items():
            if "euler_qacc" in k:
                qacc_scr = entry[0]
        if qacc_scr is not None:
            _stat("scratch.euler_qacc(device)", qacc_scr)
    else:
        print(f"  [in-tape] no session/dry_euler (br={br})", flush=True)
g = (case.d.ctrl.grad.to_numpy().copy(), case.d.qvel.grad.to_numpy().copy(),
     case.m.body_mass.grad.to_numpy().copy())
print(f"[after] |g|max={np.abs(g[0].astype(np.float64)).max():.3e}", flush=True)

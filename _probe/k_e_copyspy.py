"""k_e_copyspy.py — 缺陷E 拷贝核 spy: ndarray_to_ndarray 全调用记录(相位+设备指针).

monkeypatch quadrants._kernels.ndarray_to_ndarray, 记录每次调用的
(dst_ptr, src_ptr, 相位), 相位判据: prog.capture_depth()>0 = CAPTURE;
runtime.target_tape 挂载且 depth==0 = DRY; 其余 = EAGER.
对照 [cap-br] p28 行验证 qacc 对(dst=0x...bc00, src=0x...282800)的发射去向.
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
import quadrants._kernels as _qk

prog = impl.get_runtime().prog
_rt_holder = [impl.get_runtime()]
_n = [0]


def dptr(a):
    try:
        return hex(prog.get_ndarray_data_ptr_as_int(a.arr))
    except Exception as e:
        return f"ERR:{str(e)[:30]}"


_orig = _qk.ndarray_to_ndarray


def _spy(dst, src):
    _n[0] += 1
    rt = impl.get_runtime()
    depth = prog.capture_depth() if hasattr(prog, "capture_depth") else -1
    try:
        depth = prog.capture_active() if depth == -1 else depth
    except Exception:
        pass
    tape_on = getattr(rt, "target_tape", None) is not None
    grepl = bool(getattr(rt, "grad_replaced", False))
    if depth:
        tag = "CAPTURE"
    elif tape_on or grepl:
        tag = "DRY"
    else:
        tag = "EAGER"
    print(f"[spy {_n[0]:3d}] {tag:7s} dst={dptr(dst)} src={dptr(src)} "
          f"kernel_id={id(_orig):#x}", flush=True)
    return _orig(dst, src)


_qk.ndarray_to_ndarray = _spy

case = _BpttCase(64, HumanoidXmlPath)
T = 1

case.fused_backward(T)  # warm

qd_ = case.qd
case.reset(case.S0)
case._set_target(case.S0)
case.L.fill(0.0)
print("[phase] capture cycle start", flush=True)
with qd_.ad.Tape(loss=case.L) as tape:
    ok = _bridge.cycle_forward(case.m, case.d, case.mjw.step, T, tape)
    case.loss_terminal(case.d.qvel, case.tgt, case.L)
g = case.d.ctrl.grad.to_numpy().copy()
print(f"[after] |g|max={np.abs(g.astype(np.float64)).max():.3e}", flush=True)

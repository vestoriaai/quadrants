"""k_eq_repro.py — 缺陷: equality AD 反向核 CUDA 首编静默 abort 最小复现.

T 线 TestSkipEmptyEquality 口径最小化: weld_3d(nw=2) 一臂一次融合 2 步
tape cycle + tape.grad() = 反向核首编 → 静默 abort(无 [E] 行)。
gdb -batch 下运行拿原生 abort 栈。
"""
import os

os.environ.update(QD_ARCH="cpu", QD_WS_REUSE="1", QD_PIPELINE_CACHE="1",
                  QD_PLAN_AD="0", QD_STEP_GRAPH="0",
                  QD_BPTT_ROLLIFT="0", QD_LAUNCHER_PERSISTENT_SCRATCH="1",
                  QD_SKIP_CUDA_EQUALITY_SKIP="0",
                  PYTHONPATH="/home/qwe/src/test_mj/repos/mujoqo")
import faulthandler

faulthandler.enable()
import numpy as np
import quadrants as qd
qd.init(arch=qd.cpu,  opt_level=0, cfg_optimization=False,
        advanced_optimization=False, ad_stack_experimental_enabled=True,
        ad_stack_size=256, num_compile_threads=1)
from mujoco_qd._src.bptt_test import _BpttCase, WeldXmlPath  # noqa: E402

case = _BpttCase(nworld=2, xml_path=WeldXmlPath)
print(f"[repro] neq_wld={case.m.neq_wld}", flush=True)

case.reset()
case._set_target(case.S0)
case.L.fill(0.0)
with case.qd.ad.Tape(loss=case.L) as tape:
    tape.eval_on_exit = False
    for _ in range(2):
        case.mjw.step(case.m, case.d)
    case.loss_terminal(case.d.qvel, case.tgt, case.L)
    qd.sync()
print("[repro] forward done, entering tape.grad() (reverse compile)", flush=True)
tape.grad()
qd.sync()
g = case.d.ctrl.grad.to_numpy()
print(f"[repro] SURVIVED: |g|max={np.abs(g).max():.3e}", flush=True)

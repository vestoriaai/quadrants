# foldfix production stress: 无 debug, 同进程长循环 grad_cycle(录制→重放→再重放),
# 每 N cycle 报一次状态; 进程级 flaky 窗口最大化.
import os, sys
os.environ.setdefault("QD_WS_REUSE", "1")
os.environ["QD_PLAN_CONTACT_RELEASE"] = "1"
assert "QD_LOGIC_FOLD" in os.environ
import numpy as np
import quadrants as qd
qd.init(arch=qd.cpu, cfg_optimization=False, advanced_optimization=False, opt_level=0,
        ad_stack_experimental_enabled=True, ad_stack_size=256, num_compile_threads=1)
sys.path.insert(0, "/Users/mini0/Code/mujoqo")
sys.path.insert(0, "/Users/mini0/Code/mujoqo/mujoco_qd/_src")
import mujoco_qd as mjw  # noqa: E402
import plan_ad_reverse_test as T  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
rv = T._Runner(8, 2, contact=True)
s_air = {"qpos": rv.S0["qpos"].copy(), "qvel": rv.S0["qvel"].copy(), "ctrl": rv.S0["ctrl"].copy()}
s_air["qpos"][:, 2] += 0.5
rv.S0 = s_air
os.environ["QD_PLAN_AD"] = "0"; os.environ["QD_PLAN_AD_REV"] = "0"
rv.reset(s_air); ref = rv.grad_cycle()
rv.reset(s_air); assert rv.grad_cycle()[0] == ref[0]
os.environ["QD_PLAN_AD_REV"] = "1"
import time
t0 = time.time()
bad = 0
for c in range(N):
    rv.reset(s_air)
    try:
        got = rv.grad_cycle()
        if c >= 4 and got[0] != ref[0]:
            bad += 1
            print(f"cycle {c}: MISMATCH {got[0]} vs {ref[0]}", flush=True)
    except Exception as e:
        print(f"cycle {c}: EXC {str(e)[-120:]}", flush=True)
    if c % 25 == 0:
        print(f"cycle {c} ok t={time.time()-t0:.0f}s bad={bad}", flush=True)
print(f"STRESS DONE cycles={N} bad={bad} t={time.time()-t0:.0f}s")

# foldfix OOB census: debug 模式跑全场景, 逐 cycle 捕获 OOB 断言并继续, 输出双臂全部 OOB 位点.
import os, sys, traceback

os.environ.setdefault("QD_WS_REUSE", "1")
os.environ["QD_PLAN_CONTACT_RELEASE"] = "1"
assert "QD_LOGIC_FOLD" in os.environ

import quadrants as qd
qd.init(arch=qd.cpu, cfg_optimization=False, advanced_optimization=False, opt_level=0,
        ad_stack_experimental_enabled=True, ad_stack_size=256, num_compile_threads=1,
        offline_cache=False, debug=True)
sys.path.insert(0, "/Users/mini0/Code/mujoqo")
sys.path.insert(0, "/Users/mini0/Code/mujoqo/mujoco_qd/_src")
import mujoco_qd as mjw  # noqa: E402
import plan_ad_reverse_test as T  # noqa: E402

def cycle(rv, tag):
    try:
        rv.reset()
        out = rv.grad_cycle()
        print(f"[{tag}] cycle ok", flush=True)
        return out
    except Exception as e:
        msg = str(e)[:2600]
        print(f"[{tag}] EXC: {msg}", flush=True)
        return None

rv = T._Runner(8, 2, contact=True)
s_air = {"qpos": rv.S0["qpos"].copy(), "qvel": rv.S0["qvel"].copy(), "ctrl": rv.S0["ctrl"].copy()}
s_air["qpos"][:, 2] += 0.5
rv.S0 = s_air
os.environ["QD_PLAN_AD"] = "0"; os.environ["QD_PLAN_AD_REV"] = "0"
ref = cycle(rv, "eager1"); ref2 = cycle(rv, "eager2")
os.environ["QD_PLAN_AD_REV"] = "1"
for c in range(8):
    cycle(rv, f"rev{c}")

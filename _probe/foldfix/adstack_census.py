# foldfix adstack 生产态 census: debug=False + QD_ADSTACK_CHECK=1(生产代码路径推越界检查),
# 只捕捉 adstack overflow(无 bounds-check 噪声/无软 OOB 级联).
import os, sys
os.environ.setdefault("QD_WS_REUSE", "1")
os.environ["QD_PLAN_CONTACT_RELEASE"] = "1"
os.environ["QD_ADSTACK_CHECK"] = "1"
assert "QD_LOGIC_FOLD" in os.environ
import quadrants as qd
qd.init(arch=qd.cpu, cfg_optimization=False, advanced_optimization=False, opt_level=0,
        ad_stack_experimental_enabled=True, ad_stack_size=256, num_compile_threads=1)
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
        s = str(e)
        line = s[:3000]
        print(f"[{tag}] EXC: {line}", flush=True)
        return None

rv = T._Runner(8, 2, contact=True)
s_air = {"qpos": rv.S0["qpos"].copy(), "qvel": rv.S0["qvel"].copy(), "ctrl": rv.S0["ctrl"].copy()}
s_air["qpos"][:, 2] += 0.5
rv.S0 = s_air
os.environ["QD_PLAN_AD"] = "0"; os.environ["QD_PLAN_AD_REV"] = "0"
ref = cycle(rv, "eager1"); cycle(rv, "eager2")
os.environ["QD_PLAN_AD_REV"] = "1"
for c in range(8):
    cycle(rv, f"rev{c}")

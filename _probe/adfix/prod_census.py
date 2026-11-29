# adfix production-form census (§一百二十二, gate a instrument): debug=False, NO QD_ADSTACK_CHECK,
# QD_ADSTACK_GUARD at its default (ON). The guard's cold-path signal (stack_push_guard_overflow) makes this the
# faithful RELEASE-form overflow detector - unlike QD_ADSTACK_CHECK, which mirrors the debug build's heap-header
# counting (a different, noisier semantics on lazy-float stacks). Zero exceptions here = production release form
# genuinely never exceeds any stack's capacity on this scenario.
# Usage: cd /Users/mini0/Code/mujoqo && QD_LOGIC_FOLD=0 \
#   _port.venv-vecsel/bin/python /Users/mini0/Code/quadrants/_probe/adfix/prod_census.py [size] [cycles]
import os
import sys

SIZE = int(sys.argv[1]) if len(sys.argv) > 1 else 256
NCYC = int(sys.argv[2]) if len(sys.argv) > 2 else 8
os.environ.setdefault("QD_WS_REUSE", "1")
os.environ["QD_PLAN_CONTACT_RELEASE"] = "1"
os.environ.pop("QD_ADSTACK_CHECK", None)  # production form - no probe routing
os.environ["QD_LOG_LEVEL"] = "error"
assert "QD_LOGIC_FOLD" in os.environ

import quadrants as qd  # noqa: E402

qd.init(arch=qd.cpu, cfg_optimization=False, advanced_optimization=False, opt_level=0,
        ad_stack_experimental_enabled=True, ad_stack_size=SIZE, num_compile_threads=1)

sys.path.insert(0, "/Users/mini0/Code/mujoqo")
sys.path.insert(0, "/Users/mini0/Code/mujoqo/mujoco_qd/_src")
import plan_ad_reverse_test as T  # noqa: E402


def cycle(rv, tag):
    try:
        rv.reset()
        rv.grad_cycle()
        print(f"[{tag}] cycle ok", flush=True)
    except Exception as e:
        print(f"[{tag}] EXC FULL:\n{e}\n[{tag}] ===END EXC===", flush=True)


rv = T._Runner(8, 2, contact=True)
s_air = {"qpos": rv.S0["qpos"].copy(), "qvel": rv.S0["qvel"].copy(), "ctrl": rv.S0["ctrl"].copy()}
s_air["qpos"][:, 2] += 0.5
rv.S0 = s_air
os.environ["QD_PLAN_AD"] = "0"; os.environ["QD_PLAN_AD_REV"] = "0"
ref = cycle(rv, "eager1"); cycle(rv, "eager2")
os.environ["QD_PLAN_AD_REV"] = "1"
for c in range(NCYC):
    cycle(rv, f"rev{c}")
print("PROD CENSUS DONE")

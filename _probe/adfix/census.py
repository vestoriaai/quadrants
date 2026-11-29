# adfix census (§一百二十二 engine knife): production-form (debug=False) adstack overflow census
# with FULL diagnostic output. Runs the mujoqo contact-release (nefc==0) reverse-plan scenario
# through QD_ADSTACK_CHECK=1 in both sizing modes (fixed 256 / adaptive 0) and prints the
# complete overflow diagnosis (identity block + sync sizer rerun required-vs-allocated + cause).
# Usage: cd /Users/mini0/Code/mujoqo && QD_LOGIC_FOLD=0 \
#   _port.venv-vecsel/bin/python /Users/mini0/Code/quadrants/_probe/adfix/census.py [fixed|adaptive|both]
import os
import sys

MODE = sys.argv[1] if len(sys.argv) > 1 else "both"
os.environ.setdefault("QD_WS_REUSE", "1")
os.environ["QD_PLAN_CONTACT_RELEASE"] = "1"
os.environ["QD_ADSTACK_CHECK"] = "1"
assert "QD_LOGIC_FOLD" in os.environ

import quadrants as qd

sys.path.insert(0, "/Users/mini0/Code/mujoqo")
sys.path.insert(0, "/Users/mini0/Code/mujoqo/mujoco_qd/_src")


def run_arm(tag, ad_stack_size):
    qd.init(arch=qd.cpu, cfg_optimization=False, advanced_optimization=False, opt_level=0,
            ad_stack_experimental_enabled=True, ad_stack_size=ad_stack_size, num_compile_threads=1,
            offline_cache=False)
    import plan_ad_reverse_test as T  # noqa: F401  (import inside arm: qd.init resets state)

    def cycle(rv, tag2):
        try:
            rv.reset()
            rv.grad_cycle()
            print(f"[{tag}/{tag2}] cycle ok", flush=True)
        except Exception as e:
            print(f"[{tag}/{tag2}] EXC FULL:\n{e}\n[{tag}/{tag2}] ===END EXC===", flush=True)

    rv = T._Runner(8, 2, contact=True)
    s_air = {"qpos": rv.S0["qpos"].copy(), "qvel": rv.S0["qvel"].copy(), "ctrl": rv.S0["ctrl"].copy()}
    s_air["qpos"][:, 2] += 0.5
    rv.S0 = s_air
    os.environ["QD_PLAN_AD"] = "0"; os.environ["QD_PLAN_AD_REV"] = "0"
    cycle(rv, "eager1"); cycle(rv, "eager2")
    os.environ["QD_PLAN_AD_REV"] = "1"
    for c in range(8):
        cycle(rv, f"rev{c}")


if MODE in ("fixed", "both"):
    run_arm("fixed256", 256)
if MODE in ("adaptive", "both"):
    run_arm("adaptive0", 0)
print("CENSUS DONE")

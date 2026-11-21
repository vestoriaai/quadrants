# sizer2 cold-compile probe (§一百二十三 gate c): time the compile-dominated phase of the
# contact-release scenario in a fresh process (offline_cache=False, num_compile_threads=1 so
# nothing overlaps): 2 eager grad cycles (compile all forward+reverse kernels) + 4 reverse-plan
# cycles. Prints [COMPILE_TIME] seconds for scripted A/B aggregation.
# Usage: cd /Users/mini0/Code/mujoqo && _port.venv-vecsel/bin/python <this> [ad_stack_size]
import os
import sys
import time

os.environ.setdefault("QD_WS_REUSE", "1")
os.environ["QD_PLAN_CONTACT_RELEASE"] = "1"

STACK = int(sys.argv[1]) if len(sys.argv) > 1 else 256

import quadrants as qd

t0 = time.perf_counter()
qd.init(arch=qd.cpu, cfg_optimization=False, advanced_optimization=False, opt_level=0,
        ad_stack_experimental_enabled=True, ad_stack_size=STACK, num_compile_threads=1,
        offline_cache=False)

sys.path.insert(0, "/Users/mini0/Code/mujoqo")
sys.path.insert(0, "/Users/mini0/Code/mujoqo/mujoco_qd/_src")
import plan_ad_reverse_test as T  # noqa: E402

rv = T._Runner(8, 2, contact=True)
s_air = {"qpos": rv.S0["qpos"].copy(), "qvel": rv.S0["qvel"].copy(), "ctrl": rv.S0["ctrl"].copy()}
s_air["qpos"][:, 2] += 0.5
rv.S0 = s_air
os.environ["QD_PLAN_AD"] = "0"; os.environ["QD_PLAN_AD_REV"] = "0"


def cycle():
  # The GUARD surfaces the overflow at the next Python entry, which lands inside one of these
  # calls on the unfixed (492ed33f3) wheel. Swallow it so both arms execute the identical
  # compile schedule (2 eager + 4 reverse-plan cycles, each compiling its kernels) and the
  # measured span stays compile-dominated and comparable.
  try:
    rv.reset(s_air)
    rv.grad_cycle()
  except Exception as e:  # noqa: BLE001
    print(f"[COMPILE_TIME_NOTE] cycle raised: {type(e).__name__}")


cycle()
cycle()
os.environ["QD_PLAN_AD_REV"] = "1"
for _ in range(4):
  cycle()
elapsed = time.perf_counter() - t0
print(f"[COMPILE_TIME] {elapsed:.2f}s stack={STACK}")

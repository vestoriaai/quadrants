# adfix wall A/B inner (§一百二十二, gate d): one process = one arm. Runs the contact-release
# reverse-plan scenario in production form (debug=False, no QD_ADSTACK_CHECK), warms 3 cycles then
# times NCYC grad cycles end-to-end. Prints one result line for the driver to aggregate:
#   WALL_RESULT arm=<on|off> warm_s=<...> cyc_s=<...> n=<NCYC>
# The driver (wall_ab.sh) alternates arms 16x2 to cancel machine drift.
import os
import sys
import time

ARM = os.environ.get("ADFIX_ARM", "on")
NCYC = int(os.environ.get("ADFIX_NCYC", "20"))
TT = int(os.environ.get("ADFIX_T", "10"))
if ARM == "off":
    os.environ["QD_ADSTACK_GUARD"] = "0"
os.environ.setdefault("QD_WS_REUSE", "1")
os.environ["QD_PLAN_CONTACT_RELEASE"] = "1"
os.environ["QD_LOG_LEVEL"] = "error"

import quadrants as qd  # noqa: E402

qd.init(arch=qd.cpu, cfg_optimization=False, advanced_optimization=False, opt_level=0,
        ad_stack_experimental_enabled=True, ad_stack_size=256, num_compile_threads=1)

sys.path.insert(0, "/Users/mini0/Code/mujoqo")
sys.path.insert(0, "/Users/mini0/Code/mujoqo/mujoco_qd/_src")
import plan_ad_reverse_test as T  # noqa: E402

rv = T._Runner(8, TT, contact=False)
s_air = {"qpos": rv.S0["qpos"].copy(), "qvel": rv.S0["qvel"].copy(), "ctrl": rv.S0["ctrl"].copy()}
s_air["qpos"][:, 2] += 0.5
rv.S0 = s_air
os.environ["QD_PLAN_AD"] = "0"; os.environ["QD_PLAN_AD_REV"] = "0"
rv.reset(); rv.grad_cycle()
os.environ["QD_PLAN_AD_REV"] = "1"
for _ in range(3):
    rv.reset(); rv.grad_cycle()
t0 = time.perf_counter()
for _ in range(NCYC):
    rv.reset(); rv.grad_cycle()
t1 = time.perf_counter()
print(f"WALL_RESULT arm={ARM} cyc_s={t1 - t0:.4f} n={NCYC}", flush=True)

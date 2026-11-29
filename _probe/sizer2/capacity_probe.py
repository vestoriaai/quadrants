# sizer2 capacity probe (§一百二十三 机理b 治本第二刀): run the contact-release (nefc==0)
# scenario under the TEST config (ad_stack_size=256 fixed) and report, for the overflowing
# broadphase reverse_grad task, the per-stack capacities the launcher actually publishes.
# QD_DEBUG_ADSTACK=1 makes metadata_publish print [adstack_heap] stride lines; additionally
# this probe asserts the GUARD stays silent (no QuadrantsAssertionError) across the replay
# cycles — the XPASS evidence for the 4 contact xfail tests.
#
# Usage: cd /Users/mini0/Code/mujoqo && QD_DEBUG_ADSTACK=1 \
#   _port.venv-vecsel/bin/python /Users/mini0/Code/quadrants/wt-sizer2/_probe/sizer2/capacity_probe.py
import os
import re
import sys

os.environ.setdefault("QD_WS_REUSE", "1")
os.environ["QD_PLAN_CONTACT_RELEASE"] = "1"
os.environ.setdefault("QD_DEBUG_ADSTACK", "1")

import quadrants as qd

qd.init(arch=qd.cpu, cfg_optimization=False, advanced_optimization=False, opt_level=0,
        ad_stack_experimental_enabled=True, ad_stack_size=256, num_compile_threads=1,
        offline_cache=False)

sys.path.insert(0, "/Users/mini0/Code/mujoqo")
sys.path.insert(0, "/Users/mini0/Code/mujoqo/mujoco_qd/_src")
import plan_ad_reverse_test as T  # noqa: E402

rv = T._Runner(8, 2, contact=True)
s_air = {"qpos": rv.S0["qpos"].copy(), "qvel": rv.S0["qvel"].copy(), "ctrl": rv.S0["ctrl"].copy()}
s_air["qpos"][:, 2] += 0.5
rv.S0 = s_air
os.environ["QD_PLAN_AD"] = "0"; os.environ["QD_PLAN_AD_REV"] = "0"
rv.reset(s_air); rv.grad_cycle()
rv.reset(s_air); rv.grad_cycle()
os.environ["QD_PLAN_AD_REV"] = "1"
for _ in range(4):
  rv.reset(s_air); rv.grad_cycle()
print("CAPACITY PROBE DONE — no adstack overflow raised across replay cycles")

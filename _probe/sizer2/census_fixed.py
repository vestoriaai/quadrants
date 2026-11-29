# sizer2 per-stack capacity census (§一百二十三 机理b): run the contact-release scenario under
# the TEST config (ad_stack_size=256) with QD_ADSTACK_CHECK=1 and capture the checker's
# per-stack allocated/required census for the broadphase reverse_grad task — the direct
# "capacity auto-raised to real need" evidence (allocated == required, allocated > 256 for the
# arg-bounded counter stashes).
#
# Usage: cd /Users/mini0/Code/mujoqo && QD_ADSTACK_CHECK=1 \
#   _port.venv-vecsel/bin/python /Users/mini0/Code/quadrants/wt-sizer2/_probe/sizer2/census_fixed.py
import os
import sys

os.environ.setdefault("QD_WS_REUSE", "1")
os.environ["QD_PLAN_CONTACT_RELEASE"] = "1"
os.environ["QD_ADSTACK_CHECK"] = "1"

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
print("CENSUS-FIXED DONE — checker did not raise")

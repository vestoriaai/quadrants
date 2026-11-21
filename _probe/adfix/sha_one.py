# adfix SHA cross arm (§一百二十二, gate b): one process = one arm (QD_ADSTACK_GUARD on/off).
# Production form (debug=False, no QD_ADSTACK_CHECK), fixed ad_stack_size=256. Runs the
# contact-release reverse-plan record+replay scenario and prints the three-grad SHA tuple for
# cross-process bitwise comparison:
#   SHA_RESULT arm=<on|off> eager=<sha> replay=<sha>
# The eager reference is computed in the SAME process (REV=0) so arm-independence of both the
# eager path and the reverse replay is checked in one shot.
import os
import sys

ARM = os.environ.get("ADFIX_ARM", "on")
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

rv = T._Runner(8, 2, contact=True)
s_air = {"qpos": rv.S0["qpos"].copy(), "qvel": rv.S0["qvel"].copy(), "ctrl": rv.S0["ctrl"].copy()}
s_air["qpos"][:, 2] += 0.5
rv.S0 = s_air
os.environ["QD_PLAN_AD"] = "0"; os.environ["QD_PLAN_AD_REV"] = "0"
rv.reset(); ref = rv.grad_cycle()
rv.reset(); assert rv.grad_cycle()[0] == ref[0], "eager 参照不稳"
os.environ["QD_PLAN_AD_REV"] = "1"
for _ in range(4):  # warm -> lifecycle warm -> record x2
    rv.reset(); rv.grad_cycle()
ent = rv.rev_entry()
assert ent is not None, "未产生 ad_reverse plan"
rv.reset(); got = rv.grad_cycle()  # replay
rv.assert_bitwise(got, ref, "GUARD arm replay")
rv.reset(); got2 = rv.grad_cycle()  # replay again
rv.assert_bitwise(got2, ref, "GUARD arm replay 2")
print(f"SHA_RESULT arm={ARM} eager={ref[0]} replay_bitwise=OK", flush=True)

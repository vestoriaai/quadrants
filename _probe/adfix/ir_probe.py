# adfix IR probe (§一百二十二 engine knife): dump the reverse-grad kernel IR of the
# contact-release (nefc==0) scenario and print the adstack-relevant skeleton per kernel:
#   - OffloadedStmt task types + dynamic end shapes (what trip info exists for phase 2)
#   - AdStackAllocaStmt max_size (post-analyzer) per task
#   - push/pop census per task (count of AdStackPushStmt / AdStackPopStmt directly in the
#     task body vs nested inside RangeForStmts)
# Writes the full IR dump via qd.cfg.debug_dump_path (QD_DUMP_IR=1) and a greppable summary
# to stdout. Usage: cd /Users/mini0/Code/mujoqo && QD_LOGIC_FOLD=0 DUMP_DIR=/tmp/adfix_ir \
#   _port.venv-vecsel/bin/python /Users/mini0/Code/quadrants/_probe/adfix/ir_probe.py
import os
import sys

os.environ.setdefault("QD_WS_REUSE", "1")
os.environ["QD_PLAN_CONTACT_RELEASE"] = "1"
os.environ["QD_DUMP_IR"] = "1"
assert "QD_LOGIC_FOLD" in os.environ and "DUMP_DIR" in os.environ

import quadrants as qd

DUMP_DIR = os.environ["DUMP_DIR"]
os.makedirs(DUMP_DIR, exist_ok=True)
qd.init(arch=qd.cpu, cfg_optimization=False, advanced_optimization=False, opt_level=0,
        ad_stack_experimental_enabled=True, ad_stack_size=0, num_compile_threads=1,
        offline_cache=False)
qd.cfg.debug_dump_path = DUMP_DIR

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
rv.reset(s_air); rv.grad_cycle()
rv.reset(s_air); rv.grad_cycle()
rv.reset(s_air); rv.grad_cycle()
rv.reset(s_air); rv.grad_cycle()
print("IR PROBE DONE dumps at", DUMP_DIR)

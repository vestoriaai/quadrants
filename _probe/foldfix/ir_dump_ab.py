# foldfix A/B IR dump: contact-release (nefc==0) 反向 plan 场景全 kernel IR 双臂 dump.
# 用法: QD_LOGIC_FOLD=0/1 DUMP_DIR=/tmp/... python ir_dump_ab.py
# 场景 = plan_ad_reverse_test.test_contact_release_zero_nefc_reverse_bitwise 前半(录制+重放).
import os
import sys

os.environ.setdefault("QD_WS_REUSE", "1")
os.environ["QD_DUMP_IR"] = "1"
os.environ["QD_PLAN_CONTACT_RELEASE"] = "1"
assert "QD_LOGIC_FOLD" in os.environ and "DUMP_DIR" in os.environ

import numpy as np
import quadrants as qd

DUMP_DIR = os.environ["DUMP_DIR"]
qd.init(
    arch=qd.cpu,
    cfg_optimization=False,
    advanced_optimization=False,
    opt_level=0,
    ad_stack_experimental_enabled=True,
    ad_stack_size=256,
    num_compile_threads=1,
    offline_cache=False,
)
qd.cfg.debug_dump_path = DUMP_DIR

sys.path.insert(0, "/Users/mini0/Code/mujoqo")
sys.path.insert(0, "/Users/mini0/Code/mujoqo/mujoco_qd/_src")
import mujoco_qd as mjw  # noqa: E402
import plan_ad_reverse_test as T  # noqa: E402

NW = 8
rv = T._Runner(NW, 2, contact=True)
s_air = {"qpos": rv.S0["qpos"].copy(), "qvel": rv.S0["qvel"].copy(),
         "ctrl": rv.S0["ctrl"].copy()}
s_air["qpos"][:, 2] += 0.5
rv.S0 = s_air
os.environ["QD_PLAN_AD"] = "0"
os.environ["QD_PLAN_AD_REV"] = "0"
rv.reset(s_air); ref = rv.grad_cycle()
rv.reset(s_air); assert rv.grad_cycle()[0] == ref[0], "eager 参照不稳"
os.environ["QD_PLAN_AD_REV"] = "1"
rv.reset(s_air); rv.grad_cycle()  # c1 warm
rv.reset(s_air); rv.grad_cycle()  # c2 lifecycle warm
rv.reset(s_air); rv.grad_cycle()  # c3 录制 1
rv.reset(s_air); rv.grad_cycle()  # c4 录制 2
ent = rv.rev_entry()
assert ent is not None, "未产生 ad_reverse plan"
rv.reset(s_air); got = rv.grad_cycle()  # c5 重放
rv.assert_bitwise(got, ref, "悬空反向重放(探针)")
rv.reset(s_air); got2 = rv.grad_cycle()  # c6 重放再确认
rv.assert_bitwise(got2, ref, "悬空反向重放再确认(探针)")
print("PROBE OK dumps at", DUMP_DIR)

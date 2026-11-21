# foldfix debug-mode A/B loop: 同 ir_dump_ab 场景但 debug=True(逐访存边界检查),
# OOB 访问会被 quadrants 捕获并报 kernel 名(即使越界幅度小不崩).
# 用法: QD_LOGIC_FOLD=0/1 python debug_oob_hunt.py [cycles]
import os
import sys

os.environ.setdefault("QD_WS_REUSE", "1")
os.environ["QD_PLAN_CONTACT_RELEASE"] = "1"
assert "QD_LOGIC_FOLD" in os.environ

import numpy as np
import quadrants as qd

qd.init(
    arch=qd.cpu,
    cfg_optimization=False,
    advanced_optimization=False,
    opt_level=0,
    ad_stack_experimental_enabled=True,
    ad_stack_size=256,
    num_compile_threads=1,
    offline_cache=False,
    debug=True,
)

sys.path.insert(0, "/Users/mini0/Code/mujoqo")
sys.path.insert(0, "/Users/mini0/Code/mujoqo/mujoco_qd/_src")
import mujoco_qd as mjw  # noqa: E402
import plan_ad_reverse_test as T  # noqa: E402

NCYC = int(sys.argv[1]) if len(sys.argv) > 1 else 6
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
for c in range(NCYC):
    rv.reset(s_air)
    got = rv.grad_cycle()
    tag = ["warm", "warm2", "rec1", "rec2", "replay", "replay2"][c] if c < 6 else f"c{c}"
    try:
        rv.assert_bitwise(got, ref, tag)
        print(f"cycle {c} ({tag}): BITWISE OK", flush=True)
    except AssertionError as e:
        print(f"cycle {c} ({tag}): MISMATCH {e}", flush=True)
print("DEBUG HUNT DONE")

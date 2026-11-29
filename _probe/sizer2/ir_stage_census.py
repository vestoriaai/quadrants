# sizer2 knife probe (§一百二十三 机理b 治本第二刀): reproduce the contact-release
# (nefc==0) overflow scenario under the TEST config (ad_stack_size=256 fixed, opt_level=0,
# num_compile_threads=1) with QD_DUMP_IR=1, then census AdStackPushStmt / AdStackAllocaStmt
# sites per dump stage to locate the per-task transform that multiplies broadphase
# reverse_grad push sites 294 (after_offload) -> 640 (final LLVM).
#
# Usage: cd /Users/mini0/Code/mujoqo && DUMP_DIR=/tmp/sizer2_ir \
#   _port.venv-vecsel/bin/python /Users/mini0/Code/quadrants/wt-sizer2/_probe/sizer2/ir_stage_census.py
import os
import re
import sys

os.environ.setdefault("QD_WS_REUSE", "1")
os.environ["QD_PLAN_CONTACT_RELEASE"] = "1"
os.environ["QD_DUMP_IR"] = "1"
assert "DUMP_DIR" in os.environ

import quadrants as qd

DUMP_DIR = os.environ["DUMP_DIR"]
os.makedirs(DUMP_DIR, exist_ok=True)
# Mirror plan_ad_reverse_test._proto_qd_init (the failing suite's config):
# fixed ad_stack_size=256, opt_level=0, single compile thread.
qd.init(arch=qd.cpu, cfg_optimization=False, advanced_optimization=False, opt_level=0,
        ad_stack_experimental_enabled=True, ad_stack_size=256, num_compile_threads=1,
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

# ---------------- census ----------------
STAGES = ["from_ast", "quadrants1", "before_simplify_I", "after_simplify_I",
          "a3_pre_autodiff", "a4_after_autodiff", "a5_post_autodiff", "a6_out_of_bound",
          "a7_merge_global_ptrs", "a8_flag_access", "a9_simplify2", "after_offload",
          "after_simplify_III"]
PER_TASK = ["01_detect_ro", "02_demote_atomic1", "03_cligv", "04_demote_dsfor",
            "05_cpu_mt", "06_tls", "07_block_local", "08_demote_atomic2",
            "09_remove_range_assumption", "10_remove_loop_unique", "11_lower_access",
            "12_demote_ops", "13_simplify4", "14_scalarize"]

push_re = re.compile(r"^\s*\$?\d+: (?:// )?adstack.*push|stack_push", re.I)
alloc_re = re.compile(r"^\s*\$?\d+: (?:// )?adstack.*alloc|stack_alloc", re.I)


def census(path):
    txt = open(path).read()
    # IR printer emits e.g. "  $123 = ad stack push" / "adstack-alloca"? match on stmt names:
    n_push = len(re.findall(r"ad\s*stack\s*push|adstack_push", txt, re.I))
    n_alloc = len(re.findall(r"ad\s*stack\s*alloc|adstack_alloc|ad\s*stack\s*alloca", txt, re.I))
    n_pop = len(re.findall(r"ad\s*stack\s*pop|adstack_pop", txt, re.I))
    n_top = len(re.findall(r"ad\s*stack\s*load\s*top|adstack_load_top|load\s*top", txt, re.I))
    return n_alloc, n_push, n_pop, n_top


files = sorted(os.listdir(DUMP_DIR))
broad = [f for f in files if "broadphase" in f and f.endswith(".ll")]
print(f"\n== broadphase dumps: {len(broad)} files ==")
rows = []
for f in broad:
    n_alloc, n_push, n_pop, n_top = census(os.path.join(DUMP_DIR, f))
    rows.append((f, n_alloc, n_push, n_pop, n_top))
for f, a, p, pp, t in rows:
    print(f"{f:70s} alloc={a:4d} push={p:4d} pop={pp:4d} loadtop={t:4d}")

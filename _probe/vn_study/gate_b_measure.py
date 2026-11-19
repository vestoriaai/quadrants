# Gate-b: t14 (post-scalarize) IR stmts/bytes, env-off vs env-on.
# Runs the vec3 probe with QD_DUMP_IR per arm (cache cleared per arm — env is
# not in the offline cache key), then compares every *_t?_14_scalarize.ll.
import os, re, shutil, subprocess, sys

PROBE = "/Users/mini0/Code/quadrants/wt-vecfix/_probe/vn_study/vec3_ad_probe.py"
VENV = "/Users/mini0/Code/quadrants/wt-vecfix/.venv-vn/bin/python"
DUMP = "/tmp/vn_study/dump"

def run_arm(env_on, keep):
    shutil.rmtree(os.path.expanduser("~/.cache/quadrants"), ignore_errors=True)
    shutil.rmtree("/tmp/vn_study", ignore_errors=True)
    env = dict(os.environ)
    env["QD_DUMP_IR"] = "1"
    env.pop("QD_SCALARIZE_VEC_EXEMPT", None)
    if env_on:
        env["QD_SCALARIZE_VEC_EXEMPT"] = "1"
    r = subprocess.run([VENV, PROBE], env=env, capture_output=True, text=True, timeout=900)
    assert "VEC3_PROBE_DONE" in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]
    shutil.move(DUMP, keep)

run_arm(False, "/tmp/gateb_off")
run_arm(True, "/tmp/gateb_on")

def stats(path):
    txt = open(path).read()
    # statement lines: lines containing "$<num>" definitions or stores
    stmts = len(re.findall(r"\$\d+", "\n".join(l for l in txt.splitlines() if "$" in l)))
    lines = sum(1 for l in txt.splitlines() if "$" in l and l.strip())
    return lines, len(txt.encode())

files = sorted(f for f in os.listdir("/tmp/gateb_off") if f.endswith("_t0_14_scalarize.ll") or f.endswith("_t1_14_scalarize.ll") or "_t2_14" in f or "_t3_14" in f)
tot_off_s = tot_on_s = tot_off_b = tot_on_b = 0
print(f"{'file':62s} {'off_stmts':>9s} {'on_stmts':>9s} {'ratio':>6s} {'off_B':>8s} {'on_B':>8s}")
for f in files:
    so, bo = stats(f"/tmp/gateb_off/{f}")
    si, bi = stats(f"/tmp/gateb_on/{f}")
    tot_off_s += so; tot_on_s += si; tot_off_b += bo; tot_on_b += bi
    print(f"{f[:62]:62s} {so:9d} {si:9d} {so/max(si,1):6.2f}x {bo:8d} {bi:8d}")
print(f"{'TOTAL':62s} {tot_off_s:9d} {tot_on_s:9d} {tot_off_s/max(tot_on_s,1):6.2f}x {tot_off_b:8d} {tot_on_b:8d}")

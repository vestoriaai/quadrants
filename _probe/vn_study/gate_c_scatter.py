# Gate-c for adj-scatter-collapse: t14 (post-scalarize) IR stmts, env-off vs
# vector-adstack vs vector-adstack+adjoint-ssa. Cache cleared per arm (env is
# not in the offline cache key). Also reports per-kernel totals.
import os, re, shutil, subprocess, sys

PROBE = "/Users/mini0/Code/quadrants/wt-scatter/_probe/vn_study/vec3_ad_probe.py"
VENV = "/Users/mini0/Code/quadrants/wt-scatter/.venv-vn/bin/python"
DUMP = "/tmp/vn_study/dump"

def run_arm(envs, keep):
    shutil.rmtree(os.path.expanduser("~/.cache/quadrants"), ignore_errors=True)
    shutil.rmtree("/tmp/vn_study", ignore_errors=True)
    env = dict(os.environ)
    env["QD_DUMP_IR"] = "1"
    for k in ("QD_SCALARIZE_VEC_EXEMPT", "QD_VECTOR_ADSTACK", "QD_ADJOINT_SSA"):
        env.pop(k, None)
    env.update(envs)
    r = subprocess.run([VENV, PROBE], env=env, capture_output=True, text=True, timeout=900)
    assert "VEC3_PROBE_DONE" in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]
    sha = re.search(r"grad sha256: (\w+)", r.stdout).group(1)
    print(f"arm envs={envs} grad_sha={sha}")
    shutil.move(DUMP, keep)

run_arm({}, "/tmp/gatec_off")
run_arm({"QD_SCALARIZE_VEC_EXEMPT": "1", "QD_VECTOR_ADSTACK": "1"}, "/tmp/gatec_vad")
run_arm({"QD_SCALARIZE_VEC_EXEMPT": "1", "QD_VECTOR_ADSTACK": "1", "QD_ADJOINT_SSA": "1"},
        "/tmp/gatec_ssa")

def stats(path):
    txt = open(path).read()
    lines = sum(1 for l in txt.splitlines() if "$" in l and l.strip())
    return lines, len(txt.encode())

for d in ("gatec_off", "gatec_vad", "gatec_ssa"):
    files = sorted(f for f in os.listdir(f"/tmp/{d}") if "_14_scalarize" in f)
    tot = 0
    print(f"== {d} ==")
    for f in files:
        n, b = stats(f"/tmp/{d}/{f}")
        tot += n
        if n > 40:
            print(f"  {n:5d}  {f}")
    print(f"  TOTAL t14 stmts: {tot}")

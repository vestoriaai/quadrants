# Gate-a checker: env-off vs env-on vs numpy analytic reference for vec3 probe.
import os, sys, subprocess, hashlib, shutil
import numpy as np

PROBE = "/Users/mini0/Code/quadrants/wt-vecfix/_probe/vn_study/vec3_ad_probe.py"
VENV = "/Users/mini0/Code/quadrants/wt-vecfix/.venv-vn/bin/python"

def run(env_on):
    # CRITICAL: offline cache key does NOT include QD_SCALARIZE_VEC_EXEMPT —
    # clear ~/.cache/quadrants before EVERY arm or the second arm reuses the
    # first arm's compiled kernel (stage-1 false-positive trap).
    shutil.rmtree(os.path.expanduser("~/.cache/quadrants"), ignore_errors=True)
    env = dict(os.environ)
    env.pop("QD_SCALARIZE_VEC_EXEMPT", None)
    if env_on:
        env["QD_SCALARIZE_VEC_EXEMPT"] = "1"
    out = subprocess.run([VENV, PROBE], env=env, capture_output=True, text=True, timeout=600)
    grad_sha = fwd = None
    for line in out.stdout.splitlines():
        if line.startswith("grad sha256:"):
            grad_sha = line.split(": ")[1].strip()
        if line.startswith("grad:"):
            grad = line.split(":", 1)[1].strip()
        if line.startswith("fwd y:"):
            fwd = line.split(":", 1)[1].strip()
    ok = "VEC3_PROBE_DONE" in out.stdout
    return ok, grad_sha, out.stdout, out.stderr

# numpy analytic reference
np.random.seed(0)
x = np.random.RandomState(0).rand(4, 3).astype(np.float32) + 0.5
w = 2.0
a = x
b = a * np.float32(w) + np.float32(1.0)
c = np.maximum(b, np.float32(1.0))
y = c * b + a
# d y_j / d a_j = 2*c_j + (b_j > 1) * 2 * b_j + 1   (per element; c' = 2 if b>1 else 0)
dyda = 2 * c + (b > 1).astype(np.float32) * 2 * b + np.float32(1.0)
g_ref = (2 * y * dyda).astype(np.float32)

results = {}
for arm in (False, True):
    ok, sha, stdout, stderr = run(arm)
    results[arm] = (ok, sha)
    print(f"arm env-{'ON ' if arm else 'OFF'} ok={ok} sha={sha}")

off_ok, off_sha = results[False]
on_ok, on_sha = results[True]
print("off==stage1-baseline(8ef201f1...):", off_sha.startswith("8ef201f1"))
print("on==off:", on_sha == off_sha)

# value-level compare from last runs
import re
def get_grad(stdout):
    m = re.search(r"grad: (.*)", stdout)
    return np.array(eval(m.group(1)), dtype=np.float32) if m else None

_, _, off_out, _ = run(False)
_, _, on_out, _ = run(True)
g_off = get_grad(off_out)
g_on = get_grad(on_out)
print("ref sha:", hashlib.sha256(g_ref.tobytes()).hexdigest())
print("off sha:", hashlib.sha256(np.ascontiguousarray(g_off).tobytes()).hexdigest())
print("on  sha:", hashlib.sha256(np.ascontiguousarray(g_on).tobytes()).hexdigest())
print("on vs off  max|d|:", float(np.abs(g_on - g_off).max()), " rel:", float(np.abs(g_on - g_off).max() / np.abs(g_off).max()))
print("on vs ref  max|d|:", float(np.abs(g_on - g_ref).max()), " rel:", float(np.abs(g_on - g_ref).max() / np.abs(g_ref).max()))
print("off vs ref max|d|:", float(np.abs(g_off - g_ref).max()))
print("on bitwise==ref:", bool((g_on == g_ref).all()), " off bitwise==ref:", bool((g_off == g_ref).all()))

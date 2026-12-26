#!/usr/bin/env python3
"""A89 decisive repro: the fuse_args "Missing argument '__n1'" signature.

A89 (mujoqo docs/quadrants-需求清单.md) attributed this error to qd-frontend
source-layout sensitivity. Root-caused 2026-12-20: the error is the ordinary,
layout-INDEPENDENT fuse_args arg-count check firing when a kernel signature
gains a parameter before the trailing dynamic-grid pair `__n0, __n1` while a
launch call site is still stale (mid-edit state of a multi-kernel signature
migration; island params 329ccdc and cage params fc54e28 both landed exactly
there). This probe proves the mechanism:

  arm A (baseline constraint.py)  -> contact-flex smoke passes
  arm B (signature +1 param inserted before `__n0`, launch unchanged)
       -> QuadrantsSyntaxError: Missing argument '__n1'.
          raised from fuse_args on kernel__efc_contact_update_flex

Arm B is a deliberate desync (the class of transient state that existed
mid-edit during the W3-p window), NOT a semantics-preserving variant.

Layout-sensitivity itself was disproven by a 25-variant campaign
(_probe/a89_perturb.py, imports/comments/blanks/def-order/uniform line
shifts x full flex_test with offline cache off, sequential): identical
failure sets vs baseline on a quiet machine, zero fuse_args errors ever.

Usage: a89_desync_repro.py   (exit 0 = both arms behave as predicted)
"""
import subprocess
import sys

VENV_PY = "/home/qwe/src/test_mj/venvs/align42/bin/python"
WORKER = "/home/qwe/src/test_mj/repos/quadrants/_probe/a89_worker.py"
SRC = "/home/qwe/src/test_mj/wt/mjw_align42/mujoco_qd/_src/constraint.py"
VARIANT = "/tmp/a89_desync_sig_plus_one.py"


def make_desync_variant():
  import ast

  with open(SRC, "r", encoding="utf-8") as f:
    lines = f.read().splitlines(keepends=True)
  hit = False
  for i, l in enumerate(lines):
    if "def kernel__efc_contact_update_flex(" in l:
      # island/cage param insertion pattern: new params land right before __n0
      lines[i] = l.replace("__n0: int", "zz_new_param: int, __n0: int", 1)
      hit = True
      break
  assert hit, "flex kernel def not found"
  text = "".join(lines)
  ast.parse(text)  # must stay valid python
  with open(VARIANT, "w", encoding="utf-8") as f:
    f.write(text)


def run_worker(path):
  r = subprocess.run([VENV_PY, WORKER, path, "softbody"], capture_output=True, text=True, timeout=600)
  return r.returncode, r.stdout + r.stderr


def main():
  make_desync_variant()

  rc_a, out_a = run_worker(SRC)
  ok_a = rc_a == 0 and "A89_SMOKE_OK" in out_a
  print(f"arm A (baseline):            {'PASS' if ok_a else 'FAIL'}  (rc={rc_a})")

  rc_b, out_b = run_worker(VARIANT)
  sig = "Missing argument '__n1'." in out_b and "kernel__efc_contact_update_flex" in out_b
  print(f"arm B (signature +1 desync): {'REPRODUCED' if rc_b != 0 and sig else 'NOT REPRODUCED'}  (rc={rc_b})")

  if ok_a and rc_b != 0 and sig:
    print("A89_DESYNC_REPRO_OK")
    return 0
  print("A89_DESYNC_REPRO_FAIL")
  return 1


sys.exit(main())

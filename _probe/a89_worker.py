#!/usr/bin/env python3
"""A89 worker: load mujoco_qd._src.constraint from a VARIANT file (layout arm), then
compile+launch the contact-update-flex family via the make_constraint short path.

Usage: a89_worker.py <variant_constraint.py> [scene]
Exit code 0 = smoke passed, 3 = smoke failed (compiler error), other = harness error.

The variant is served via a meta-path finder for the exact module name
`mujoco_qd._src.constraint`; every other module resolves normally from the mujoqo
worktree (read-only; nothing on disk is modified).
"""
import importlib.abc
import importlib.machinery
import sys
import traceback

VARIANT = sys.argv[1]
SCENE = sys.argv[2] if len(sys.argv) > 2 else "softbody"

# QD_OFFLINE_CACHE=0 discipline: the defect reproduces with cache off (registry A89);
# keep it off so the probe measures the live frontend, not cached artifacts.
import os

os.environ["QD_OFFLINE_CACHE"] = "0"


class _VariantFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
  def find_spec(self, fullname, path=None, target=None):
    if fullname == "mujoco_qd._src.constraint":
      return importlib.machinery.ModuleSpec(fullname, self, origin=VARIANT)
    return None

  def create_module(self, spec):
    return None  # default module creation

  def exec_module(self, module):
    with open(VARIANT, "rb") as f:
      code = compile(f.read(), VARIANT, "exec")
    exec(code, module.__dict__)


sys.meta_path.insert(0, _VariantFinder())

# mujoco_qd is not installed in the venv; tests resolve it from the repo root.
MUJOQO_ROOT = "/home/qwe/src/test_mj/wt/mjw_align42"
if MUJOQO_ROOT not in sys.path:
  sys.path.insert(0, MUJOQO_ROOT)

import mujoco  # noqa: E402

import quadrants as qd  # noqa: E402

# Instrumentation: dump fuse_args failure details (which callable, arg_metas, arg count).
from quadrants.lang import _func_base as _fb  # noqa: E402

_orig_fuse_args = _fb.FuncBase.fuse_args


def _fuse_args_dbg(self, kernel_compile_context, is_pyfunc, is_func, py_args, kwargs):
  try:
    return _orig_fuse_args(self, kernel_compile_context, is_pyfunc, is_func, py_args, kwargs)
  except Exception as e:
    if "Missing argument" in str(e) or "Too many arguments" in str(e):
      try:
        names = [m.name for m in self.arg_metas]
      except Exception:
        names = ["<unavailable>"]
      print("A89_FUSE_DEBUG", type(self).__name__, getattr(self.func, "qualname", self.func), "n_arg_metas=", len(names), "n_py_args=", len(py_args), "tail_arg_metas=", names[-4:], "msg=", str(e).splitlines()[0])
      import traceback as _tb

      _tb.print_stack()
    raise


_fb.FuncBase.fuse_args = _fuse_args_dbg

qd.init(
    arch=qd.cpu,
    cpu_max_num_threads=4,
    offline_cache=False,
    cfg_optimization=False,
    fast_math=True,
)

import mujoco_qd as mjw  # noqa: E402
from mujoco_qd import test_data  # noqa: E402

SCENES = {
    # flex + contacts (self-collision via qpos noise) -> contact-update-flex family
    "softbody": """
        <mujoco>
          <worldbody>
            <geom name="floor" type="plane" size="10 10 0.1"/>
            <flexcomp name="softbody" type="grid" count="3 3 3" spacing="0.1 0.1 0.1" dim="3" mass="1" dof="trilinear">
              <contact selfcollide="none"/>
              <edge equality="strain"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
    # rope + plane contact
    "rope": """
        <mujoco>
          <worldbody>
            <geom name="floor" type="plane" size="10 10 0.1"/>
            <flexcomp name="rope" type="grid" count="5 1 1" spacing="0.1 0.1 0.1" dim="1" mass="1">
              <edge equality="true"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
    # control: no flex at all (contact path without the flex kernel)
    "noflex": """
        <mujoco>
          <worldbody>
            <geom name="floor" type="plane" size="10 10 0.1"/>
            <body name="b" pos="0 0 0.05">
              <freejoint/>
              <geom name="g" type="box" size="0.05 0.05 0.05" mass="1"/>
            </body>
          </worldbody>
        </mujoco>
        """,
}


def main():
  xml = SCENES[SCENE]
  mjm, mjd, m, d = test_data.fixture(xml=xml, qpos_noise=0.05, nworld=1)
  d.nefc.fill(-1)
  mjw.fwd_position(m, d)
  mjw.make_constraint(m, d)
  nefc = int(d.nefc.to_numpy()[0])
  print(f"A89_SMOKE_OK scene={SCENE} nefc={nefc} nflex={mjm.nflex}")
  return 0


try:
  sys.exit(main())
except Exception:
  traceback.print_exc()
  print("A89_SMOKE_FAIL")
  sys.exit(3)

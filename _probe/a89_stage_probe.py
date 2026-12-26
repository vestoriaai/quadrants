#!/usr/bin/env python3
"""A89 stage probe: replicate test_flex_interpolated0 body and dump per-stage arrays.

Usage: a89_stage_probe.py <variant_constraint.py|BASE> <out.npz>
Served via the same meta-path trick as a89_worker.py; QD_OFFLINE_CACHE=0.
"""
import importlib.abc
import importlib.machinery
import os
import sys

VARIANT = sys.argv[1]
OUT = sys.argv[2]
os.environ["QD_OFFLINE_CACHE"] = "0"

if VARIANT != "BASE":

  class _VariantFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):

    def find_spec(self, fullname, path=None, target=None):
      if fullname == "mujoco_qd._src.constraint":
        return importlib.machinery.ModuleSpec(fullname, self, origin=VARIANT)
      return None

    def create_module(self, spec):
      return None

    def exec_module(self, module):
      with open(VARIANT, "rb") as f:
        code = compile(f.read(), VARIANT, "exec")
      exec(code, module.__dict__)

  sys.meta_path.insert(0, _VariantFinder)

MUJOQO_ROOT = "/home/qwe/src/test_mj/wt/mjw_align42"
if MUJOQO_ROOT not in sys.path:
  sys.path.insert(0, MUJOQO_ROOT)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import warp as wp  # noqa: E402

import quadrants as qd  # noqa: E402

qd.init(
    arch=qd.cpu,
    cpu_max_num_threads=8,
    offline_cache=False,
    cfg_optimization=False,
    fast_math=True,
)

import mujoco_qd as mjw  # noqa: E402
from mujoco_qd import test_data  # noqa: E402

XML = """
  <mujoco>
    <option solver="CG" tolerance="1e-6" timestep=".001"/>
    <worldbody>
      <body pos="0 0 0.07">
        <freejoint/>
        <geom type="box" size=".05 .05 .05" mass="1"/>
      </body>
      <flexcomp name="softbody" type="grid" count="4 2 4" spacing=".025 .05 .025" pos="0 0 0"
                dim="3" cellcount="2 1 2" radius=".001"
                mass="5" dof="trilinear">
        <elasticity young="1e4" poisson="0.3" damping="1e-3"/>
        <contact condim="3" selfcollide="none"/>
      </flexcomp>
    </worldbody>
  </mujoco>
"""


def dump_np(name, arr):
  a = arr.to_numpy() if hasattr(arr, "to_numpy") else np.asarray(arr)
  return name, a


def main():
  mjm, mjd, m, d = test_data.fixture(
      xml=XML,
      overrides={
          "opt.cone": mujoco.mjtCone.mjCONE_ELLIPTIC,
          "opt.jacobian": mujoco.mjtJacobian.mjJAC_SPARSE,
      },
      nworld=1,
  )
  # Mimic the pytest environment: flex_test module gets imported first
  # (import-graph side effects are part of the failing arm's state).
  import importlib

  importlib.import_module("mujoco_qd._src.flex_test")
  mjw.kinematics(m, d)

  dump = {}
  dump["nacon"] = d.nacon.to_numpy()
  dump["contact.dist"] = d.contact.dist.to_numpy()
  dump["contact.pos"] = d.contact.pos.to_numpy()
  dump["contact.dim"] = d.contact.dim.to_numpy()
  dump["contact.geom"] = d.contact.geom.to_numpy()
  dump["contact.flex"] = d.contact.flex.to_numpy()
  dump["contact.efc_address"] = d.contact.efc_address.to_numpy()
  dump["contact.frame"] = d.contact.frame.to_numpy()
  dump["contact.friction"] = d.contact.friction.to_numpy()
  dump["contact.includemargin"] = d.contact.includemargin.to_numpy()
  dump["contact.worldid"] = d.contact.worldid.to_numpy()

  mjw.make_constraint(m, d)
  dump["nefc"] = d.nefc.to_numpy()
  dump["efc.type"] = d.efc.type.to_numpy()
  dump["efc.id"] = d.efc.id.to_numpy()
  dump["efc.pos"] = d.efc.pos.to_numpy()
  dump["efc.margin"] = d.efc.margin.to_numpy()
  dump["efc.D"] = d.efc.D.to_numpy()
  dump["efc.vel"] = d.efc.vel.to_numpy()
  dump["efc.aref"] = d.efc.aref.to_numpy()
  dump["efc.frictionloss"] = d.efc.frictionloss.to_numpy()
  dump["efc.J_rownnz"] = d.efc.J_rownnz.to_numpy()
  dump["efc.J_rowadr"] = d.efc.J_rowadr.to_numpy()
  dump["efc.J_colind"] = d.efc.J_colind.to_numpy()
  dump["efc.J"] = d.efc.J.to_numpy()
  dump["efc_jtdaj_nrow"] = d.efc.jtdaj_nrow.to_numpy() if hasattr(d.efc, "jtdaj_nrow") else np.zeros(1)
  np.savez(OUT, **{k: v for k, v in dump.items()})
  print("A89_STAGE_OK", OUT, "nefc=", int(d.nefc.to_numpy()[0]), "nacon=", int(d.nacon.to_numpy()[0]))
  return 0


sys.exit(main())

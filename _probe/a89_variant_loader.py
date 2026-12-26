"""A89 pytest plugin: serve mujoco_qd._src.constraint from a variant file + optional launch tracing.

Env:
  A89_VARIANT = path to variant constraint.py (meta-path served)
  A89_TRACE   = path to launch-trace output file (one line per kernel call)
"""
import importlib.abc
import importlib.machinery
import os
import sys

_VARIANT = os.environ.get("A89_VARIANT")
_TRACE = os.environ.get("A89_TRACE")

if _VARIANT:

  class _VariantFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):

    def find_spec(self, fullname, path=None, target=None):
      if fullname == "mujoco_qd._src.constraint":
        return importlib.machinery.ModuleSpec(fullname, self, origin=_VARIANT)
      return None

    def create_module(self, spec):
      return None

    def exec_module(self, module):
      with open(_VARIANT, "rb") as f:
        code = compile(f.read(), _VARIANT, "exec")
      exec(code, module.__dict__)

  sys.meta_path.insert(0, _VariantFinder)


def pytest_configure(config):
  if not _TRACE:
    return
  import importlib

  _k = importlib.import_module("quadrants.lang.kernel")
  _Kernel = _k.Kernel
  _orig = _Kernel.__call__
  trace_path = _TRACE

  def traced(self, *py_args, **kwargs):
    try:
      names = [m.name for m in self.arg_metas]
    except Exception:
      names = []
    with open(trace_path, "a") as f:
      f.write(f"CALL {self.func.__qualname__} nargs={len(py_args)} nmetas={len(names)} tail={names[-3:]}\n")
    return _orig(self, *py_args, **kwargs)

  _Kernel.__call__ = traced

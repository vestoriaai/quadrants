#!/usr/bin/env python3
"""Builds the pre-compiled fatbin for the D6 step-graph conditional kernels.

Output: a C header (graph_step_while_cond_fatbin.h) with one fatbin per build
toolkit as byte arrays, compiled into the quadrants binary so the step-graph
while wrapper (Program::step_graph_wrap_while) can load its loop-control
kernels without needing libcudadevrt.a on the user's system.

This script is deliberately self-contained (it does not share SM_VERSIONS
with build_condition_kernel_fatbin.py): the D6 step-while kernels ship for
sm_86 first (the bring-up target, RTX 3090), compiled with the oldest
available CUDA >= 13.0 toolkit. A 13.x-built SASS cubin needs a 13.x driver
family (>= r580); on older drivers the load fails and the caller falls back
to the eager solver loop (the failure mode is a warning, never a crash).
Widening the table to sm_90/100/120 needs a CUDA 12.8 toolkit for the wide
driver floor -- add those groups here when a build box has it (see
_fatbin_common.py for the toolkit-floor rationale).

Usage:
    python scripts/build_step_while_cond_fatbin.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _fatbin_common import (  # noqa: E402
  _compile_group,
  _parse_version,
  _write_header,
  discover_toolkits,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "quadrants" / "runtime" / "cuda" / "graph_step_while_cond.cu"
OUT_HEADER = REPO_ROOT / "quadrants" / "runtime" / "cuda" / "graph_step_while_cond_fatbin.h"

BASE_NAME = "kStepWhileKernelFatbin"

# (toolkit-spec, [sm...]) groups for this fatbin, widest driver floor first.
SM_GROUPS = [
    (">=13.0", [86]),
]


def main() -> None:
  available = discover_toolkits()
  if not available:
    raise RuntimeError(
      "No CUDA toolkit found (need nvcc >= 13.0 for sm_86); "
      "set QUADRANTS_NVCC_CANDIDATES or install /usr/local/cuda-*/bin/nvcc"
    )
  blobs = []
  for spec, sms in SM_GROUPS:
    op, version, version_tuple = spec[:2], spec[2:], tuple(int(x) for x in spec[2:].split("."))
    satisfying = sorted(
      (r for r in available if _parse_version(r) >= version_tuple and _parse_version(r)[0] == version_tuple[0]),
      key=_parse_version,
    )
    if not satisfying:
      raise RuntimeError(f"No CUDA toolkit satisfying {spec} for sm_{sms[0]} (found: {sorted(available)})")
    release, nvcc = satisfying[0], available[satisfying[0]]
    data = _compile_group(nvcc, SRC, sms)
    blobs.append((release, sms, data))
  _write_header(OUT_HEADER, Path(__file__).name, SRC, BASE_NAME, blobs)
  print(f"Wrote {OUT_HEADER}")


if __name__ == "__main__":
  main()

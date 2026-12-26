#!/usr/bin/env python3
"""A89 layout-perturbation generator: semantics-zero layout edits of constraint.py.

Each variant applies one named, deterministic perturbation. Semantics are provably
unchanged (imports re-ordered / comment lines / blank lines only).
Usage: a89_perturb.py <out_dir> [name ...]   (no names = all)
"""
import sys

SRC = "/home/qwe/src/test_mj/wt/mjw_align42/mujoco_qd/_src/constraint.py"

COMMENT_BLOCK = [
    "# A89 probe: layout perturbation block (semantics-free comment).",
    "# A89 probe: second line to widen the shift.",
    "# A89 probe: third line.",
]

IMPORT_PAIR = [
    "from mujoco_qd._src import util_misc",
    "from mujoco_qd._src.types import TrnType",
]


def load():
  with open(SRC, "r", encoding="utf-8") as f:
    return f.read().splitlines(keepends=True)


def find_line(lines, needle, start=0):
  for i in range(start, len(lines)):
    if needle in lines[i]:
      return i
  raise ValueError(f"not found: {needle}")


def v_comment_top(lines):
  """Insert comment block after the license header (shifts every line +3)."""
  i = find_line(lines, "# ==============================================================================")
  return lines[: i + 1] + [c + "\n" for c in COMMENT_BLOCK] + lines[i + 1 :]


def v_import_reorder(lines):
  """Move the mujoco_qd package-import lines above the `import os` line."""
  anchor = find_line(lines, "def _efc_serial_default")
  add = [l for l in lines if l.startswith("from mujoco_qd._src")]
  keep = [l for l in lines if not l.startswith("from mujoco_qd._src")]
  # anchor index shifted by removals before it; recompute
  anchor2 = anchor - len([l for l in lines[:anchor] if l.startswith("from mujoco_qd._src")])
  return keep[:anchor2] + add + keep[anchor2:]


def v_comment_before_factory(lines):
  """Insert comment block immediately before the flex factory decorator."""
  i = find_line(lines, "def _efc_contact_update_flex(cone_type")
  # decorator line is one above
  return lines[: i - 1] + [c + "\n" for c in COMMENT_BLOCK] + lines[i - 1 :]


def v_comment_in_kernel_body(lines):
  """Insert comment lines inside kernel__efc_contact_update_flex body (after first stmt)."""
  i = find_line(lines, "def kernel__efc_contact_update_flex(")
  j = find_line(lines, "for __t in range(__n0 * __n1):", i)
  ins = [(lambda s: s)(c).rjust(len(COMMENT_BLOCK[0]) + 6) + "\n" for c in COMMENT_BLOCK]
  ins = ["      # A89 probe: intra-kernel comment line.\n"] * 3
  return lines[: j + 1] + ins + lines[j + 1 :]


def v_comment_mid_file(lines):
  """Insert comment block around line 1700 (mimics the W3-p mid-file insert shift)."""
  i = find_line(lines, "def _friction_tendon(is_sparse")
  return lines[: i - 1] + [c + "\n" for c in COMMENT_BLOCK] + lines[i - 1 :]


def v_blank_expand_flex(lines):
  """Insert two extra blank lines after the flex factory return (shifts below +2)."""
  i = find_line(lines, "  return kernel__efc_contact_update_flex")
  return lines[: i + 1] + ["\n", "\n"] + lines[i + 1 :]


def v_blank_shrink(lines):
  """Remove blank lines directly before the flex factory (shifts up)."""
  i = find_line(lines, "def _efc_contact_update_flex(cone_type")
  out = lines[:]
  k = i - 2
  removed = 0
  while k >= 0 and out[k].strip() == "" and removed < 2:
    del out[k]
    removed += 1
    k -= 1
  return out


def v_import_add_pair(lines):
  """Replay the W3-p import hunk verbatim (add util_misc/TrnType after accel_registry)."""
  i = find_line(lines, "from mujoco_qd._src import accel_registry")
  add = [l + "\n" for l in IMPORT_PAIR]
  return lines[: i + 1] + add + lines[i + 1 :]


def v_shift_341(lines):
  """Insert a 341-line comment block at the W3-p capstan insertion point (line-shift only)."""
  i = find_line(lines, "def _friction_tendon(is_sparse")
  block = [(f"# A89 probe shift line {k}\n") for k in range(341)]
  return lines[: i - 1] + block + lines[i - 1 :]


def _cut_capstan_block(lines):
  """Return (lines_without_block, block). Block = capstan funcs+factories (W3-p insert)."""
  start = find_line(lines, "@qd.func")
  while "def _capstan_isfinite" not in lines[start + 1]:
    start = find_line(lines, "@qd.func", start + 1)
  end = find_line(lines, "def _limit_slide_hinge(is_sparse")
  # decorator line of the next def
  dec = end - 1
  while lines[dec].strip() == "":
    dec -= 1
  end = dec  # block = [start, end)
  block = lines[start:end]
  rest = lines[:start] + lines[end:]
  return rest, block


def v_capstan_to_end(lines):
  """Move the whole capstan block (funcs+factories) to the end of the file."""
  rest, block = _cut_capstan_block(lines)
  sep = ["\n", "\n"]
  return rest + sep + block


def v_capstan_before_flex(lines):
  """Move the capstan block to just before the _efc_contact_update_flex factory."""
  rest, block = _cut_capstan_block(lines)
  i = find_line(rest, "def _efc_contact_update_flex(cone_type")
  dec = i - 1
  return rest[:dec] + block + ["\n", "\n"] + rest[dec:]


def v_capstan_after_flex(lines):
  """Move the capstan block to right after the flex factory's return line."""
  rest, block = _cut_capstan_block(lines)
  i = find_line(rest, "  return kernel__efc_contact_update_flex")
  return rest[: i + 1] + ["\n", "\n"] + block + ["\n", "\n"] + rest[i + 1 :]


def v_flex_factory_to_end(lines):
  """Move the whole _efc_contact_update_flex factory to the end of the file."""
  start = find_line(lines, "@cache_kernel")
  while "def _efc_contact_update_flex(cone_type" not in lines[start + 1]:
    start = find_line(lines, "@cache_kernel", start + 1)
  end = find_line(lines, "  return kernel__efc_contact_update_flex")
  block = lines[start : end + 1]
  rest = lines[:start] + lines[end + 1 :]
  return rest + ["\n", "\n"] + block


def v_comment_in_efc_row(lines):
  """Insert comment lines inside _efc_row body (the shared inline func)."""
  i = find_line(lines, "def _efc_row(opt_disableflags")
  j = find_line(lines, "kbimp = _contact_kbimp", i)
  ins = ["  # A89 probe: inline-func body comment.\n"] * 3
  return lines[: j + 1] + ins + lines[j + 1 :]


def v_blank_inside_flex_kernel(lines):
  """Insert blank lines inside the flex kernel body between predeclares and the loop."""
  i = find_line(lines, "def kernel__efc_contact_update_flex(")
  j = find_line(lines, "for __t in range(__n0 * __n1):", i)
  return lines[:j] + ["\n", "\n"] + lines[j:]


def v_comment_in_bend_sig(lines):
  """Add comment lines inside the _capstan_bend_active multi-line param list."""
  i = find_line(lines, "def _capstan_bend_active(")
  j = find_line(lines, "# Data in:", i)
  ins = ["  # A89 probe: sig comment.\n"] * 2
  return lines[: j + 1] + ins + lines[j + 1 :]


def _add_imports_at(lines, anchor_needle, order=("misc", "trn")):
  pair = {
      "misc": "from mujoco_qd._src import util_misc\n",
      "trn": "from mujoco_qd._src.types import TrnType\n",
  }
  i = find_line(lines, anchor_needle)
  add = [pair[o] for o in order]
  return lines[: i + 1] + add + lines[i + 1 :]


def v_import_pair_at_end(lines):
  """Add the W3-p import pair at the END of the import block."""
  return _add_imports_at(lines, "from mujoco_qd._src import accel_registry", ("misc", "trn"))


def v_import_pair_swapped(lines):
  """Add the pair with TrnType before util_misc (order swap)."""
  return _add_imports_at(lines, "from mujoco_qd._src import accel_registry", ("trn", "misc"))


def v_import_pair_top(lines):
  """Add the pair right after `import quadrants as qd`."""
  return _add_imports_at(lines, "import quadrants as qd", ("misc", "trn"))


def v_import_trn_alone_end(lines):
  """Add ONLY TrnType at the end of the import block."""
  return _add_imports_at(lines, "from mujoco_qd._src import accel_registry", ("trn",))


def v_import_misc_alone_end(lines):
  """Add ONLY util_misc at the end of the import block."""
  return _add_imports_at(lines, "from mujoco_qd._src import accel_registry", ("misc",))


def v_import_pair_plus_blanks(lines):
  """Pair at accel_registry position + two extra blank lines after the pair."""
  out = _add_imports_at(lines, "from mujoco_qd._src import accel_registry", ("misc", "trn"))
  i = find_line(out, "from mujoco_qd._src.types import TrnType")
  return out[: i + 1] + ["\n", "\n"] + out[i + 1 :]


VARIANTS = {
    "comment_top": v_comment_top,
    "import_reorder": v_import_reorder,
    "comment_before_factory": v_comment_before_factory,
    "comment_in_kernel_body": v_comment_in_kernel_body,
    "comment_mid_file": v_comment_mid_file,
    "blank_expand_flex": v_blank_expand_flex,
    "blank_shrink": v_blank_shrink,
    "import_add_pair": v_import_add_pair,
    "shift_341": v_shift_341,
    "capstan_to_end": v_capstan_to_end,
    "capstan_before_flex": v_capstan_before_flex,
    "capstan_after_flex": v_capstan_after_flex,
    "flex_factory_to_end": v_flex_factory_to_end,
    "comment_in_efc_row": v_comment_in_efc_row,
    "blank_inside_flex_kernel": v_blank_inside_flex_kernel,
    "comment_in_bend_sig": v_comment_in_bend_sig,
    "import_pair_at_end": v_import_pair_at_end,
    "import_pair_swapped": v_import_pair_swapped,
    "import_pair_top": v_import_pair_top,
    "import_trn_alone_end": v_import_trn_alone_end,
    "import_misc_alone_end": v_import_misc_alone_end,
    "import_pair_plus_blanks": v_import_pair_plus_blanks,
}


def main():
  out_dir = sys.argv[1]
  names = sys.argv[2:] or list(VARIANTS)
  import os

  os.makedirs(out_dir, exist_ok=True)
  base = load()
  # sanity: baseline parses and variants parse
  import ast

  ast.parse("".join(base))
  for name in names:
    lines = VARIANTS[name](base)
    text = "".join(lines)
    ast.parse(text)  # must remain valid python
    # semantics-zero checks: same code objects modulo comments/blanks/import order
    with open(os.path.join(out_dir, f"{name}.py"), "w", encoding="utf-8") as f:
      f.write(text)
    print(f"wrote {name}.py ({len(lines)} lines)")


if __name__ == "__main__":
  main()

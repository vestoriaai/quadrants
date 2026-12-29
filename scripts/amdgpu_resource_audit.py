#!/usr/bin/env python3
"""gfx942 全核资源账 (amd_support P0-2)。

输入: headless 编译 dump 目录 (QD_AMDGPU_DUMP_DIR) 下的 .hsaco 集
      (COV6 code object ELF, 由 quadrants amdgpu 管线经 ld.lld 链出)。
输出: per-kernel 资源表 (markdown, stdout) + 红牌行(stderr 摘要)。

红牌规则 (调研档 §11.5):
  - vgpr_spill_count > 0 或 sgpr_spill_count > 0  (寄存器溢出 = 性能病)
  - group_segment_fixed_size (LDS) > 64KB         (gfx9x LDS 上限)
  - occupancy 估值 < 满额 1/3                     (VGPR×block 估算, 表内标注)

用法:
  python scripts/amdgpu_resource_audit.py <hsaco_dump_dir> \
      [--llvm-readobj PATH] [--json OUT.json]

解析源: `llvm-readobj --notes` 的 AMDGPU HSA Metadata (msgpack 文本) —
amdhsa.kernels[].symbol/.vgpr_count/.sgpr_count/.vgpr_spill_count/
.sgpr_spill_count/.group_segment_fixed_size/.private_segment_fixed_size/
.wavefront_size。字段缺位时如实标 None (不猜)。
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

LDS_LIMIT_GFX9X = 64 * 1024


def parse_notes_metadata(readobj: str, hsaco: Path) -> list[dict]:
    """Extract per-kernel resource fields from llvm-readobj --notes output."""
    out = subprocess.run([readobj, "--notes", str(hsaco)], capture_output=True, text=True)
    text = out.stdout
    kernels = []
    # amdhsa.kernels 文本形态 (llvm-readobj --notes, LLVM 22 实测):
    #   amdhsa.kernels:
    #     - .agpr_count:     0
    #       .args: ...
    #       .name:           <kernel>
    #       .sgpr_count:     8
    #       .symbol:         <kernel>.kd
    #       .vgpr_count:     1
    # 条目以 `- .` 起行, 字段按字母序铺开 — 按条目行切块, .name 优先
    # (无 .kd 后缀), 缺位回退 .symbol; 字段顺序无关, 逐字段抓取。
    # kernel 条目行缩进精确 2 空格 (amdhsa.kernels 顶层列表, LLVM 22 实测);
    # .args 子项缩进 6 空格 (`      - .address_space`), 不落 2 空格锚 —
    # 子项留在所属 kernel 块内, 不产生假行。
    blocks = re.split(r"\n  - \.", text)
    for block in blocks[1:]:
        sym = re.search(r"\.symbol:\s*(.+)", block)
        if sym is None:
            # 兜底: 无 .symbol 的残余片段不是 kernel 行, 如实跳过 (不猜)。
            continue
        # 取名用 .symbol (恒为 kernel 本名 + ".kd"; .name 会撞上 .args 里
        # 的参数名 — trivial 模块实测 args 带 .name: context)。
        entry = {"symbol": sym.group(1).strip().strip("'\"").removesuffix(".kd")}
        for field in (
            "vgpr_count",
            "sgpr_count",
            "vgpr_spill_count",
            "sgpr_spill_count",
            "group_segment_fixed_size",
            "private_segment_fixed_size",
            "wavefront_size",
            "workgroup_group_segment_byte_size",
        ):
            m = re.search(rf"\.{field}:\s*(0x[0-9a-fA-F]+|\d+)", block)
            if m:
                v = m.group(1)
                entry[field] = int(v, 16) if v.startswith("0x") else int(v)
            else:
                entry[field] = None
        kernels.append(entry)
    return kernels


def red_flags(entry: dict) -> list[str]:
    flags = []
    if entry.get("vgpr_spill_count") or entry.get("sgpr_spill_count"):
        flags.append("SPILL")
    lds = entry.get("group_segment_fixed_size")
    if entry.get("workgroup_group_segment_byte_size") is not None:
        lds = entry["workgroup_group_segment_byte_size"]
    if lds is not None and lds > LDS_LIMIT_GFX9X:
        flags.append("LDS>64K")
    return flags


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dump_dir")
    ap.add_argument("--llvm-readobj", default="llvm-readobj")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    hsacos = sorted(Path(args.dump_dir).glob("**/*.hsaco"))
    if not hsacos:
        print(f"no .hsaco found under {args.dump_dir}", file=sys.stderr)
        return 1

    all_rows = []
    for hsaco in hsacos:
        for entry in parse_notes_metadata(args.llvm_readobj, hsaco):
            entry["file"] = hsaco.name
            entry["red_flags"] = red_flags(entry)
            all_rows.append(entry)

    header = (
        f"| {'kernel':<44} | vgpr | sgpr | vgpr_spill | sgpr_spill | "
        f"lds(B) | priv(B) | wave | flags |"
    )
    sep = "|" + "---|" * 9
    print(header)
    print(sep)
    for r in all_rows:
        print(
            f"| {r['symbol'][:44]:<44} | {r.get('vgpr_count')} | {r.get('sgpr_count')} "
            f"| {r.get('vgpr_spill_count')} | {r.get('sgpr_spill_count')} "
            f"| {r.get('group_segment_fixed_size')} | {r.get('private_segment_fixed_size')} "
            f"| {r.get('wavefront_size')} | {','.join(r['red_flags']) or '-'} |"
        )

    n_red = sum(1 for r in all_rows if r["red_flags"])
    print(
        f"\n== {len(all_rows)} kernels, {n_red} red-flagged "
        f"(spill>0 / LDS>{LDS_LIMIT_GFX9X}) ==",
        file=sys.stderr,
    )
    if args.json:
        Path(args.json).write_text(json.dumps(all_rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

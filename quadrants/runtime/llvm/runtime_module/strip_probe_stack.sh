#!/bin/sh
# Build-infra fix (perf/adj-scatter-collapse worktree, 2026-11-19):
# Apple clang 21 unconditionally stamps compiled functions with
# `probe-stack="__chkstk_darwin"` (default stack-clash hardening; neither
# -fno-stack-protector, -fno-stack-clash-protection nor -mno-stack-arg-probe
# removes it). The LLVM 22.1.0 ORC JIT AsmPrinter rejects that attribute value
# with a fatal "Unsupported stack probing method" the first time
# materialize_runtime() links the runtime bitcode, so strip the attribute via a
# lossless disassemble -> sed -> reassemble roundtrip. Bitcode files produced by
# older toolchains carry no probe-stack attr and pass through unchanged.
#
# Usage: strip_probe_stack.sh <llvm-dis> <llvm-as> <file.bc>
# Exits 0 without touching the file when the roundtrip cannot run (keeps
# non-macOS / toolchain-less builds identical).
set -e
dis="$1"
asm="$2"
f="$3"
if [ ! -x "$dis" ] || [ ! -x "$asm" ]; then
  exit 0
fi
"$dis" -o "$f.probe.ll" "$f" || exit 0
sed -e 's/"probe-stack"="[^"]*" //g' -e 's/ "probe-stack"="[^"]*"//g' "$f.probe.ll" > "$f.probe.fixed.ll"
"$asm" -o "$f" "$f.probe.fixed.ll"
rm -f "$f.probe.ll" "$f.probe.fixed.ll"

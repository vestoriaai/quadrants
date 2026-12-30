# AGENTS.md

Instructions for AI coding agents and AI code-review agents working in this repository.

## Follow the pull request template

Before creating or updating a pull request, read `.github/pull_request_template.md` and follow its instructions for the title and description. Before submitting, compare the final title and body against the template. Apply this even when using CLI commands or APIs.

## Minimize contact area between new and existing code

In order to reduce the risk of changes, changes should minimize the "contact area" between new code and existing code where possible. This applies especially to new and experimental features.

- Ideally, a new feature should be added in new files as much as possible, and modifications to existing code kept to a minimum.
- When there is a choice of two ways to implement a new feature, and one is more integrated and one is more partitioned, choose the more partitioned one — the one with the minimum contact area with existing code.
- When existing code must be touched, keep the diff small and localized.

Code-review agents: flag PRs that unnecessarily expand the contact area with existing code when a more partitioned alternative is feasible.

## Keep user-facing docs in sync with public API changes

Any change that modifies the public API in any way, or changes its usage, should have associated changes or additions to the docs in the `docs/` folder.

- Very low-level things (e.g. tightening up of exception messages and similar) do not need to be documented.
- Documentation should be targeted at end-users of Quadrants, not at Quadrants developers.

Code-review agents: flag PRs that change the public API or its usage without corresponding `docs/` updates.

## Prefer the highest-level language that gives similar performance

Code should be written in the highest-level language possible that will give similar performance to a lower-level alternative.

- Prefer Python to C++.
- Prefer `.cu` to `.ptx`.
- Prefer C/C++ over LLVM IR.
- Prefer C/C++ to LLVM Builder.
- Prefer Python over Bash.

Only drop down to a lower-level language when there is a concrete performance (or other technical) reason that the higher-level option cannot meet.

Code-review agents: flag PRs that use a lower-level language than necessary when a higher-level option would give similar performance.

## Use explicit, imperative method names

Method names must start with a verb in the imperative, such as `get`, `create`, `validate`, or `update`. Name the action the method performs, including validation when that is part of its purpose.

Event callbacks may start with `on_` (including private names such as `_on_reset`). Names required by a base class, protocol, framework, or Python special method are also exempt from the imperative-verb requirement.

Prefer explicit names over short names or abbreviations. For example, use `validate_and_get_final_field_names` rather than `final_field_names` when the method both validates fields and returns their names.

## Machine memory safety for heavy compile/test runs (2026-12-22, mandatory)

Three OOM incidents (two full-machine kills on 2026-12-20, one cgroup-ceiling SIGABRT on 2026-12-22) established this rule; this repo's multi-kernel probes and test suites are the main memory hogs on this machine.

1. Wrap every compile-heavy run (test suites, batch runs, multi-kernel probes, benchmarks) in a cgroup ceiling: `systemd-run --user --scope -p MemoryMax=40G -p MemorySwapMax=0 -- <command>`. The machine has 62G RAM; the scope gets OOM-killed instead of the machine. **Final rule (user-mandated 1/3 rule, 2026-12-24): hard cap per scope = 1/3 of physical RAM = 20G (parallel or solo, max 2 windows); EVERY python/pytest/build invocation is wrapped with zero exceptions — judging 'heavy' by intuition failed twice (an unwrapped bare python hit 60.6GB anon-rss = global OOM killed the agent runtime); the zcode app scope additionally carries a 48G joint seatbelt ceiling (re-apply after app restarts).** Post-mortem: `journalctl --user --since <time> | grep -i oom`.
2. Full-suite gates run **one pytest process per test file** (fresh cgroup each). In-process compiled kernels (LLVM sessions + runtime kernel cache) accumulate monotonically — a single cache=0 full-suite process hits ~40G at ~71% after ~3h. Precedent: `stage3_gate_dual_perfile.txt` (117 files x 2 anchors, 234 segments, zero aborts).
3. Never share the offline cache across concurrent batch runs — run serially or with `QD_OFFLINE_CACHE=0` (shared-cache lock contention pollutes failure sets).
4. An agent/session dying is not a machine crash: check `uptime -s`, `free -g`, and the journal first; if the machine is healthy, resume the agent from its transcript instead of restarting work from scratch.

## Main checkout is not a development area (2026-12-27, user-mandated)

The primary checkout (`/home/qwe/src/test_mj/repos/quadrants`) is an integration/reading surface only — never a development area.

- It stays on `main` at all times: no feature branches checked out, no uncommitted changes, no WIP, no probe files, no run artifacts left in it.
- All development happens in dedicated git worktrees (e.g. `/home/qwe/src/test_mj/wt/*`): one worktree per campaign branch, cut from the latest main.
- Work lands on `main` only via squash merge of the worktree branch; pre-squash gates run from the worktree, not the main checkout.
- If you catch yourself editing files or producing artifacts in the main checkout, stop and relocate to a worktree first. Evidence/artifacts accidentally produced there must be moved out to the owning worktree.
- Precedent: the A91② engine-side pilot (`feat/tape-snapshot-api`) was developed directly in the main checkout — corrected 2026-12-27 by giving the branch its own worktree (`/home/qwe/src/test_mj/wt/qd_tape`) and restoring the main checkout to a clean `main`.

## Single-file line cap: 800 lines (2026-12-27, user-mandated)

One source file must stay within a hard cap of 800 lines.

- New files must not exceed the cap. Legacy over-cap files are split mechanically in the campaign window that touches them — no bulk retroactive splitting.
- Mechanical split discipline: move whole top-level blocks byte-for-byte plus import wiring only (zero function-body edits, zero renames, zero signature changes, zero logic reordering). The facade file stays a pure re-export with getattr/setattr delegation; consumers must not break — residual monkeypatch surfaces stay live through cross-module dynamic delegation (a facade setattr forwards to the owning module and all consumers observe the rebinding). Document any exception (e.g. stack-probe filename contracts) in the campaign ledger.
- Precedent: mujoqo A91⑤ `ad_ift` split (facade + 16 modules, mujoqo ledger §180); the same rule is recorded in mujoqo AGENTS.md.

## Backend-gated symbols must compile on every shipped platform (2026-12-30, mandatory)

The cloud verification builds run with every backend enabled (`QD_WITH_CUDA=ON`,
`QD_WITH_AMDGPU=ON`); macOS and Windows wheel builds force these OFF at CMake
level. Any backend-only symbol called from an **always-built TU** (`runtime/llvm/*`,
`program/*`, `python/*`, `rhi/common/*`, `platform/*`, …) therefore breaks the
mac build even though the cloud build is green. This has happened three times
(CUDA-context guards ×5, amdgpu headless ×2 surfaces); treat it as a review
blocker.

Rules for agents writing backend-campaign code:

- Never call a backend-only function from an always-built TU without one of the
  two sanctioned patterns:
  1. **Call-site guard**: wrap the call (and any symbol-adjacent code) in
     `#if defined(QD_WITH_CUDA)` / `#if defined(QD_WITH_AMDGPU)` with a
     behavior-preserving `#else` branch. Precedent: `program.cpp` CUDAContext
     guards.
  2. **Header-level fallback** (preferred when call sites are many): the
     backend header declares extern functions under the macro and provides
     `inline` fallbacks otherwise (headless → `false`, resolver → empty).
     Precedents: `rhi/amdgpu/amdgpu_mcpu.h`, `platform/amdgpu/detect_amdgpu.cpp`
     (`#else return false`). Such headers must stay dependency-clean (no HIP/CUDA
     SDK includes outside the guarded branch).
- Landing a backend campaign: either run the local non-cloud gate on at least
  one forced-OFF platform (macOS: `docs/darwin_local_bootstrap.md` §4, ~9s after
  a warm build), or mark the landing explicitly "mac unverified" in the commit
  message so the next mac session runs it before building on top.
- If you are working on a mac machine, run the §4 gate after every `git pull`
  and before any squash-to-main; a wandering-gradient failure counts as a real
  failure (see §7 triage note), not flakiness to retry away.

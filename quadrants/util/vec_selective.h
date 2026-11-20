#pragma once

// perf/vec-selective (蓝图 P2a, R3 §一百 逐核分化): per-kernel selective
// wide-window gate for the scalarize vec-exempt family.
//
// R3 measured the wide window (QD_SCALARIZE_VEC_EXEMPT=1 + MAXW=10 +
// QD_VECTOR_ADSTACK=1 + QD_ADJOINT_SSA=1) as a GLOBAL switch: latency-chain
// reverse kernels improve -23..-42% (kinematics_tree / transmission_while_pw /
// next_activation / apply_ft, ~60% of reverse GPU) while shuffle-class reverse
// kernels regress +36/+38% (step_sanitize_state / friction_dof - the §九十
// pad-narrow pathology re-surfacing in adjoint form). The correct shape is a
// PER-KERNEL choice, not a global flag.
//
// QD_VEC_SELECTIVE (default 1) re-interprets that env family per kernel class
// whenever the compile driver announces the kernel being compiled (RAII scope
// below):
//   - reverse-mode compiles (Kernel name "..._reverse_grad") of
//     latency-chain kernels keep the wide window;
//   - every other compile (forward kernels, shuffle-class reverse kernels)
//     falls back to the fully scalar default even with the envs armed.
// QD_VEC_SELECTIVE=0 restores the R3 global-switch semantics verbatim (envs
// alone decide, uniformly for every kernel).
//
// The decision is deterministic in the kernel name, so cache keys stay stable
// for a fixed env combination. The classifier rule (latency_chain_rule) is
// calibrated from the S0 per-kernel A/B census; unknown kernels default to
// scalar (selective = only proven-benefit kernels get the window).
//
// Header-only by design: the predicates are consumed from low-level headers
// (ir/statements.h, codegen/codegen_utils.h) that must not grow link
// dependencies; inline thread_local keeps one state per thread across TUs.

#include <cstdlib>
#include <string>
#include <vector>

namespace quadrants::lang::vecsel {

// QD_VEC_SELECTIVE: 0 = off (R3 global-switch semantics), anything else (incl.
// unset) = on. Static-once, same caching contract as the sibling env gates in
// transforms/scalarize.cpp (a mid-process flip is not honored here either; the
// offline-cache fingerprints on both ends hash the raw env per call).
inline bool selective_mode_enabled() {
  static const bool enabled = [] {
    const char *env = std::getenv("QD_VEC_SELECTIVE");
    return !(env != nullptr && std::string(env) == "0");
  }();
  return enabled;
}

// Latency-chain classifier (S0 census calibrated, /tmp/vecsel 2026-11-21):
// reverse kernels whose adjoint is a long serial dependency chain of
// exempt-class vector arithmetic. Per-kernel A/B (3 interleaved rounds,
// dev205+gded54aa20, med of avg GPU ms):
//   next_activation      0.481   (0.159 -> 0.076)
//   kinematics_tree      0.524   (1.324 -> 0.694)
//   transmission_while_pw 0.569  (0.608 -> 0.346)
//   next_position        0.623   (0.038 -> 0.024)   [new vs R3's six-kernel view]
//   apply_ft             0.636   (0.081 -> 0.052)
// Shuffle-class stays scalar: step_sanitize_state 1.002 (R3 window +36.5%),
// friction_dof 1.020 (R3 +38.4%), M 1.014, cdof 1.050. Static IR features do
// NOT separate the classes (M shrinks IR to 0.15 with GPU 1.014; friction_dof
// 0.61/1.020 vs kinematics 0.30/0.524) - dynamic hotness is not available
// statically, so the rule keys on the A/B-measured labels and unknown kernels
// default to scalar (bounded downside). Names are engine-library kernel names
// (stable across models).
inline const std::vector<std::string> &latency_chain_names() {
  static const std::vector<std::string> names = {
      "kinematics_tree",
      "transmission_while_pw",
      "next_activation",
      "next_position",
      "apply_ft",
      // per-task rows the first S0 parse (t00/t01 median-mix bug) hid:
      // geom_local_to_global t00 0.044-0.084 -> 0.003, next_time t00
      // 0.031-0.059 -> 0.003 (serial state-chain preambles, both windows)
      "geom_local_to_global",
      "next_time",
  };
  return names;
}

// The compile-time kernel name is MANGLED: the python layer builds it as
// "<python-name>_<content-hash>_<instance>[_reverse_grad][_t<task>]" and the
// python-name itself may carry leading underscores ("_kinematics_tree_...").
// Match on '_'-bounded token containment so "kinematics_tree" matches
// "_kinematics_tree_c239e87fb09_0_reverse_grad_t-1" while
// "flex_face_kinematics" (suffix, not prefix) and unknown kernels stay out.
inline bool contains_name_token(const std::string &hay, const std::string &needle) {
  std::size_t pos = 0;
  while ((pos = hay.find(needle, pos)) != std::string::npos) {
    const bool left_ok = pos == 0 || hay[pos - 1] == '_';
    const std::size_t end = pos + needle.size();
    const bool right_ok = end == hay.size() || hay[end] == '_';
    if (left_ok && right_ok) {
      return true;
    }
    pos += 1;
  }
  return false;
}

inline bool latency_chain_rule(const std::string &kernel_name) {
  for (const auto &a : latency_chain_names()) {
    if (contains_name_token(kernel_name, a)) {
      return true;
    }
  }
  return false;
}

// Per-thread compile context. `name` aliases the RAII object's owned copy.
struct GateState {
  const std::string *name{nullptr};
  bool reverse_mode{false};
  bool allow{false};
};

inline thread_local GateState tl_gate;

// Announced by the compile driver around ONE kernel's compilation. Nesting
// saves/restores (a worker thread compiling tasks of kernel K under a scope
// set for K never observes a foreign scope).
class ScopedKernelGate {
 public:
  ScopedKernelGate(const std::string &kernel_name, bool reverse_mode) : name_(kernel_name) {
    prev_ = tl_gate;
    tl_gate.name = &name_;
    tl_gate.reverse_mode = reverse_mode;
    // Reverse-only targeting: the S0/R3 labels are reverse-kernel ratios, and
    // forward compiles of the same names feed the vfd shadow chain whose CPU
    // wall the wide window measurably hurts (§九十) - keep them scalar.
    tl_gate.allow = reverse_mode && latency_chain_rule(name_);
  }

  ~ScopedKernelGate() {
    tl_gate = prev_;
  }

  ScopedKernelGate(const ScopedKernelGate &) = delete;
  ScopedKernelGate &operator=(const ScopedKernelGate &) = delete;

 private:
  std::string name_;
  GateState prev_;
};

// NOTE(ir/statements.h deliberately NOT gated): the adstack slot predicate
// there (is_vector_adstack_slot_dtype) only matters when an AdStackAllocaStmt
// with a tensor dtype survives scalarize; scalarize's own (gated) predicate
// already splits those stacks for suppressed kernels, so a suppressed kernel's
// post-scalarize IR carries no tensor-dt adstacks and the slot question never
// arises. Keeping statements.h pristine avoids recompiling its whole fan-out.
//
// The single predicate the gate family consults. True = this context must
// behave as if the whole vec-exempt env family were unset.
//  - QD_VEC_SELECTIVE=0: never (R3 global-switch semantics verbatim);
//  - selective on, no active scope: SUPPRESSED. Unscoped consumers (runtime
//    llvm_context get_data_type typing during launch/ret marshalling,
//    program-init struct layout) must see ONE process-default form, and the
//    scalar form is it - a "wide when unscoped" default leaked a vector-typed
//    vec3 into the ret path while the scoped kernel compiled scalar
//    (test_real_func_tuple_ret family, 4F). Under the selective gate the
//    process-wide default is scalar; only allowlisted reverse-kernel compile
//    scopes (and their self-contained modules) widen. Restriction this
//    imposes: an allowlisted kernel must not RETURN an exempt-class tensor
//    through the shared ret-marshalling path (none of the current allowlist
//    does - reverse kernels accumulate into .grad buffers, not rets).
//  - scope active and classifier said no (forward kernels, shuffle-class
//    reverse kernels, functions): suppressed.
inline bool suppressed_for_current_kernel() {
  if (!selective_mode_enabled()) {
    return false;
  }
  if (tl_gate.name == nullptr) {
    return true;
  }
  return !tl_gate.allow;
}

}  // namespace quadrants::lang::vecsel

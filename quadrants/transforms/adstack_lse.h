#pragma once

// P2b LSE-2 (§一百二十八; probes _probe/lse23 in mujoqo wt-lse23). IR-layer
// transform, env-gated OFF by default (QD_ADSTACK_LSE2), part of the
// offline-cache env fingerprint (analysis/offline_cache_util.cpp + python
// _fast_caching/config_hasher.py) because it changes the compiled binary.
//
// `adstack_ssa_relay` short-circuits AdStackLoadTopStmt sites that provably
// read back the value pushed by a dominating push in the same straight-line
// block window (the "load-top 常为刚 push 值的立即回读" class of the reverse
// replay, ~1.3k loads/world/launch on kinematics reverse per the A0 census):
// the load's uses are rewritten to the pushed SSA value directly, eliminating
// the device-memory round trip while leaving every push/pop/acc and the
// reverse-region adjoint wiring untouched. Runs at the tail of both compile
// paths that own adstack replay IR: offload_to_executable (kernel-level
// adstacks) and compile_function (function-level adstacks, inlined into
// kernels afterwards - the _kinematics_tree reverse_grad class).
//
// (LSE-3 is NOT a pass: QD_ADSTACK_LSE3 extends scalarize's
// is_vector_adstack_dtype keep-whole class to 1-D Tensor[3|4] x f32 tensor
// adstacks - see transforms/scalarize.cpp `is_lse3_adstack_dtype`.)

#include "quadrants/ir/ir.h"

namespace quadrants::lang::irpass {

// LSE-2: returns true if any load-top was relayed to its pushed value (IR modified).
bool adstack_ssa_relay(IRNode *root);

}  // namespace quadrants::lang::irpass

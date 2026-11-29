#pragma once

#include "quadrants/transforms/auto_diff/auto_diff_common.h"

namespace quadrants::lang {

class Block;

// Stage: Forward-state spill. Pre-MakeAdjoint passes that prepare the forward IR so the reverse pass can re-read the
// per-iteration values it needs.

// Hoist forward-pass SSA defs that the reverse pass will re-read (operands of non-linear ops, indices of GlobalPtr /
// ExternalPtr, range-for bounds, if conds) into AllocaStmt + LocalStore + LocalLoad. Demand-driven: defs no reverse
// formula reads stay in pure SSA form.
void promote_ssa_to_local_var(Block *block);

// Replace each AllocaStmt the reverse pass needs to read across iterations with an AdStackAllocaStmt + AdStackPushStmt
// / AdStackLoadTopStmt. The AllocaJudger (file-private) decides which allocas need the promotion.
// `tensor_promoted` (narrow-cost knife, optional out): set when a TENSOR-typed alloca got promoted - the
// §一百五十② operand_reads_target population. The scalar auto_diff branch consults it to arm the aggressive
// eliminate for exactly that population (kernels without a tensor-temp promotion keep the pre-fix pipeline).
void replace_local_var_with_stacks(Block *block, int ad_stack_size, bool *tensor_promoted = nullptr);


// Drop AdStackAllocaStmts whose pushed value is recomputable from already-stack-backed allocas + kernel args +
// constants + loop indices. Trades forward-pass adstack memory traffic for cloned arithmetic in the reverse scope,
// which `BackupSSA::generic_visit` synthesizes on demand via the shared RecomputableChainCloner. Must run after
// `replace_local_var_with_stacks` (so the analyzer sees the AdStack shape) and before `make_adjoint` (so the reverse
// pass is generated against the cleaned forward IR).
void eliminate_recomputable_ad_stack_pushes(Block *ib,
                                            const RecomputableChainAnalyzer::ExtConfig *ext_override = nullptr);

// Multi-push stack knife (QD_ELIM_MULTIPUSH=1, default off): per-push rematerialization for multi-body-push stacks
// whose shape is not a recurrence (no self-load): every load_top is rewritten to the SSA chain of its statically
// identifiable covering push and the stack is erased; stacks that fail the guard suite fall back to dead-push erase
// (unobserved body pushes removed, cutting stack traffic; reduction to a single body push re-enters the production
// knife on its next run). Runs after `eliminate_recomputable_ad_stack_pushes`; re-run that pass afterwards so
// reduced stacks are consumed. Returns true when the IR changed. `ext_override` (kin-tn-recover ③): the tn
// channel passes the BackupSSA-forced grammar so the knife's recompute verdicts cover extern-load / temp-remat
// chains.
bool eliminate_multipush_ad_stack_pushes(Block *ib,
                                         const RecomputableChainAnalyzer::ExtConfig *ext_override = nullptr);

// 循环携带复发体检测(tn 通道栈提升门): true iff some alloca's in-loop store value
// chain reads the same alloca directly or through a cycle of sibling allocas.
// Kernels without one keep the history-free stackless tn pipeline verbatim.
bool kernel_has_recurrence_alloca(Block *block);

// AD-IR-quality stage-0 (com_pos_mega D0 profile): demote AdStackAllocaStmts whose stack mechanism is dead weight
// back to plain AllocaStmt + LocalStore/LocalLoad. Eligibility: single body push executed at most once dynamically
// (no RangeFor/While/If container between the push and the IB root), every load_top dominated by that push (lexical
// approximation, same idiom as eliminate_recomputable_pushes), no return_ptr consumers. For such stacks the forward
// value never changes between the push and any reverse-side read, so read-back through the plain alloca is exactly
// equivalent to stack load_top - but the reverse kernel loses the whole-vector stack round-trip that, for wide
// tensor elements ([Tensor(102)] staging), scalarize explodes into per-component memory ops (the 406MB SPIR-V
// driver). Must run after `eliminate_recomputable_ad_stack_pushes` and before `make_adjoint`.
void demote_single_push_straight_line_stacks(Block *ib);

}  // namespace quadrants::lang

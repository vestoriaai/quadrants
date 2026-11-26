#include "quadrants/transforms/auto_diff/forward_state_spill.h"
#include "quadrants/transforms/auto_diff/ir_shaping.h"
#include "quadrants/transforms/auto_diff/make_adjoint.h"
#include "quadrants/transforms/auto_diff/make_dual.h"
#include "quadrants/transforms/auto_diff/post_adjoint_cleanup.h"
#include "quadrants/transforms/auto_diff/residual_plan.h"
#include "quadrants/transforms/auto_diff/validation.h"

#include <cstdlib>
#include <string>
#include <unordered_set>

#include "quadrants/ir/analysis.h"
#include "quadrants/ir/ir.h"
#include "quadrants/ir/transforms.h"
#include "quadrants/util/vec_selective.h"

namespace quadrants::lang {

namespace irpass {

void auto_diff(IRNode *root, const CompileConfig &config, AutodiffMode autodiff_mode, bool use_stack) {
  QD_AUTO_PROF;
  if (autodiff_mode == AutodiffMode::kReverse) {
    if (auto *root_block = root->cast<Block>()) {
      // Top-level range-fors at the kernel root become the offload-level loop. Walk each direct child once and refuse
      // cross-iteration global RAW on a needs_grad SNode before the AD transformation runs - any diagnostic from inside
      // `MakeAdjoint` would already point at the partially-rewritten reverse IR and be much harder to read. StructFor
      // offloads are out of scope: their loop variable is an SNode index produced by the runtime, not a user-controlled
      // integer arithmeticed against itself, so the `out[i-1]` shape this guard targets does not arise.
      for (auto &s : root_block->statements) {
        if (auto *rf = s->cast<RangeForStmt>())
          offload_level_global_cross_iter_raw_check(rf->body.get());
      }
    }
    regulate_tensor_typed_statements(root);

    // M1 tensor-AD channel (QD_TN_NATIVE, 素材-tensor-native-迁移评估 §2.2):
    // a per-kernel allowlisted reverse compile takes the stackless pipeline -
    // residual plan first (form feasibility + save-set decision), then
    // make_adjoint WITHOUT the adstack family (no promote_ssa_to_local_var /
    // replace_local_var_with_stacks / eliminate_recomputable: the plan is
    // recompute-all, history-free). Downstream, scalarize keeps exempt-class
    // tensor values whole (vec_selective.h arms the exempt family for this
    // scope), so the adjoint arithmetic reaches codegen in dense tensor form.
    // An infeasible plan falls back to the scalar channel verbatim with a loud
    // gap summary - the honest-gap mechanism of the M1 skeleton.
    // M2: the planner admits a second form (S2 row-structure: ≤2-level
    // world×row nesting with clean body); both forms take the same stackless
    // pipeline. Messages carry the kernel name (batch census consumes them).
    // M3: two rule narrowings - (f) in-place RMW loads whose primal value the
    // adjoint never consumes (routing-only: add/sub chains into store/atomic
    // val slots, dead loads) are admitted twin-free; (d) reduction-sink
    // forward atomics (atomic-add into a never-loaded slot, L[None]+= class)
    // are admitted (the reverse erases them and reads the uniform seed). The
    // form messages carry rmw=<routing count> / redsink=<sink count> side
    // accounts for the census; consumed RMW loads stay a gap
    // (inplace-global-rmw(needs-twin)) with the decision recorded in
    // plan.saves (the twin-emission surface for the M4 knife).
    // S4 (§一百三十七 裁决三件): ① deep-nesting depth cap lifted (tree-walk
    // form kS4TreeTensorRecompute - reverse_outer_loops + recursive
    // make_adjoint cover arbitrary depth mechanically); ② continue demotion
    // pre-pass (demote_loop_control_flow: skip-flag guard rewrite - the scalar
    // channel's replay-time continue skips whole adjoint sections, klevel
    // bare-tape red on kinematics_tree FREE bodies); ③ consumed-RMW poststate
    // precision (single-write slots whose stores share the loop-var coordinate
    // while the load reads a non-loop-var coordinate = parent-slot reads -
    // reverse re-execution reads the same value, twin-free, M0-same-path).
    bool tn_channel = vecsel::tn_native_for_current_kernel();
    {
      // [freejoint-adjoint] continue 消解双通道化(§一百五十一 末节⑤③ 定因修复):
      // 标量通道(adstack 重放)的裸 tape 实证 —— 重放期 continue 会把该迭代的
      // 伴随段整体跳过(kinematics_tree FREE 早退分支 g.qpos 列 0-6 恒零,
      // klevel 42/56)。S4② 消解件此前只在 tn 通道运行, 标量臂从未受益。
      // 现提升到通道判定之前: 两通道共享同一 skip-flag 守卫改写(前向语义
      // 逐位等价, 同条件同值序), 反向域由此获得与 M0 手写核 if-not-free
      // 同构的分段守卫。QD_DEMOTE_CONTINUE=0 回退(诊断/回退臂)。
      // demote bail(-1) 时: tn 臂保持 loop-control-flow 缺口(既有行为);
      // 标量臂同样保持(与修复前逐位一致 —— continue 原样留)。
      const char *demote_env = std::getenv("QD_DEMOTE_CONTINUE");
      const bool demote_enabled = !(demote_env != nullptr && std::string(demote_env) == "0");
      const std::string kname = vecsel::tl_gate.name != nullptr ? *vecsel::tl_gate.name : "?";
      const int demoted = demote_enabled ? tn::demote_loop_control_flow(root) : 0;
      if (demoted < 0) {
        if (tn_channel) {
          QD_WARN("[tn-native] kernel {}: continue demotion bailed (unsupported control-flow shape); "
                  "leaving the loop-control-flow gap in place",
                  kname);
        }
      } else if (demoted > 0) {
        QD_INFO("[freejoint-adjoint] kernel {}: demoted {} in-loop continue(s) to skip-flag guards{}",
                kname, demoted, tn_channel ? " (tn-native)" : " (scalar channel)");
      }
    }
    if (tn_channel) {
      const std::string kname = vecsel::tl_gate.name != nullptr ? *vecsel::tl_gate.name : "?";
      const tn::ResidualPlan plan = tn::plan_residual_materialization(root);
      const std::string side = std::string(" rmw=") + std::to_string(plan.n_rmw_routing) +
                               " poststate=" + std::to_string(plan.n_rmw_poststate) +
                               " redsink=" + std::to_string(plan.n_atomics_reduction_sink);
      if (!plan.tensor_feasible()) {
        QD_WARN("[tn-native] kernel {} falls back to the scalar AD channel: residual plan gaps: [{}]{}",
                kname, plan.gap_summary(), plan.saves.empty() ? "" : " (twin save-set decided)");
        tn_channel = false;
      } else if (plan.s1_feasible()) {
        QD_INFO("[tn-native] S1 tensor form: kernel={} loops={} branches={} tensor-allocas={} saves=0{} (recompute-all)",
                kname, plan.n_loops, plan.n_branches, plan.n_tensor_allocas, side);
      } else if (plan.form == tn::FormDecision::kS2RowTensorRecompute) {
        QD_INFO("[tn-native] S2 row tensor form: kernel={} loops={} nested={} depth={} branches={} tensor-allocas={} saves=0{} (recompute-all)",
                kname, plan.n_loops, plan.n_nested_loops, plan.max_loop_depth, plan.n_branches,
                plan.n_tensor_allocas, side);
      } else {
        QD_INFO("[tn-native] S4 tree tensor form: kernel={} loops={} nested={} depth={} branches={} tensor-allocas={} saves=0{} (layer-scheduled tree walk, recompute-all)",
                kname, plan.n_loops, plan.n_nested_loops, plan.max_loop_depth, plan.n_branches,
                plan.n_tensor_allocas, side);
      }
    }

    if (tn_channel) {
      // 嵌套外层循环跨体保态修复(§一百五十二 ⑤): the stackless recompute-all plan cannot
      // provide per-iteration history for values that a REVERSED NESTED loop consumes - the
      // forward replay leaves single-slot allocas (last-iteration values) and every BackupSSA
      // spill target is overwritten per forward iteration too. The S4-recompute grammar has no
      // answer for loop-carried RECURRENCES (the kinematics_tree jntadr cursor / xquat·xpos
      // per-joint mutations: pendula stacked-joint bodies, humanoid tn 52/56 - the reverse
      // scatter reads the stale cursor so the first stacked joint's qpos grad lands on the
      // second joint's slot). QD_TN_STACKS=0 restores the history-free tn pipeline (A/B arm);
      // the per-kernel gate and its ktime cost are documented at the fire site below.
      const char *tn_stacks_env = std::getenv("QD_TN_STACKS");
      const bool tn_stacks = !(tn_stacks_env != nullptr && std::string(tn_stacks_env) == "0");
      bool tn_stacks_effective = false;
      auto IB = identify_independent_blocks(root);
      reverse_outer_loops(root, IB);
      type_check(root, config);
      std::unordered_set<Block *> a83_processed;
      for (auto ib : IB) {
        bool a83_covered = a83_processed.find(ib) != a83_processed.end();
        for (Block *b = ib->parent_block(); !a83_covered && b != nullptr; b = b->parent_block()) {
          a83_covered = a83_processed.find(b) != a83_processed.end();
        }
        if (a83_covered) {
          QD_WARN("[a83] IB {:p} already covered by a processed IB; skipping", (void *)ib);
          continue;
        }
        a83_processed.insert(ib);
        if (tn_stacks) {
          // GATE: kernels WITHOUT a recurrence alloca (store-in-loop value chain reading the
          // same alloca directly or through a sibling cycle) keep the history-free stackless
          // pipeline verbatim - zero perturbation for the M2 default set. Kernels WITH one
          // take the scalar channel's stack prep; the ELIMINATE pass then strips the history
          // back off every push whose value the reverse can re-derive at its cursor, with
          // the BackupSSA-forced grammar (extern_load + temp_remat + pure_ops + loop_index -
          // the scalar channel's env-gated config keeps most pushes). The surviving stacks
          // are the recurrence history set; the tensor-form scalarize exemptions still
          // apply. Measured cost of the full prep on the kinematics reverse kernel (hum64):
          // 0.164ms -> ~9.5-10ms with the whole population stacked - the ktime gate
          // (≤0.25ms) is NOT met by the stack path (§一百五十二 ⑤ negative result, honest
          // record); the m0 handwritten arm stays the fast correct default.
          //
          // narrow-cost NEGATIVE RESULT (honest record, 2026-11-24): an S4-form-gated variant
          // of this gate (prep only on kS4TreeTensorRecompute, S2-row kernels excluded) was
          // tried and REVERTED - the transmission reverse is RED at klevel without the prep
          // (qpos[12] 26.37 vs FD 79.09; force-prep GREEN rel 9.6e-7; narrow probe
          // a1_klevel_tx) - the §一百五十三 nested-loop cross-body defect fires on the S2 row
          // form too, so the prep's cost on transmission (~0.10ms/launch quiet) is the price
          // of a real fix, not a narrowable over-arm. Also note: QD_TN_STACKS is NOT in the
          // codegen env fingerprint (offline_cache_util.cpp codegen_envs) - unfingerprinted
          // A/B arms alias cached binaries; klevel probes must use fresh cache dirs.
          // rec-narrow (correctness-cost narrowing knife, 2026-11-25): per-kernel prep
          // admission, §一百五十七 清单准入先例. _apply_ft's only recurrence alloca is the
          // dot-unroll accumulator - an iteration-local linear chain (add-only self cycle;
          // the muls consume the per-iteration jac temp, never the accumulator), so the
          // §一百五十三 stack prep is a wide arm here: with the prep fully disabled its tn
          // channel is klevel GREEN (hum NW=2, all keys ULP ≤1.2e-07, _probe/appft/
          // a0_klevel_ft) and the hum64 ADJ-window reverse drops ~0.18ms/rep (probe
          // _probe/rec). The true cursors keep the prep: transmission (rowcnt feeds
          // moment_colind scatter INDICES) and kinematics_tree (quat_mul chains) are klevel
          // RED without it (§一百五十七 ③ / §一百五十三) - list admission, not a rule change.
          // Note the sticky-bit surfaces (vecsel::mark_tn_stack_prep) un-arm for a skipped
          // kernel: safe since fcb4adca9 made the twin-tag consult unconditional (§一百六十).
          // QD_TN_REC_PREP_SKIP=0 restores the unconditional prep (rollback arm).
          //
          // M4 定向 twin 判负(如实, 三臂实测, 2026-11-25; §一百六十一 末节⑤"transmission
          // 更便宜正确形=twin 定向件"留刀收口——回收未成, 预备维持现产线形):
          //   ①单量保存集(rowcnt-only ad-stack, 免 promote): klevel RED —— qpos[12]
          //     26.37 与 noprep 缺陷签名逐位相同。反向的跨环重读面不止 rowcnt: alen
          //     伴随对 gear 组件读(前端 Tensor6 staging, 逐 actid 外部数据)等 10 处
          //     LocalLoad 被 BackupSSA 单槽溢出(QD_BACKUPSSA_TRACE: reco=0
          //     fail_at=LocalLoadStmt ×10 vs prep 臂 0; A0 解剖见 mujoqo _probe/twin/)。
          //   ②免 promote 的 judger 直判(26 栈=rowcnt+Tensor6+24×u1, 无配方):
          //     klevel GREEN(9.6e-7) 但 transmission 0.477/rep vs prep 0.293 —— 逆向
          //     回归。伴随侧逐消费者克隆链膨胀(CPU 标量化 242 vs 153 loads); promote
          //     的 spill 三元组在本核实际起反向 load-cache 作用。
          //   ③②+全套消除配方(DIE/eliminate(ext)/multipush 对, 与全套臂共享): 仍 26 栈
          //     幸存(旗标 cmp 链未被剥除, 与全套臂 27 栈幸存构成同), 0.426/rep, 距
          //     预注册门(residual ≤0.05/rep, 即绝对 ≤~0.094)差 4.5×。三臂均按
          //     "休眠机制不合入"纪律回退; 预备代价中 ~24×u1 cond 回放栈是既有机制下
          //     不可收窄的余项, 廉价正确形需新机制(cond 经旗标 store 链的 remat/前递)
          //     ——留下一刀, 不得以 judger/配方重排再试。
          //   同族休眠设计存档(判负×2, 设计未落地, 全文=§一百六十一 A1②):
          //     reset-store 形态准入(跨域复位/内层累加形态阻断)、线性消费规则
          //     (transformed-IR 汇聚位阻断)—— 均健全但零回收; 设计资产随
          //     mujoqo _probe/rec/ 存档。本块的复现臂=QD_TN_REC_PREP_SKIP=0。
          static const bool rec_prep_skip = [] {
            const char *env = std::getenv("QD_TN_REC_PREP_SKIP");
            return !(env != nullptr && std::string(env) == "0");
          }();
          const std::string kname2 = vecsel::tl_gate.name != nullptr ? *vecsel::tl_gate.name : "?";
          const bool prep_admitted =
              !(rec_prep_skip && vecsel::contains_name_token(kname2, "apply_ft"));
          if (kernel_has_recurrence_alloca(ib) && prep_admitted) {
            QD_INFO("[tn-native] kernel {}: recurrence alloca present - stack prep applied (nested-loop state fix)",
                    kname2);
            promote_ssa_to_local_var(ib);
            replace_local_var_with_stacks(ib, config.ad_stack_size);
            type_check(root, config);
            // kin-tn-recover ③ (§一百五十六): the spill pass's materialization rewrites leave the old
            // `MatrixPtrStmt(AdStackLoadTopStmt(stack, return_ptr=true), off)` statements DEAD in the IR (their only
            // user - the LocalLoad/LocalStore - was replaced by the full-tensor materialization / select+push
            // forms). The eliminate census then saw those dead MatrixPtrs as live return_ptr consumers and rejected
            // 17 kinematics stacks wholesale (dq_return_ptr_consumer). A DIE sweep before the knives drops the
            // corpses: 5 of the 17 become eliminable, 12 re-classify to the multipush domain (per-slot-store
            // select+push chains). QD_KINREC_PREDIE=0 restores the pre-fix IR verbatim (bisection arm).
            {
              const char *predie_env = std::getenv("QD_KINREC_PREDIE");
              if (!(predie_env != nullptr && std::string(predie_env) == "0")) {
                irpass::die(ib);
                type_check(root, config);
              }
            }
            {
              // kin-tn-recover ①+③ (§一百五十六): the tn channel now runs the eliminate knife with the
              // BackupSSA-forced grammar (extern_load + temp_remat + pure_ops + loop_index). The §一百五十二 ⑤
              // conservative fallback existed because the aggressive drop rewired load_tops onto chains whose
              // BackupSSA clone aborted (twin begin/end pointer identity broken by the bounds rewrite) and the
              // spill fallback read a stale single slot - the twin-lineage tag
              // (RangeForStmt::reverse_twin_source, set at MakeAdjoint clone time) keeps those clones alive, and
              // the aggressive arm re-adjudicated GREEN (kinematics klevel ULP, s2_nest truth gate, a1_stack
              // stacked-joint probe; 13->18 of 55 stacks eliminated). QD_ELIM_REMAT_EXT=0 keeps the skip arm;
              // QD_KINREC_ELIM_AGG=0 restores the conservative grammar (bisection).
              const char *elim_env = std::getenv("QD_ELIM_REMAT_EXT");
              if (!(elim_env != nullptr && std::string(elim_env) == "0")) {
                const char *agg_env = std::getenv("QD_KINREC_ELIM_AGG");
                const bool agg = !(agg_env != nullptr && std::string(agg_env) == "0");
                if (agg) {
                  RecomputableChainAnalyzer::ExtConfig ext(true, true);
                  ext.extern_load = true;
                  ext.temp_remat = true;
                  eliminate_recomputable_ad_stack_pushes(ib, &ext);
                  // kin-tn-recover ③: the multi-body-push population (post-DIE: the per-slot-store select+push
                  // chains + the branch-pair flags) never had the multipush knife run in this channel - the
                  // historical QD_ELIM_MULTIPUSH wiring only arms the SCALAR channel, so §一百五十三's "multipush
                  // 未收窄" was structural for the tn arm. Same pair-to-fixed-point protocol as the scalar channel,
                  // aggressive grammar threaded through (12 more stacks of 37 erased on kinematics; klevel ULP,
                  // s2_nest, a1_stack GREEN). The dead-push-erase sub-transform stays off - RED on this arm too
                  // (g_qpos NaN) under QD_ELIM_MULTIPUSH_DEADPUSH. QD_KINREC_MULTIPUSH=0 restores the
                  // single-knife arm.
                  const char *mp_env = std::getenv("QD_KINREC_MULTIPUSH");
                  if (!(mp_env != nullptr && std::string(mp_env) == "0")) {
                    for (int mp_iter = 0; mp_iter < 16; mp_iter++) {
                      bool a = eliminate_multipush_ad_stack_pushes(ib, &ext);
                      eliminate_recomputable_ad_stack_pushes(ib, &ext);
                      if (!a)
                        break;
                    }
                  }
                } else {
                  eliminate_recomputable_ad_stack_pushes(ib);
                }
              }
            }
            type_check(root, config);
            tn_stacks_effective = true;
            // kin-tn-recover: sticky per-kernel marker - the twin-tag consults and the whole-slot vec arm scope
            // their behavioral surface to exactly this population (every other kernel stays bit-identical to the
            // pre-recovery form; M2 auto-arm bitwise criterion).
            vecsel::mark_tn_stack_prep();
          } else if (std::getenv("QD_TN_REC_TRACE") != nullptr) {
            // rec-narrow: prep skipped for this kernel - either no recurrence alloca (the
            // stackless recompute-all contract already covers it) or the _apply_ft list
            // admission above. QD_TN_REC_TRACE=1 logs the skip arm.
            const std::string kname2 = vecsel::tl_gate.name != nullptr ? *vecsel::tl_gate.name : "?";
            QD_INFO("[tn-native] kernel {}: no stack prep (rec-narrow admission) - history-free tn pipeline",
                    kname2);
          }
        }
        make_adjoint(ib, tn_stacks_effective ? config.ad_stack_size : 0);
        type_check(root, config);
        backup_ssa(ib);
        coalesce_ad_stack_loads(ib);
        irpass::analysis::verify_if_debug(root, config);
      }
    } else if (use_stack) {
      auto IB = identify_independent_blocks(root);
      reverse_outer_loops(root, IB);

      // A83 defense-in-depth: processing an IB mutates its region in place
      // (adjoint code appended into walked blocks), so an IB that is the same
      // block as - or nested inside - an already-processed IB would walk
      // first-pass adjoint code (AdStackPopStmt) as if it were primal and hit
      // the missing visit(AdStackPopStmt) handler. Skip covered IBs loudly.
      std::unordered_set<Block *> a83_processed;
      for (auto ib : IB) {
        bool a83_covered = a83_processed.find(ib) != a83_processed.end();
        for (Block *b = ib->parent_block(); !a83_covered && b != nullptr; b = b->parent_block()) {
          a83_covered = a83_processed.find(b) != a83_processed.end();
        }
        if (a83_covered) {
          QD_WARN("[a83] IB {:p} already covered by a processed IB; skipping", (void *)ib);
          continue;
        }
        a83_processed.insert(ib);
        promote_ssa_to_local_var(ib);
        bool tensor_promoted = false;
        replace_local_var_with_stacks(ib, config.ad_stack_size, &tensor_promoted);
        type_check(root, config);

        // Drop AdStackAllocas whose pushed value is recomputable from already-stack-backed allocas + args + const +
        // loop-index. Trades forward-pass adstack memory traffic (one push + one load per iter per intermediate spill)
        // for cloned arithmetic in the reverse scope, which `BackupSSA::generic_visit` generates on demand via the same
        // RecomputableChainCloner path. Must run after `replace_local_var_with_stacks` (so the analyzer sees the
        // AdStackAlloca shape, not the alloca-with-store shape promote_ssa_to_local_var emits) and before
        // `make_adjoint` (so the reverse pass is generated against the cleaned forward IR with no spurious push/load
        // scaffolding).
        // A86 追踪四十八: 纯重放 tape + 原位覆写环境下, ArgLoad 叶子的反向
        // DAG 重执行会读到事后值(叶子合法性未覆盖跨 kernel 变异)——
        // QD_ELIM_RECOMPUTABLE=0 时跳过本 pass, 供诊断与健全性回归。
        {
          const char *elim_env = std::getenv("QD_ELIM_RECOMPUTABLE");
          if (!(elim_env != nullptr && std::string(elim_env) == "0"))
            eliminate_recomputable_ad_stack_pushes(ib);
        }
        // narrow-cost (correctness-cost narrowing knife, §一百五十② 宽臂代价回收):
        // kernels where a TENSOR-typed alloca got adstack-promoted (the operand_reads_target
        // MatrixPtr component-read population - tensor temps that were never promoted on the
        // pre-fix engine: _M / _apply_ft / equality_weld / next_position / equality_connect...)
        // take the DIE sweep + the production knife with the BackupSSA-forced grammar
        // (extern_load + temp_remat + pure_ops + loop_index - the kin-tn-recover ① grammar,
        // twin-lineage tag shared via RecomputableChainCloner::is_reverse_twin_of). The DIE
        // sweep drops the dead MatrixPtr(return_ptr) corpses the materialization rewrites
        // leave behind (the dq_return_ptr_consumer rejection class - M's two tensor stacks);
        // re-derivable stacks then take the remat-clone route (per-epoch recompute - the
        // §一百五十① correctness route). Kernels without a tensor-temp promotion keep the
        // conservative grammar verbatim (zero perturbation - the M2 default set's scalar
        // channel). QD_SCALAR_TENSORELIM=0 restores the conservative-only arm (rollback).
        //
        // NEGATIVE RESULT (honest record, 2026-11-24): the §一百五十六 ③ multipush pair
        // (eliminate_multipush_ad_stack_pushes + re-run, fixed point) is NOT in this recipe -
        // it HANGS the muscle reverse (a2-gate muscle child >25min inside one
        // launch_llvm_kernel; die+main arm completes and is bitwise-identical to the
        // rollback arm on all 9 keys). The multipush pair stays tn-channel-only.
        // QD_SCALAR_TENSORELIM_MP=1 opts back in (diagnostic only, do not ship).
        if (tensor_promoted) {
          const char *te_env = std::getenv("QD_SCALAR_TENSORELIM");
          if (!(te_env != nullptr && std::string(te_env) == "0")) {
            irpass::die(ib);
            type_check(root, config);
            RecomputableChainAnalyzer::ExtConfig ext(true, true);
            ext.extern_load = true;
            ext.temp_remat = true;
            eliminate_recomputable_ad_stack_pushes(ib, &ext);
            const char *mp_env = std::getenv("QD_SCALAR_TENSORELIM_MP");
            if (mp_env != nullptr && std::string(mp_env) == "1") {
              for (int mp_iter = 0; mp_iter < 16; mp_iter++) {
                bool a = eliminate_multipush_ad_stack_pushes(ib, &ext);
                eliminate_recomputable_ad_stack_pushes(ib, &ext);
                if (!a)
                  break;
              }
            }
          }
        }
        type_check(root, config);

        // Multi-push stack knife (QD_ELIM_MULTIPUSH=1, default off): M0 census showed the surviving multi-push
        // population is dominated by non-recurrence shapes (statically-covered reads of recomputable pushes).
        // Per-push remat erases whole stacks; the dead-push-erase sub-transform is separately gated
        // (QD_ELIM_MULTIPUSH_DEADPUSH=1, default OFF - corrupts gradients under the EXT production population,
        // see EliminateMultiPushStacks). Stacks reduced to single-push shape are consumed by re-running the
        // production knife; the pair iterates to a joint fixed point so cascades settle.
        {
          const char *mp_env = std::getenv("QD_ELIM_MULTIPUSH");
          if (mp_env != nullptr && std::string(mp_env) == "1") {
            for (int mp_iter = 0; mp_iter < 16; mp_iter++) {
              bool a = eliminate_multipush_ad_stack_pushes(ib);
              // Production knife consumes stacks reduced to single-push shape (void; runs to its own fixed point).
              eliminate_recomputable_ad_stack_pushes(ib);
              if (!a)
                break;
            }
            type_check(root, config);
          }
        }

        // AD-IR-quality stage-0: demote single-push straight-line stacks back to plain allocas. Stacks whose
        // per-iteration history machinery is provably dead weight (single dynamically-unique push, no conditional
        // re-execution, every load_top dominated by the push) are pure overhead for the reverse kernel - and for
        // wide tensor elements ([Tensor(102)] staging in the com_pos_mega chain) that overhead is the dominant
        // scalarize-explosion driver (406MB SPIR-V, spirv-cross pre-death). Env-gated OFF by default for the
        // stage-0 prototype; QD_DEMOTE_SINGLE_PUSH=1 enables.
        {
          const char *demote_env = std::getenv("QD_DEMOTE_SINGLE_PUSH");
          if (demote_env != nullptr && std::string(demote_env) == "1") {
            demote_single_push_straight_line_stacks(ib);
            type_check(root, config);
          }
        }

        make_adjoint(ib, config.ad_stack_size);
        type_check(root, config);
        backup_ssa(ib);
        // After MakeAdjoint emits the reverse-pass body, an outer-loop-invariant value pulled into the reverse
        // direction by `accumulate_unary_operand_checked` becomes a fresh `AdStackLoadTopStmt` per user-side use; in
        // straight-line unrolled IR those reads coalesce to one load per stack per block, which the dedicated pass
        // handles before the IR reaches `irpass::analysis::verify_if_debug`.
        coalesce_ad_stack_loads(ib);
        irpass::analysis::verify_if_debug(root, config);
      }
    } else {
      auto IB = identify_independent_blocks(root);
      reverse_outer_loops(root, IB);
      type_check(root, config);
      for (auto ib : IB) {
        make_adjoint(ib);
        type_check(root, config);
        backup_ssa(ib);
        coalesce_ad_stack_loads(ib);
        irpass::analysis::verify_if_debug(root, config);
      }
    }
  } else if (autodiff_mode == AutodiffMode::kForward) {
    // Forward mode autodiff
    Block *block = root->as<Block>();
    make_dual(block);
  }
  type_check(root, config);
  irpass::analysis::verify_if_debug(root, config);
}

}  // namespace irpass

}  // namespace quadrants::lang

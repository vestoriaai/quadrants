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
// M1 tensor-native form gate (QD_TN_NATIVE, 素材-tensor-native-迁移评估 §4.1):
// a SECOND per-kernel decision layered on the same RAII scope - a
// comma/colon-separated kernel-name whitelist whose REVERSE-mode compiles take
// the tensor-AD channel (auto_diff.cpp: stackless make_adjoint + residual
// materialization plan) and keep exempt-class tensor values whole through
// scalarize ("tensor form"). M1 shipped whitelist-mode (unset = empty = zero
// perturbation); M2 flips the default ON (unset = built-in batch-proven set,
// see tn_native_default_names; "off" restores the empty list verbatim). The
// env is read PER CALL on both ends (no static snapshot; LSE-2/§一百二十三
// per-call fingerprint discipline) because the offline-cache fingerprints hash
// the raw env per key computation and a mid-process flip must re-key, not
// alias.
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

// ---------------------------------------------------------------------------
// [row-map] int atomic claim-counter reset (make_adjoint, §一百六十二⑤① row-map
// knife, M4 family unlock). The equality×4 + friction_dof kernels claim efc
// rows via `efcid = atomic_add(nefc_out[w], n)` (serialized A-class row-order
// locks) and address every efc output slot with the returned base. The reverse
// kernel re-executes the claim in its forward replay (the twin consumes the
// value through an alloca -> int ad-stack), so without a reset the counter
// double-claims (+n/claim) and every cotangent scatter reads a +n·(pre-claims)
// shifted grad slot - the §一百六十二 ULP-confirmed +6/世界 offset (klevel
// dual-channel RED on both arms).
// Cure: zero the counter array once before the forward replay loop - claim
// order = program order under serialize=True, so the replay re-claims the
// exact forward rows. List admission (§一百六十一 per-kernel 清单准入先例):
// only these kernels' reverse compiles arm the reset; the collision/limit
// claim family (same disease, §一百四十五 class) joins by list extension after
// its own klevel gates. QD_ROWMAP=0 disables globally (rollback arm, and a
// cache-fingerprinted env: offline_cache_util.cpp codegen_envs).
inline const std::vector<std::string> &rowmap_reset_names() {
  static const std::vector<std::string> names = {
      "equality_connect",
      "equality_weld",
      "equality_joint",
      "equality_tendon",
      "friction_dof",
  };
  return names;
}

inline bool rowmap_reset_rule(const std::string &kernel_name) {
  for (const auto &a : rowmap_reset_names()) {
    if (contains_name_token(kernel_name, a)) {
      return true;
    }
  }
  return false;
}

// ---------------------------------------------------------------------------
// M1 tensor-native whitelist (QD_TN_NATIVE). Format: comma- or colon-separated
// engine-library kernel-name tokens, e.g. "QD_TN_NATIVE=subtree_com_init:cdof".
// Matching reuses the '_'-bounded token containment above, so "cdof" matches
// "_cdof_<hash>_0_reverse_grad" but not "_flex_face_kinematics_...". Parsed
// per call (compile-scope setup only, ~once per kernel compile): the value
// participates in both offline-cache fingerprints, so a flip mid-process
// re-keys the cache instead of aliasing a scalar-form binary under a
// tensor-form env.
//
// M2 默认开 (§一百三十四 M2 清单 ③): UNSET now resolves to the built-in
// batch-proven default set ("auto" semantics) - every listed kernel's reverse
// compile takes the tensor-AD channel with no env arming. The set contains
// exactly the kernels that passed the M2 batch gates (CPU three-model SHA
// bitwise + metal hum64 all-key adjudication + ktime not-worse + suites):
// S1 pure-element set (incl. the M1 first three) plus the S2 row-structure
// subset admitted by the v1 planner rule. Explicit values:
//   QD_TN_NATIVE=off|none|0  -> empty list (全关态, M1 zero-perturbation form;
//                                the A/B off arm and the off-state suites)
//   QD_TN_NATIVE=auto        -> the built-in default set (same as unset)
//   QD_TN_NATIVE=a:b,*       -> explicit list ("*" = every kernel, census arm)
// Fingerprint note: both ends hash the RAW env string. unset ("") and "off"
// hash differently though they resolve differently here - conservative
// re-key, never aliasing. A stale M1-wheel cache cannot alias either: the
// offline-cache key also carries the loaded-lib fingerprint, which changes
// with this wheel.
inline const std::vector<std::string> &tn_native_default_names() {
  // M2 batch-proven set (§一百三十五) + M3 gap-piece admissions (§一百三十六).
  // Red-light kernels drop out of THIS list (fallback stays available via
  // explicit listing) - the list is the default-on decision record.
  static const std::vector<std::string> names = {
      // ---- S1 pure-element (M1 first three + M2 wide-3/4 batch) ----
      "subtree_com_init",             // M1 首核 (vec3)
      "subtree_div",                  // M1 首核 (守卫除 vec3)
      "cdof",                         // M1 首核 (spatial_vector w6; window lift below)
      "zero_energy",                  // S1 fill
      "geom_local_to_global",         // S1 逐 geom
      "next_velocity",                // S1 积分
      "compute_damping_deriv",        // S1
      "cinert",                       // S1 逐体惯量 (mat3 部分保持标量 - exempt 只覆盖 1-D f32)
      "compute_body_inertial_frames", // S1
      "compute_body_matrices",        // S1
      "site_local_to_global",         // S1
      "qfrc_smooth",                  // S1 fill 类
      "zero_constraint_counts",       // S1 fill 类
      // ---- S2 row-structure (M2 v1 规则件: ≤2 层 world×行 + 张量算术) ----
      "flex_edges",                   // S2 行结构 (flex 族)
      "flex_nodes",                   // S2 行结构 (flex 族)
      "transmission_while_pw_spec",   // S2 行结构 (while 已预特化为两层 a3 形态)
      // ---- narrow-cost (correctness-cost narrowing knife) admission ----
      // apply_ft: §一百五十 klevel 双通道 GREEN (ULP ≤1.2e-07, _probe/appft/a0_klevel_ft) +
      // tn ktime 0.462->0.0033ms (139x); 复验于 kin-tn-recover 引擎 (klevel 双通道 GREEN,
      // 2026-11-24)。§一百五十 台账"入 tn 默认"从未落到本内置清单 (M4 候选悬置) - 本条
      // 即清单修复本身, 标量通道的 §一百五十② 宽臂代价 (per-launch ~2.5x) 由 tn 臂绕开。
      "apply_ft",
      // ---- M3 缺口件收编 (规划器 v2, §一百三十六; 双侧逐位+ktime+套件过门) ----
      "subtree_accumulate_vec3",           // [M3-1] RMW routing-only (伴随不消费原值, twin-free)
      "subtree_accumulate_vec10_skiproot", // [M3-1] 同上 (vec10, 窗外部分标量化同 cinert 例)
      "next_time",                         // [M3-1] RMW routing-only (int 溢位置位/时间步进)
      "loss_terminal",                     // [M3-2] 归约汇收 atomics (L[None]+= 类, 反向擦除+均匀种子)
      // ---- next_position 准入 (§一百六十六 REV 残余终盘 A1-③): M3 红灯复核转绿 ----
      // M3 红灯(§一百三十七: T≥2 多发射 collect-zero ULP 级联, rel_p95~1e-6)在现引擎
      // (06df7aee = rt-if 构建时序/s2n 孪生标签/multipush tn 接线/row-map 之后)不再复现:
      // klevel 单发射双通道 1 ULP 级一致(a0_klevel_np, f64 转录真值; 双臂共同的
      // in-place post-state 读语义 = §一百三十七 既有记录, 非通道缺陷)+e2e CPU 三模型
      // T∈{1,2,3,4,5} 全键逐位(仅 g.dof_damping 噪声带宽, gate_np_tn)。ktime 0.119→
      // 0.022ms/rep(5.4×)。回退臂: QD_TN_NATIVE=<清单不含 next_position>。
      "next_position",
      // ---- equality×3 准入 (§一百七十 挂账总清理刀, L1212 weld-tn 红灯兑现):
      // 红灯根因(int atomic 行认领反向重放 +6 行偏移)已由 row-map 刀(§一百六十三,
      // QD_ROWMAP 默认开)治愈; 清单准入门 2026-11-27 全过(engine 2be390101 线):
      // (a) klevel 双通道 GREEN×{weld,connect,joint}×{off,tn} 活验
      //     (_probe/weldtn/a0_klevel_weld + _probe/rowmap/a1_family_klevel,
      //     f64-FD 真值 ULP 带); (b) ktime not-worse(ADJ med 34.593 vs 35.242
      //     ms/rep, 发射恒等 2282/rep, _probe/weldtn/a1_ktime_eq); (c) e2e FD
      //     逐位: a4_weld_fd off/tn CONSISTENT + a3_family_fd weld 4.599e-4 /
      //     connect 3.743e-5(=§一百六十四 锚逐字), joint_2s 6.460e-4 = off 臂
      //     同值(预存 FD 地板, §一百六十三 记录逐字); (d) 三套件 eq-trio 臂
      //     (QD_TN_NATIVE=equality_weld:equality_connect:equality_joint)结果见
      //     台账 §一百七十。准入语义与显式 env 臂恒等(unset→本清单同谓词;
      //     unset/explicit 指纹异键保守 re-key)。回退臂: QD_TN_NATIVE=off 或
      //     <不含本三名>清单。equality_tendon 不入: tn 臂 klevel RED 残白
      //     (行内 nv 第二分量丢失 max_rel 0.499, §一百六十三 独立缺陷, 台账
      //     总册 #32 仍活)。
      "equality_weld",
      "equality_connect",
      "equality_joint",
      // ---- kinematics_tree 准入 (s4guard 刀, §一百六十五 判负基线翻案):
      // 判负基线(栈提升形 ~3.0ms/rep CPU ADJ 窗税)的机理根因 = 动态嵌套关节环的
      // 真实型循环携带历史(stackless recompute-all 无法服务; IR 证据链+knockout
      // 见 _probe/s4guard/)。内核侧治愈 = 关节段静态展开(mujoqo smooth.py 同刀,
      // QD_KIN_UNROLL=0 回退): 反向落 S2 行形式 stackless, 栈提升自动退出,
      // klevel 全绿(humanoid CPU stk/tn vs m0 max_rel 1.1e-07 + metal 1.5-2.6e-07
      // ULP 带; pendula 全 spec 形 stk vs tn 9.8e-08 + device-FD 哨兵带)。
      // ktime(hum64 T=3): metal kin_rev 0.474→0.192ms/rep, CPU 0.461→0.213
      // (双 arch 快于 M0 手写)。回退臂: QD_TN_NATIVE=<不含本名>清单 或
      // QD_KIN_UNROLL=0(动态环 + §一百五十三 栈提升, 数值同绿)。
      "kinematics_tree",
  };
  // 刻意不入默认 (缺口/红灯记录, 详见台账 §一百三十五/§一百三十六):
  // [状态刷新 §一百六十六 收官梳理刀] 历史红灯项 next_position (M3 逐位门红灯,
  // T≥2 ULP 级联 rel_p95~1e-6) 已由 §一百六十六 A1-③ 复门转绿准入; apply_ft
  // 已由 narrow-cost 刀清单准入 (见上方条目) —— 两名不再列于本"不入默认"段。
  // [状态刷新 §一百七十 挂账总清理刀] equality_weld/connect/joint 三核准入
  // (row-map 后 klevel 双通道转绿+本刀门全过, 见上方条目); equality_tendon
  // 仍不入默认(tn 残白 RED, 台账总册 #32)。
  // 仍不入默认: kern 闭包核 (consumed RMW → twin 件判定已入 saves[]);
  // equality_tendon/friction_tendon (planner 已放行汇收形, tendon tn 残白
  // 未修=总册 #32); friction_dof (深嵌套); _M/tendon_armature/flex_face_kinematics
  // (while); flex_vertices (深度 ≥3)。
  // [状态刷新 s4guard 刀] kinematics_tree 已准入(见上方条目; §一百六十五 判负
  // 基线=栈提升形 3.15ms CPU 税, 由内核静态展开翻案)。
  return names;
}

inline bool tn_native_name_listed(const std::string &kernel_name) {
  const char *env = std::getenv("QD_TN_NATIVE");
  const std::string list(env == nullptr ? "auto" : env);
  if (list.empty() || list == "off" || list == "none" || list == "0") {
    return false;
  }
  const bool use_default = list == "auto";
  std::size_t pos = 0;
  while (pos <= list.size()) {
    std::size_t end = list.find_first_of(",:", pos);
    if (end == std::string::npos) {
      end = list.size();
    }
    if (end > pos) {
      const std::string token = list.substr(pos, end - pos);
      if (token == "*" || contains_name_token(kernel_name, token)) {
        return true;
      }
    }
    pos = end + 1;
  }
  if (use_default) {
    for (const auto &a : tn_native_default_names()) {
      if (contains_name_token(kernel_name, a)) {
        return true;
      }
    }
  }
  return false;
}

// M2 exempt-window lift for tn-armed kernels: the tensor form of a listed
// kernel keeps exempt-class values whole, and cdof's spatial_vector operands
// are width 6 - beyond the default [3,4] window. Rather than requiring the
// global QD_VEC_EXEMPT_MAXW env (M1's armed protocol), the per-kernel tn bit
// lifts the window max to at least 6 for THAT kernel's compile only (see
// tn_native_exempt_width_lift below, defined after the gate predicates).
// The lift is a pure function of the two fingerprinted envs (QD_TN_NATIVE
// raw + QD_VEC_EXEMPT_MAXW raw), so cache keys stay sound without new
// entries.

// Per-thread compile context. `name` aliases the RAII object's owned copy.
struct GateState {
  const std::string *name{nullptr};
  bool reverse_mode{false};
  bool allow{false};
  // M1 tensor-native form bit: reverse-mode compile of a QD_TN_NATIVE-listed
  // kernel. Consulted by the tensor-AD channel (auto_diff.cpp), the scalarize
  // exempt arm and the SPIR-V wide value class.
  bool tn_native{false};
  // kin-tn-recover (§一百五十六): sticky per-kernel bit - the tn channel's nested-loop-state stack prep FIRED
  // for this kernel (recurrence alloca present). Scopes the recovery's behavioral surface (twin-tag consults in
  // the remat cloner / adjoint-slot home, whole-tensor vec slots) to exactly the prep population, so every other
  // kernel - including the tn-native default list - stays bit-identical to the pre-recovery form (M2 gate
  // criterion). Set from auto_diff.cpp once the prep applies; the ScopedKernelGate scope keeps it per-kernel.
  bool tn_stack_prep{false};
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
    tl_gate.tn_native = reverse_mode && tn_native_name_listed(name_);
    // Reverse-only targeting: the S0/R3 labels are reverse-kernel ratios, and
    // forward compiles of the same names feed the vfd shadow chain whose CPU
    // wall the wide window measurably hurts (§九十) - keep them scalar.
    // A tensor-native-armed kernel ALSO opens the vec-exempt window for its
    // reverse compile: the tensor form needs exempt-class values kept whole,
    // and the tn bit is strictly stronger than the latency-chain allowlist.
    tl_gate.allow = reverse_mode && (latency_chain_rule(name_) || tl_gate.tn_native);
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

// The M1 form-bit predicate: true only inside a reverse-mode compile scope of
// a QD_TN_NATIVE-listed kernel. Unscoped consumers (runtime marshalling,
// program init) always see scalar, same contract as the exempt family's
// process default.
inline bool tn_native_for_current_kernel() {
  return tl_gate.tn_native;
}

// kin-tn-recover: mark / query the per-kernel stack-prep bit (see GateState::tn_stack_prep).
inline void mark_tn_stack_prep() {
  tl_gate.tn_stack_prep = true;
}
inline bool tn_stack_prep_for_current_kernel() {
  return tl_gate.tn_stack_prep;
}

// M2 exempt-window lift for tn-armed kernels (see the block comment at the
// whitelist): cdof's spatial_vector width 6 rides the per-kernel tn bit, no
// global QD_VEC_EXEMPT_MAXW arming needed. Consumers: exempt_window_max_width
// (transforms/scalarize.cpp) and codegen_vec_exempt_max_width
// (codegen/codegen_utils.h) - both take max(env, lift).
inline int tn_native_exempt_width_lift() {
  return tn_native_for_current_kernel() ? 6 : 0;
}

}  // namespace quadrants::lang::vecsel

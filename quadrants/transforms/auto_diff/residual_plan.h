#pragma once

// M1 残差物化规划器 v0 → M2 v1 — 骨架 + S1 规则表 + S2 行结构规则件
// (素材-tensor-native-迁移评估.md §2.2 "唯一需新 AD 通道", §一百三十三.4;
//  §一百三十四 M1 骨架, M2 = S2 行结构窄化 + in-place RMW 安全件)。
//
// 角色定位: tensor-AD 通道里 make_adjoint 的前置规划步。它对 pre-AD 前向 IR
// 做形态分类, 决定反向核的信息来源:
//
//   - kS1TensorRecompute: 无跨元素依赖的纯元素映射。反向 = make_adjoint 单语句
//     伴随公式 + BackupSSA 反向域重计算(从 args/loop-index 重算中间量), 保存集
//     为空 —— 不需要 adstack 历史, 也不需要残差 twin。这是本骨架已支持的
//     最简形态("稠密元素并行伴随")。
//   - kS2RowTensorRecompute (M2 新增): 行结构窄化形态 —— 循环嵌套至多两层
//     (外层 world/网格分区 × 内层行循环), 体内张量算术、无历史、无 atomics、
//     无 while、无 in-place RMW。反向同走 stackless 通道(外层由
//     reverse_outer_loops 逆序, 内层由 make_adjoint 逆序; 伴随按行重计算)。
//   - kScalarStackFallback: 其余形态(归约/动态界/树/while/in-place)。
//     回退既有标量通道(adstack 重放), QD_WARN 携带缺口计数 —— 这就是
//     "诚实缺口清单"机制: 规划器拒绝的原因即 M3+ 要补的模板件。
//
// 五件套模板规则表(M0 手写核语义结构 → 生成规则 → v1 状态):
//
//   | 模板件 (M0 手写核, smooth.py) | 规划器规则(IR 形状) | 生成属主 | v1 |
//   |---|---|---|---|
//   | 1. collect-zero(输出槽伴随 = load .grad 入局部 bar, 槽写 0) | 所有形态通用: adjoint 槽零初始化+首读收集 | make_adjoint adjoint() 既有 | ✅(S1/S2 已覆盖) |
//   | 2. 两笔父贡献(mul_quat u-bar 先, rot q-bar 后 —— 一槽多读者定序) | S4 树: 循环内对同槽跨迭代 RMW(parent 槽读改写) | 残差 twin + 层调度(未建) | ❌ 缺口(in-place RMW 件) |
//   | 3. normalize-bar(div 先, length 后双笔) | S1: 元素内 unary 链, make_adjoint 公式直出 | make_adjoint 既有公式 | ✅ |
//   | 4. axis_angle-bar((−cbar·sin t)/2 ⊕ (sbar·cos t)/2) | 同上 | 同上 | ✅ |
//   | 5. qpos0 行广播归约(w%shape[0] 跨世界碰撞 → twin 暂存 + 专用归约核) | S2/S3: 广播散射归约(动态索引 store/atomic) | twin 暂存发射(未建) | ❌ 缺口 |
//
// 判定规则(v1, 保守; 对象 = 进 auto_diff 时的 pre-AD IR, 即 reverse_segments
// 与 regulate_tensor_typed_statements 之后):
//   (a) 无 WhileStmt(S4 while 步进);
//   (b) 循环嵌套深度 ≤ 2(v0 一律拒嵌套; v1 窄化 —— 外层 world/网格分区 ×
//       内层行循环的两层形态入 S2, 深度 ≥3 仍拒);
//   (c) 无跨迭代局部累加器(循环外定义的 alloca 在循环体内读+写 —— 需历史;
//       循环体内定义的 alloca 是每迭代临时量, 不设限);
//   (d) 前向体内无 AtomicOpStmt(S2/S3 scatter/累加, 需行分区前移;
//       注意伴随发射期的 .grad atomics 不在前向 IR, 不在本规则面内);
//   (e) 无循环内 continue/break 控制流(残缺信息类);
//   (f) [M2 新增] 无 in-place 全局 RMW: 任一全局槽(external arg 或 SNode)
//       既被 global load 又被 global store/atomic(核内全程, arg 级保守判定
//       —— 同 arg 的不同 index 表达式无法静态证不相交即视为可叠)。
//       这是 recompute-all 通道的根本安全件: 反向域重执行 global load 读到的
//       是 POST-state, 凡前向在核内改写过的槽, 重计算值 ≠ 前向捕获值(A86
//       追踪四十八 ArgLoad 事后值同机理)。树累加族(subtree_accumulate:
//       x[pid]+=x[bodyid])与 next_time 的 in-place 状态链都落此缺口 ——
//       它们需要的是残差 twin 保存集(M3 件), 不是本通道能安全窄化的对象。
// IfStmt(逐元素分支, 如 cdof 的关节类型分派)不设限 —— 每元素自走分支, 与
// 元素并行正交。
//
// 保存集接口(S3/S4 预留): ResidualPlan::saves 将承载 "中间量 → 全局 twin 槽
// (level,body,world) 布局" 决策 —— 与 eliminate_recomputable 的对偶(该 pass
// 决定什么可以不存, 规划器决定什么必须存)。v1 对 S1/S2 恒空。

#include <algorithm>
#include <string>
#include <vector>

#include "quadrants/ir/ir.h"
#include "quadrants/ir/statements.h"
#include "quadrants/ir/visitors.h"

namespace quadrants::lang::irpass::tn {

enum class FormDecision {
  kScalarStackFallback,   // 标量通道(既有 adstack 重放管线, 零行为差)
  kS1TensorRecompute,     // tensor 通道: stackless make_adjoint + 反向域重计算
  kS2RowTensorRecompute,  // M2 行结构: ≤2 层循环(world×行)+张量算术, stackless
};

struct ResidualPlan {
  FormDecision form = FormDecision::kScalarStackFallback;

  // 缺口计数(诚实缺口清单: 任一 >0 即回退原因)。
  int n_while_loops = 0;          // S4 while 步进形态
  int n_deep_nested_loops = 0;    // 深度 ≥3 的循环实例(S2 窄化外仍拒的嵌套)
  int n_loop_carried_locals = 0;  // 跨迭代局部累加器(需历史)
  int n_forward_atomics = 0;      // 前向 scatter/累加(S3 行分区前移件)
  int n_loop_control_flows = 0;   // 循环内 continue/break
  int n_inplace_global_rmw = 0;   // [M2] 全局槽既读又写(recompute 读 post-state)

  // 侧账(非缺口, 供 QD_INFO/探针对账)。
  int n_loops = 0;             // 循环总数(元素网格面)
  int n_nested_loops = 0;      // 嵌套循环实例总数(深度 ≥2, 信息账; 缺口看 ≥3)
  int max_loop_depth = 0;      // 最大循环嵌套深度
  int n_branches = 0;          // IfStmt 数(逐元素分支, 允许)
  int n_tensor_allocas = 0;    // TensorType 局部槽(tensor 伴随 alloca 面)

  // 保存集(S3/S4 预留): 中间量 → twin 槽决策。S1/S2 恒空(recompute-all)。
  struct SaveSetEntry {
    Stmt *primal = nullptr;  // 被物化的前向量
    DataType dtype;          // twin 槽 dtype
    std::string layout_note;  // 布局注记(如 "(level,body,world)")
  };
  std::vector<SaveSetEntry> saves;

  bool s1_feasible() const {
    return form == FormDecision::kS1TensorRecompute;
  }
  bool tensor_feasible() const {
    return form == FormDecision::kS1TensorRecompute || form == FormDecision::kS2RowTensorRecompute;
  }

  // 人类可读缺口清单(QD_WARN 用), 空串 = 无缺口(可行)。
  std::string gap_summary() const;
};

namespace detail {

inline bool is_loop_stmt(Stmt *s) {
  return s->is<RangeForStmt>() || s->is<StructForStmt>() || s->is<WhileStmt>();
}

// alloca 是否定义于 block 内(含嵌套 block)—— "循环体内定义" = 每迭代临时量。
inline bool defined_in_block(Stmt *stmt, Block *block) {
  for (Block *b = stmt->parent; b != nullptr; b = b->parent_block()) {
    if (b == block) {
      return true;
    }
  }
  return false;
}

// 全局槽键: external ndarray 参数(arg 序号)或 SNode(训练场 L[None] 类)。
// arg 级保守 —— 同 arg 的不同 index 表达式无法静态证不相交, 一律视为可叠。
struct GlobalSlotKey {
  bool is_arg;
  int id;
  bool operator==(const GlobalSlotKey &o) const {
    return is_arg == o.is_arg && id == o.id;
  }
};

inline bool global_slot_of(Stmt *ptr, GlobalSlotKey *out) {
  // external_ptr $argaddr → arg N; GlobalPtrStmt → snode。
  if (auto *ext = ptr->cast<ExternalPtrStmt>()) {
    if (auto *arg = ext->base_ptr->cast<ArgLoadStmt>()) {
      if (arg->is_ptr && !arg->arg_id.empty()) {
        *out = GlobalSlotKey{true, arg->arg_id[0]};
        return true;
      }
    }
    return false;  // 非 arg 基指针(global tmp 等): 不入 RMW 键(前向罕见)
  }
  if (auto *gp = ptr->cast<GlobalPtrStmt>()) {
    if (gp->snode != nullptr) {
      *out = GlobalSlotKey{false, gp->snode->id};
      return true;
    }
  }
  return false;
}

// 计划期 walker: BasicStmtVisitor 的容器访问不落入泛型 visit(Stmt*)(见
// basic_stmt_visitor.cpp —— 容器只做 preprocess+递归体), 循环/分支必须各自
// override 才能被计划器看见。叶子语句(atomic/alloca/控制流)走泛型 visit。
class PlanWalker : public BasicStmtVisitor {
 public:
  using BasicStmtVisitor::visit;

  int loop_depth = 0;
  ResidualPlan *plan;
  std::vector<GlobalSlotKey> loaded_slots;
  std::vector<GlobalSlotKey> stored_slots;

  explicit PlanWalker(ResidualPlan *p) : plan(p) {
    allow_undefined_visitor = true;
    invoke_default_visitor = true;
  }

  void visit(Stmt *stmt) override {
    if (auto *atom = stmt->cast<AtomicOpStmt>()) {
      plan->n_forward_atomics += 1;
      // atomic 本身即"既读又写"的全局 RMW(前向散射累加): 除 atomics 缺口
      // 外, 其 dest 槽同样入 RMW 键集合(不可被 recompute 安心重读)。
      GlobalSlotKey key;
      if (global_slot_of(atom->dest, &key)) {
        stored_slots.push_back(key);
        loaded_slots.push_back(key);
      }
    } else if (stmt->is<AllocaStmt>()) {
      if (stmt->ret_type.ptr_removed()->is<TensorType>()) {
        plan->n_tensor_allocas += 1;
      }
    } else if (auto *ld = stmt->cast<GlobalLoadStmt>()) {
      GlobalSlotKey key;
      if (global_slot_of(ld->src, &key)) {
        loaded_slots.push_back(key);
      }
    } else if (auto *st = stmt->cast<GlobalStoreStmt>()) {
      GlobalSlotKey key;
      if (global_slot_of(st->dest, &key)) {
        stored_slots.push_back(key);
      }
    } else if (stmt->is<ContinueStmt>() || stmt->is<WhileControlStmt>()) {
      if (loop_depth > 0) {
        plan->n_loop_control_flows += 1;
      }
    }
  }

  void count_loop_body(Block *body) {
    // 第一触分类(A65 同款思想, 程序序): 循环体内既读又写的"外部 alloca"即
    // 跨迭代状态; 体内定义的 alloca 是每迭代临时量。LocalLoad/LocalStore
    // 是叶子语句, 泛型 walker 可见。
    std::vector<Stmt *> stmts;
    {
      StmtCollector collector(&stmts, body);
      body->accept(&collector);
    }
    std::vector<Stmt *> ext_loads;
    std::vector<Stmt *> ext_stores;
    for (Stmt *s : stmts) {
      if (auto *ld = s->cast<LocalLoadStmt>()) {
        if (ld->src != nullptr && ld->src->is<AllocaStmt>() && !defined_in_block(ld->src, body)) {
          ext_loads.push_back(ld->src);
        }
      } else if (auto *st = s->cast<LocalStoreStmt>()) {
        if (st->dest != nullptr && st->dest->is<AllocaStmt>() && !defined_in_block(st->dest, body)) {
          ext_stores.push_back(st->dest);
        }
      }
    }
    for (Stmt *ld : ext_loads) {
      for (Stmt *st : ext_stores) {
        if (ld == st) {
          plan->n_loop_carried_locals += 1;
          break;
        }
      }
    }
  }

  void visit(RangeForStmt *for_stmt) override {
    enter_loop(for_stmt);
    for_stmt->body->accept(this);
    exit_loop(for_stmt);
  }

  void visit(StructForStmt *for_stmt) override {
    enter_loop(for_stmt);
    for_stmt->body->accept(this);
    exit_loop(for_stmt);
  }

  void visit(WhileStmt *stmt) override {
    enter_loop(stmt);
    plan->n_while_loops += 1;
    stmt->body->accept(this);
    exit_loop(stmt);
  }

  void visit(IfStmt *if_stmt) override {
    plan->n_branches += 1;
    if (if_stmt->true_statements)
      if_stmt->true_statements->accept(this);
    if (if_stmt->false_statements)
      if_stmt->false_statements->accept(this);
  }

 private:
  void enter_loop(Stmt *loop) {
    plan->n_loops += 1;
    if (loop_depth > 0) {
      plan->n_nested_loops += 1;
      if (loop_depth + 1 >= 3) {
        plan->n_deep_nested_loops += 1;
      }
    }
    loop_depth += 1;
    plan->max_loop_depth = std::max(plan->max_loop_depth, loop_depth);
    count_loop_body(loop_body_of(loop));
  }
  void exit_loop(Stmt *) {
    loop_depth -= 1;
  }

  static Block *loop_body_of(Stmt *loop) {
    if (auto *rf = loop->cast<RangeForStmt>())
      return rf->body.get();
    if (auto *sf = loop->cast<StructForStmt>())
      return sf->body.get();
    if (auto *wf = loop->cast<WhileStmt>())
      return wf->body.get();
    return nullptr;
  }

  // 叶子收集器(体扫描用; 不含容器 —— LocalLoad/LocalStore/控制流是叶子)。
  class StmtCollector : public BasicStmtVisitor {
   public:
    using BasicStmtVisitor::visit;
    std::vector<Stmt *> *out;
    explicit StmtCollector(std::vector<Stmt *> *o, Block *) : out(o) {
      allow_undefined_visitor = true;
    }
    void visit(Stmt *stmt) override {
      out->push_back(stmt);
    }
  };
};

}  // namespace detail

// 对 pre-AD 根 IR(进 auto_diff 时的形态)做残差物化规划。纯函数、无 IR 变更。
inline ResidualPlan plan_residual_materialization(IRNode *root) {
  ResidualPlan plan;
  detail::PlanWalker walker(&plan);
  root->accept(&walker);
  // (f) in-place 全局 RMW: 读键 ∩ 写键(arg 级保守)。
  for (const auto &ld : walker.loaded_slots) {
    for (const auto &st : walker.stored_slots) {
      if (ld == st) {
        plan.n_inplace_global_rmw += 1;
        break;
      }
    }
  }
  const bool clean = plan.n_while_loops == 0 && plan.n_deep_nested_loops == 0 &&
                     plan.n_loop_carried_locals == 0 && plan.n_forward_atomics == 0 &&
                     plan.n_loop_control_flows == 0 && plan.n_inplace_global_rmw == 0;
  if (clean) {
    plan.form = (plan.max_loop_depth <= 1) ? FormDecision::kS1TensorRecompute
                                           : FormDecision::kS2RowTensorRecompute;
  }
  return plan;
}

inline std::string ResidualPlan::gap_summary() const {
  if (tensor_feasible()) {
    return "";
  }
  std::string out;
  auto append = [&out](const char *what, int n) {
    if (n > 0) {
      if (!out.empty()) {
        out += "; ";
      }
      out += std::string(what) + " x" + std::to_string(n);
    }
  };
  append("while-loops(S4)", n_while_loops);
  append("deep-nested-loops(S2+)", n_deep_nested_loops);
  append("loop-carried-locals(history)", n_loop_carried_locals);
  append("forward-atomics(S3)", n_forward_atomics);
  append("loop-control-flow", n_loop_control_flows);
  append("inplace-global-rmw(needs-twin)", n_inplace_global_rmw);
  return out;
}

}  // namespace quadrants::lang::irpass::tn

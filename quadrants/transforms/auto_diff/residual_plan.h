#pragma once

// M1 残差物化规划器 v0 → M2 v1 → M3 v2 — 骨架 + S1/S2 规则表 + S2 行结构件
// + [M3] RMW 必要性分析件(twin 判定) + atomics 归约汇收件
// (素材-tensor-native-迁移评估.md §2.2 "唯一需新 AD 通道", §一百三十三.4;
//  §一百三十四 M1 骨架, §一百三十五 M2 行结构窄化+RMW 安全件, §一百三十六 M3)。
//
// 角色定位: tensor-AD 通道里 make_adjoint 的前置规划步。它对 pre-AD 前向 IR
// 做形态分类, 决定反向核的信息来源:
//
//   - kS1TensorRecompute: 无跨元素依赖的纯元素映射。反向 = make_adjoint 单语句
//     伴随公式 + BackupSSA 反向域重计算(从 args/loop-index 重算中间量), 保存集
//     为空 —— 不需要 adstack 历史, 也不需要残差 twin。这是本骨架已支持的
//     最简形态("稠密元素并行伴随")。
//   - kS2RowTensorRecompute (M2): 行结构窄化形态 —— 循环嵌套至多两层
//     (外层 world/网格分区 × 内层行循环), 体内张量算术、无历史、无 while、
//     无 in-place RMW。反向同走 stackless 通道(外层由 reverse_outer_loops
//     逆序, 内层由 make_adjoint 逆序; 伴随按行重计算)。
//   - [M3] in-place RMW 窄化: v1 的规则 (f) 一律拒; v2 拆分为逐 load 的
//     **必要性分析** —— "反向重算是否需要该 load 的前向原值?" 不需要的
//     (routing-only) 直接放行(twin-free), 需要的(consumed)保留为缺口
//     inplace-global-rmw(needs-twin) 并把决策写入 saves[](twin 发射面,
//     与 S4 层调度件同为第二刀 kinematics 自动版的输入)。树累加族
//     (subtree_accumulate: x[pid]+=x[bodyid], 伴随=纯 cotangent 路由)与
//     next_time 状态链(int 溢位置位/时间步进)都落 routing-only 侧。
//   - kScalarStackFallback: 其余形态(归约散射/动态界/树/while/consumed RMW)。
//     回退既有标量通道(adstack 重放), QD_WARN 携带缺口计数 —— 这就是
//     "诚实缺口清单"机制: 规划器拒绝的原因即 M4+ 要补的模板件。
//
// 五件套模板规则表(M0 手写核语义结构 → 生成规则 → v2 状态):
//
//   | 模板件 (M0 手写核, smooth.py) | 规划器规则(IR 形状) | 生成属主 | v2 |
//   |---|---|---|---|
//   | 1. collect-zero(输出槽伴随 = load .grad 入局部 bar, 槽写 0) | 所有形态通用: adjoint 槽零初始化+首读收集 | make_adjoint adjoint() 既有 | ✅(S1/S2/RMW-routing 已覆盖) |
//   | 2. 两笔父贡献(mul_quat u-bar 先, rot q-bar 后 —— 一槽多读者定序) | S4 树: 循环内对同槽跨迭代 RMW(parent 槽读改写) | 残差 twin + 层调度(未建) | ❌ 缺口(consumed-RMW 件, saves[] 已载决策) |
//   | 3. normalize-bar(div 先, length 后双笔) | S1: 元素内 unary 链, make_adjoint 公式直出 | make_adjoint 既有公式 | ✅ |
//   | 4. axis_angle-bar((−cbar·sin t)/2 ⊕ (sbar·cos t)/2) | 同上 | 同上 | ✅ |
//   | 5. qpos0 行广播归约(w%shape[0] 跨世界碰撞 → twin 暂存 + 专用归约核) | [M3] 归约汇收窄化: atomic-add 落"从不被 load 的槽"(纯汇收)→ 反向擦除+伴随按元素均匀读种子=确定性; 非汇收散射(dest 亦被 load)仍拒 | make_adjoint visit(AtomicOp) 既有擦除 | ✅(汇收形); 非汇收=缺口 forward-atomics(S3) |
//
// 判定规则(v2, 保守; 对象 = 进 auto_diff 时的 pre-AD IR, 即 reverse_segments
// 与 regulate_tensor_typed_statements 之后):
//   (a) 无 WhileStmt(S4 while 步进);
//   (b) 循环嵌套深度 ≤ 2(v0 一律拒嵌套; v1 窄化 —— 外层 world/网格分区 ×
//       内层行循环的两层形态入 S2, 深度 ≥3 仍拒);
//   (c) 无跨迭代局部累加器(循环外定义的 alloca 在循环体内读+写 —— 需历史;
//       循环体内定义的 alloca 是每迭代临时量, 不设限);
//   (d) [M3 窄化] 无非汇收前向 atomics: atomic-add 落"从不被 global load 的
//       槽"(L[None]+= 类纯归约汇收)不再是缺口 —— 反向域 make_adjoint 把该
//       atomic 擦除为 accumulate(val, load(g[dest])), 每元素读的是均匀种子
//       (确定性, M0 qpos0 归约件同语义); dest 亦被 load 的散射累加
//       (equality/friction 族)与 max 类仍拒;
//   (e) 无循环内 continue/break 控制流(残缺信息类);
//   (f) [M3 窄化] in-place 全局 RMW 逐 load 必要性分析: 任一全局槽(external
//       arg 或 SNode)既被 global load 又被 global store/atomic 时, 对该槽的
//       每个 load 做"伴随是否消费其原值"的数据流判定 ——
//         routing-only: 原值只流经 add/sub/neg/cast、store/atomic-add 的
//           val 位、alloca 转发(dead load 同类) —— 伴随公式不读原值, 反向域
//           重执行读到 post-state 也无消费点(DCE), 与标量通道逐位等价
//           (标量通道的 adstack push 同样读 post-state, push 出的值同样死);
//         consumed: 原值流入 mul/div/cmp/select/if-cond/内部函数/寻址链等
//           伴随公式读原值的算子 → 需要前向覆写前的原值 = 残差 twin 保存集
//           (发射面: saves[] 载决策; 发射本体与 S4 层调度同为第二刀件)。
//       整型 load 一律 routing(无伴随); atomic-add 的 dest 只入写键不入读键
//       (其伴随不读原值, 见 (d))。
// IfStmt(逐元素分支, 如 cdof 的关节类型分派)不设限 —— 每元素自走分支, 与
// 元素并行正交。
//
// 保存集接口(S3/S4): ResidualPlan::saves 承载 "中间量 → twin 槽" 决策 —— 与
// eliminate_recomputable 的对偶(该 pass 决定什么可以不存, 规划器决定什么必须
// 存)。v2 对 routing-only RMW 恒空; consumed RMW 槽逐个入册(layout_note 记
// arg/snode 键与消费算子账), 供第二刀 twin 缓冲发射(A84 池先例)消费。

#include <algorithm>
#include <deque>
#include <string>
#include <unordered_map>
#include <unordered_set>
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
  int n_forward_atomics = 0;      // [M3 窄化后] 非汇收前向散射累加(dest 亦被 load / max 类)
  int n_loop_control_flows = 0;   // 循环内 continue/break
  int n_inplace_global_rmw = 0;   // [M3 拆分] consumed: 伴随消费原值的 RMW load(需 twin)

  // 侧账(非缺口, 供 QD_INFO/探针对账)。
  int n_loops = 0;             // 循环总数(元素网格面)
  int n_nested_loops = 0;      // 嵌套循环实例总数(深度 ≥2, 信息账; 缺口看 ≥3)
  int max_loop_depth = 0;      // 最大循环嵌套深度
  int n_branches = 0;          // IfStmt 数(逐元素分支, 允许)
  int n_tensor_allocas = 0;    // TensorType 局部槽(tensor 伴随 alloca 面)
  int n_rmw_routing = 0;       // [M3] routing-only RMW load 数(放行, twin-free)
  int n_atomics_reduction_sink = 0;  // [M3] 汇收 atomic-add 数(放行, 非缺口)

  // 保存集(S3/S4): 中间量 → twin 槽决策。S1/S2/routing-only 恒空(recompute-all);
  // consumed RMW 槽逐个入册(v2 = 决策面, 发射本体是第二刀件)。
  struct SaveSetEntry {
    Stmt *primal = nullptr;  // 被物化的前向量
    DataType dtype;          // twin 槽 dtype
    std::string layout_note;  // 布局注记(如 "arg3 pre-state twin (consumed: mul)")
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

struct GlobalSlotKeyHash {
  std::size_t operator()(const GlobalSlotKey &k) const {
    return std::hash<int>()(k.id) ^ (k.is_arg ? 0x9e3779b9 : 0);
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
  std::vector<GlobalSlotKey> stored_slots;
  std::unordered_map<GlobalSlotKey, std::vector<Stmt *>, GlobalSlotKeyHash> loads_by_slot;
  std::vector<std::pair<GlobalSlotKey, bool>> atomic_slots;  // (key, is_add)

  explicit PlanWalker(ResidualPlan *p) : plan(p) {
    allow_undefined_visitor = true;
    invoke_default_visitor = true;
  }

  void visit(Stmt *stmt) override {
    if (auto *atom = stmt->cast<AtomicOpStmt>()) {
      // [M3] atomic-add 的 dest 只入写键: 其伴随 = accumulate(val, load(g[dest]))
      // 只读 grad 槽不读原值, 且 make_adjoint 会把该 atomic 擦除(不重执行)。
      // 是否缺口由归约汇收规则 (d) 判: dest 从不被 global load → 汇收放行。
      // max/CAS 类读原值, dest 照入读键(保守)。
      const bool is_add = atom->op_type == AtomicOpType::add;
      plan->n_forward_atomics += 1;  // 先按缺口计, 汇收判定在 walk 后核销
      GlobalSlotKey key;
      if (global_slot_of(atom->dest, &key)) {
        stored_slots.push_back(key);
        atomic_slots.emplace_back(key, is_add);
      }
    } else if (stmt->is<AllocaStmt>()) {
      if (stmt->ret_type.ptr_removed()->is<TensorType>()) {
        plan->n_tensor_allocas += 1;
      }
    } else if (auto *ld = stmt->cast<GlobalLoadStmt>()) {
      GlobalSlotKey key;
      if (global_slot_of(ld->src, &key)) {
        loads_by_slot[key].push_back(ld);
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

// ---------------------------------------------------------------------------
// [M3] RMW 必要性分析: "反向重算是否消费该 load 的前向原值?"
//
// 机理(§一百三十五 (f) 的窄化): recompute-all 通道的反向核内嵌重执行前向体
// (make_adjoint 擦除可微 store/atomic, 保留 load), 槽若被前向改写, 重执行的
// load 读到 post-state —— 原值是否因此被"错读"取决于伴随公式是否消费它:
//   - 纯路由算子(add/sub/neg/cast、store/atomic-add 的 val 位、alloca 转发、
//     死值): 伴随 = cotangent 搬运, 公式不读原值; 标量通道的 stackify push
//     同样在重执行期读 post-state, push 出的值同样无消费点 —— 两通道逐位
//     等价, 放行(twin-free)。
//   - 消费算子(mul/div/cmp/select/if-cond/range 界/内部函数/寻址链/rand/…):
//     伴随公式或重执行控制流读原值 → 需要覆写前快照 = 残差 twin 保存集。
// 走 worklist 数据流闭包; 任一消费边命中即判 consumed(保守)。
class UseMapBuilder : public BasicStmtVisitor {
 public:
  using BasicStmtVisitor::visit;
  std::unordered_map<Stmt *, std::vector<Stmt *>> users;
  // (值→使用者全图; LocalStore 的 val→dest 转发在 load_routing_only 的
  //  AllocaStmt/MatrixPtrStmt 分支处理: 遇 LocalStore(val==v) 时把 dest
  //  入 worklist, dest 的读者成为值的延续。)

  explicit UseMapBuilder() {
    allow_undefined_visitor = true;
    invoke_default_visitor = true;
  }

  void visit(Stmt *stmt) override {
    for (Stmt *op : stmt->get_operands()) {
      if (op == nullptr) {
        continue;
      }
      users[op].push_back(stmt);
    }
  }

  void visit(RangeForStmt *for_stmt) override {
    visit(static_cast<Stmt *>(for_stmt));
    for_stmt->body->accept(this);
  }
  void visit(StructForStmt *for_stmt) override {
    visit(static_cast<Stmt *>(for_stmt));
    for_stmt->body->accept(this);
  }
  void visit(WhileStmt *stmt) override {
    visit(static_cast<Stmt *>(stmt));
    stmt->body->accept(this);
  }
  void visit(IfStmt *if_stmt) override {
    visit(static_cast<Stmt *>(if_stmt));
    if (if_stmt->true_statements)
      if_stmt->true_statements->accept(this);
    if (if_stmt->false_statements)
      if_stmt->false_statements->accept(this);
  }
};

// 单个 seed load 的伴随消费判定(routing-only ↔ true)。
inline bool load_routing_only(Stmt *seed, const UseMapBuilder &um) {
  // 整型/非实数 load: 无伴随(visit(GlobalLoadStmt) 对非可微路径不发射), 且
  // int 位运算(|/^&/移位)不产生伴随消费; 重执行的 int store 语义是两通道
  // 共同的既有重放行为(A86 血统账), 非本通道差异。
  if (!is_real(seed->ret_type.get_element_type())) {
    return true;
  }
  std::unordered_set<Stmt *> visited;
  std::deque<Stmt *> work{seed};
  while (!work.empty()) {
    Stmt *v = work.front();
    work.pop_front();
    if (!visited.insert(v).second) {
      continue;
    }
    if (v->is<AllocaStmt>()) {
      // 经 LocalStore 转发后的 alloca: 它的读者成为值的延续 —— 整读
      // (LocalLoad)与张量元素读(MatrixPtr→LocalLoad)都要覆盖(漏掉元素读
      // 会把"存进张量槽再取出相乘"的消费误判成 routing, 不健全)。
      auto it = um.users.find(v);
      if (it != um.users.end()) {
        for (Stmt *u : it->second) {
          if (u->is<LocalLoadStmt>() || u->is<MatrixPtrStmt>()) {
            work.push_back(u);
          }
        }
      }
      continue;
    }
    if (v->is<MatrixPtrStmt>()) {
      // 张量槽的元素指针: 唯一安全延续是元素读(LocalLoad); 任何其他使用者
      // (含作为 store 寻址位)都算消费。
      auto it = um.users.find(v);
      if (it != um.users.end()) {
        for (Stmt *u : it->second) {
          if (u->is<LocalLoadStmt>()) {
            work.push_back(u);
            continue;
          }
          return false;
        }
      }
      continue;
    }
    auto it = um.users.find(v);
    if (it == um.users.end()) {
      continue;  // 死值(无使用者): 伴随域无消费点 → routing
    }
    for (Stmt *u : it->second) {
      if (auto *st = u->cast<GlobalStoreStmt>()) {
        if (st->val == v) {
          continue;  // store val 位: 伴随=collect-zero 路由, 不读原值
        }
        return false;  // 寻址位(dest 链): 索引被错读 → consumed
      }
      if (auto *atom = u->cast<AtomicOpStmt>()) {
        if (atom->val == v && atom->op_type == AtomicOpType::add) {
          continue;  // atomic-add val 位: 伴随=路由(读 g[dest] 种子)
        }
        return false;
      }
      if (auto *ls = u->cast<LocalStoreStmt>()) {
        if (ls->val == v) {
          work.push_back(ls->dest);  // alloca 转发: 延续到该槽的读者
          continue;
        }
        return false;
      }
      if (auto *bo = u->cast<BinaryOpStmt>()) {
        if ((bo->op_type == BinaryOpType::add || bo->op_type == BinaryOpType::sub) &&
            (bo->lhs == v || bo->rhs == v)) {
          work.push_back(bo);  // 加减链: 伴随=±cotangent 路由
          continue;
        }
        return false;  // mul/div/cmp/bitwise/min/max/…: 伴随读原值
      }
      if (auto *uo = u->cast<UnaryOpStmt>()) {
        if (uo->operand == v && (uo->op_type == UnaryOpType::neg || uo->is_cast())) {
          work.push_back(uo);  // 取反/cast: 伴随=路由
          continue;
        }
        return false;  // sin/cos/exp/sqrt/rsqrt/normalize/…: 伴随读原值
      }
      // 其余一切使用者(IfStmt cond / RangeFor begin,end / TernaryOp(sel) /
      // InternalFunc / FuncCall / MatrixPtr / Print / Assert / Rand / …)
      // 都在反向域重执行或进伴随公式 → 读原值 → consumed。
      return false;
    }
  }
  return true;
}

}  // namespace detail

// 对 pre-AD 根 IR(进 auto_diff 时的形态)做残差物化规划。纯函数、无 IR 变更。
inline ResidualPlan plan_residual_materialization(IRNode *root) {
  ResidualPlan plan;
  detail::PlanWalker walker(&plan);
  root->accept(&walker);

  detail::UseMapBuilder umb;
  root->accept(&umb);

  // (d) 归约汇收核销: atomic-add 落"从不被 global load 的槽" = 汇收(L[None]+=
  // 类), 从缺口计数核销为侧账; 非 add 或 dest 亦被 load 的保持缺口。
  {
    std::unordered_set<detail::GlobalSlotKey, detail::GlobalSlotKeyHash> loaded_set;
    for (const auto &kv : walker.loads_by_slot) {
      loaded_set.insert(kv.first);
    }
    for (const auto &[key, is_add] : walker.atomic_slots) {
      if (is_add && loaded_set.find(key) == loaded_set.end()) {
        plan.n_forward_atomics -= 1;
        plan.n_atomics_reduction_sink += 1;
      }
    }
  }

  // (f) in-place 全局 RMW 逐 load 必要性分析: 读键 ∩ 写键(arg 级保守)。
  std::unordered_set<detail::GlobalSlotKey, detail::GlobalSlotKeyHash> rmw_slots;
  for (const auto &key : walker.stored_slots) {
    if (walker.loads_by_slot.find(key) != walker.loads_by_slot.end()) {
      rmw_slots.insert(key);
    }
  }
  for (const auto &key : rmw_slots) {
    for (Stmt *ld : walker.loads_by_slot[key]) {
      if (detail::load_routing_only(ld, umb)) {
        plan.n_rmw_routing += 1;
      } else {
        plan.n_inplace_global_rmw += 1;
        plan.saves.push_back(ResidualPlan::SaveSetEntry{
            ld, ld->ret_type.ptr_removed(),
            (key.is_arg ? "arg" + std::to_string(key.id) : "snode" + std::to_string(key.id)) +
                " pre-state twin (consumed by adjoint)"});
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

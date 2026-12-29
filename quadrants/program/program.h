// Program - Quadrants program execution context

#pragma once

#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <atomic>
#include <stack>
#include <shared_mutex>
#include <string>
#include <vector>

#define QD_RUNTIME_HOST
#include "quadrants/ir/adstack_size_expr.h"
#include "quadrants/ir/frontend_ir.h"
#include "quadrants/ir/ir.h"
#include "quadrants/ir/type_factory.h"
#include "quadrants/ir/snode.h"
#include "quadrants/util/lang_util.h"
#include "quadrants/program/program_impl.h"
#include "quadrants/program/callable.h"
#include "quadrants/program/function.h"
#include "quadrants/program/kernel.h"
#include "quadrants/program/kernel_profiler.h"
#include "quadrants/program/snode_expr_utils.h"
#include "quadrants/program/snode_rw_accessors_bank.h"
#include "quadrants/program/program_stream.h"
#include "quadrants/program/context.h"
#include "quadrants/struct/snode_tree.h"
#include "quadrants/system/threading.h"
#include "quadrants/program/sparse_matrix.h"
#include "quadrants/ir/mesh.h"

namespace quadrants::lang {

class AdStackCache;
class StructCompiler;

/**
 * Note [Backend-specific ProgramImpl]
 * We're working in progress to keep Program class minimal and move all backend
 * specific logic to their corresponding backend ProgramImpls.

 * If you are thinking about exposing/adding attributes/methods to Program
 class,
 * please first think about if it's general for all backends:
 * - If so, please consider adding it to ProgramImpl class first.
 * - Otherwise please add it to a backend-specific ProgramImpl, e.g.
 * LlvmProgramImpl, MetalProgramImpl..
 */

bool program_capture_depth();
void *program_capture_stream();

class QD_DLL_EXPORT Program {
 public:
  using Kernel = quadrants::lang::Kernel;

  uint64 *result_buffer{nullptr};  // Note that this result_buffer is used
                                   // only for runtime JIT functions (e.g. `runtime_memory_allocate_aligned`)

  std::vector<std::unique_ptr<Kernel>> kernels;

  std::unique_ptr<KernelProfilerBase> profiler{nullptr};

  // Note: for now we let all Programs share a single TypeFactory for smooth migration. In the future each program
  // should have its own copy.
  static TypeFactory &get_type_factory();

  Program() : Program(default_compile_config.arch) {
  }

  explicit Program(Arch arch);

  ~Program();

  const CompileConfig &compile_config() const {
    return compile_config_;
  }

  struct KernelProfilerQueryResult {
    int counter{0};
    double min{0.0};
    double max{0.0};
    double avg{0.0};
  };

  KernelProfilerQueryResult query_kernel_profile_info(const std::string &name) {
    KernelProfilerQueryResult query_result;
    profiler->query(name, query_result.counter, query_result.min, query_result.max, query_result.avg);
    return query_result;
  }

  void clear_kernel_profile_info() {
    profiler->clear();
  }

  void profiler_start(const std::string &name) {
    profiler->start(name);
  }

  void profiler_stop() {
    profiler->stop();
  }

  KernelProfilerBase *get_profiler() {
    return profiler.get();
  }

  // Drain the backend command queue. Does not raise; for internal use only.
  void synchronize();

  // Drain the queue and raise on any pending user-visible assert (e.g. adstack overflow). Bound to `qd.sync()`.
  void synchronize_and_assert();

  // Per-Quadrants-Python-entry poll for any pending adstack overflow signal. Unlike `synchronize_and_assert`
  // this does NOT drain the queue: it only reads the pinned-host overflow flag (cheap host atomic load) and
  // raises if set. Wired at every host-read entry point (`Ndarray::read`, `SNodeRwAccessorsBank` reads via
  // `Program::launch_kernel`'s built-in poll) so a DLPack-bypass overflow surfaces within one entry of the
  // offending launch even when the user never calls `qd.sync()`.
  void check_adstack_overflow_and_assert();

  StreamSemaphore flush();

  void buffer_copy(DevicePtr dst, DevicePtr src, size_t size) {
    program_impl_->buffer_copy(dst, src, size);
  }

  /**
   * Materializes the runtime.
   */
  void materialize_runtime();

  int get_snode_tree_size();

  void dump_cache_data_to_disk();

  // W43B P0-2: run the NeedsFinalizing chain (currently only PtxCache::dump).
  // The A56 atexit hook flushes only the kernel-compilation-manager dump;
  // without this the PTX cache is persisted only if ~Program (finalize)
  // happens to run, which is order-dependent under interpreter shutdown.
  void run_need_finalizing();

  const CompiledKernelData *load_fast_cache(const std::string &checksum,
                                            const std::string &kernel_name,
                                            const CompileConfig &compile_config,
                                            const DeviceCapabilityConfig &device_caps);

  Kernel &create_kernel(const std::function<void(Kernel *)> &body,
                        const std::string &name = "",
                        AutodiffMode autodiff_mode = AutodiffMode::kNone);

  Function *create_function(const FunctionKey &func_key);

  CompileResult compile_kernel(const CompileConfig &compile_config,
                               const DeviceCapabilityConfig &device_caps,
                               const Kernel &kernel_def);

  void launch_kernel(const CompiledKernelData &compiled_kernel_data, LaunchContextBuilder &ctx);

  // P1-5 explicit graph materializer (amd_support 调研档 §11.6): build +
  // instantiate the cached graph WITHOUT launching. True = graph path usable
  // and built; false = ineligible (non-graph kernel / capture window /
  // backend without graph support). Loud throw on backend-refusal (e.g.
  // amdgpu headless compile-only).
  bool materialize_graph(const CompiledKernelData &compiled_kernel_data, LaunchContextBuilder &ctx) {
    return program_impl_->get_kernel_launcher().materialize_graph(compiled_kernel_data, ctx);
  }
  // [R5c] Batch-replay fast path: same dispatch as launch_kernel but skips the
  // per-launch diagnose snapshot and adstack overflow poll. The overflow poll runs
  // ONCE per batch (caller); the diagnose snapshot reflects the FIRST launch of the
  // batch (error-message granularity tradeoff for QD_PLAN replay, documented in
  // export_lang.cpp). Overflow correctness is unchanged: SPIR-V backends still poll
  // at synchronize(); LLVM polls at the batch-end call below.
  void launch_kernel_in_batch(const CompiledKernelData &compiled_kernel_data, LaunchContextBuilder &ctx);

  // [P3③ QD_LAUNCH_REPLAY_FAST] >0 while a `launch_kernel_batch` replay entry is on
  // the call stack. The gfx replay-launch fast path engages ONLY under this marker:
  // the batch entry is reachable exclusively from recorded-plan replay executors
  // (QD_PLAN / QD_PLAN_AD pair ops), so eager and lane launches keep the byte-exact
  // full launch path regardless of the env gate.
  int batch_replay_depth() const {
    return batch_replay_depth_;
  }

  std::size_t get_graph_cache_size() {
    return program_impl_->get_kernel_launcher().get_graph_cache_size();
  }

  bool get_graph_cache_used_on_last_call() {
    return program_impl_->get_kernel_launcher().get_graph_cache_used_on_last_call();
  }

  size_t get_num_offloaded_tasks_on_last_call() const {
    return num_offloaded_tasks_on_last_call_;
  }

  std::size_t get_graph_num_nodes_on_last_call() {
    return program_impl_->get_kernel_launcher().get_graph_num_nodes_on_last_call();
  }

  std::size_t get_graph_num_checkpoints_on_last_call() {
    return program_impl_->get_kernel_launcher().get_graph_num_checkpoints_on_last_call();
  }

  int get_graph_last_yield_cp_id_on_last_call() {
    return program_impl_->get_kernel_launcher().get_graph_last_yield_cp_id_on_last_call();
  }

  std::size_t get_graph_total_builds() {
    return program_impl_->get_kernel_launcher().get_graph_total_builds();
  }

  DeviceCapabilityConfig get_device_caps() {
    return program_impl_->get_device_caps();
  }

  // Active subgroup / warp / wave width on this Program's compute device.  Hard-coded per-arch on the LLVM backends
  // (32 on CUDA, 64 on AMDGPU since Quadrants pins every AMDGPU function to ``+wavefrontsize64``) and probed at device
  // creation on the SPIR-V backends (read from ``VkPhysicalDeviceSubgroupProperties::subgroupSize`` on Vulkan, fixed to
  // 32 on Metal -- both stashed in the ``spirv_subgroup_size`` device cap).  Surfaced to Python as
  // ``qd.simt.subgroup.group_size()`` which returns a plain ``int`` -- usable as a ``qd.template()`` argument so
  // the full-subgroup wrappers like ``reduce_add(v)`` can unroll the correct ``log2_size`` at compile time
  // on every backend.  Returns ``0`` on the x64 CPU backend and any backend that has not been initialized; callers
  // that need ``log2(size)`` should use ``qd.simt.subgroup.log2_group_size()`` which asserts power-of-two.
  int subgroup_size() const;

  Kernel &get_snode_reader(SNode *snode);

  Kernel &get_snode_writer(SNode *snode);

  uint64 fetch_result_uint64(int i);

  template <typename T>
  T fetch_result(int i) {
    return quadrants_union_cast_with_different_sizes<T>(fetch_result_uint64(i));
  }

  Arch get_host_arch() {
    return host_arch();
  }

  float64 get_total_compilation_time() {
    return total_compilation_time_;
  }

  void finalize();

  static int get_kernel_id() {
    static int id = 0;
    QD_ASSERT(id < 100000);
    return id++;
  }

  static int default_block_dim(const CompileConfig &config);

  // Note this method is specific to LlvmProgramImpl, but we keep it here since it's exposed to python.
  void print_memory_profiler_info();

  // Returns zero if the SNode is statically allocated
  std::size_t get_snode_num_dynamically_allocated(SNode *snode);

  inline SNodeFieldMap *get_snode_to_fields() {
    return &snode_to_fields_;
  }

  inline SNodeRwAccessorsBank &get_snode_rw_accessors_bank() {
    return snode_rw_accessors_bank_;
  }

  // Look up an `SNode` in this `Program`'s snode trees by its global `SNode::id`. Used by the host-side adstack
  // size-expression evaluator to rehydrate an `SNode *` from a `snode_id` that survived the offline cache. Linear
  // over all snode trees; called at most once per adstack leaf per kernel launch so the cost is negligible in
  // practice.
  SNode *get_snode_by_id(int snode_id);

  // Adstack-specific caching: per-task adstack-sizer metadata caches (SPIR-V + LLVM-GPU), encoded SPIR-V bytecode
  // cache, per-launch SizeExpr-eval result cache, and per-snode / per-DeviceAllocation generation counters that drive
  // precise invalidation. Defined in `program/adstack_size_expr_eval.h`. Lifecycle matches `Program`.
  AdStackCache &adstack_cache() {
    return *adstack_cache_;
  }

  // Adstack-overflow identity registry, diagnostic classifier, and per-launch snapshot all live on
  // `AdStackCache`. Callers route through `prog->adstack_cache().method(...)`.

  /**
   * Destroys a new SNode tree.
   *
   * @param snode_tree The pointer to SNode tree.
   */
  void destroy_snode_tree(SNodeTree *snode_tree);

  /**
   * Adds a new SNode tree.
   *
   * @param root The root of the new SNode tree.
   * @param compile_only Only generates the compiled type
   * @return The pointer to SNode tree.
   *
   * FIXME: compile_only is mostly a hack to make AOT & cross-compilation work.
   * E.g. users who would like to AOT to a specific target backend can do so,
   * even if their platform doesn't support that backend. Unfortunately, the
   * current implementation would leave the backend in a mostly broken state. We
   * need a cleaner design to support both AOT and JIT modes.
   */
  SNodeTree *add_snode_tree(std::unique_ptr<SNode> root, bool compile_only);

  /**
   * Allocates a SNode tree id for a new SNode tree
   *
   * @return The SNode tree id allocated
   *
   * Returns and consumes a free SNode tree id if there is any,
   * Otherwise returns the size of `snode_trees_`
   */
  int allocate_snode_tree_id();

  /**
   * Gets the root of a SNode tree.
   *
   * @param tree_id Index of the SNode tree
   * @return Root of the tree
   */
  SNode *get_snode_root(int tree_id);

  size_t get_field_in_tree_offset(int tree_id, const SNode *child) {
    return program_impl_->get_field_in_tree_offset(tree_id, child);
  }

  DevicePtr get_snode_tree_device_ptr(int tree_id) {
    return program_impl_->get_snode_tree_device_ptr(tree_id);
  }

  Device *get_compute_device() {
    return program_impl_->get_compute_device();
  }

  Device *get_graphics_device() {
    return program_impl_->get_graphics_device();
  }

  // TODO: do we still need result_buffer?
  DeviceAllocation allocate_memory_on_device(std::size_t alloc_size,
                                             uint64 *result_buffer,
                                             bool host_visible = false) {
    return program_impl_->allocate_memory_on_device(alloc_size, result_buffer, host_visible);
  }

  // R5: copies the ndarray's whole backing buffer to/from a host pointer
  // (numpy side). Requires the ndarray to have been created with
  // host_visible=true; the gfx backends map that to host-mappable storage
  // (Metal MTLStorageModeShared), so the bridge-kernel copy is unnecessary:
  // drain the stream, then map + memcpy. Ordering: the drain guarantees
  // pending kernel writes are visible before the host read (to_host), and
  // host writes complete before any subsequently enqueued kernel runs
  // (from_host) -- the same visibility contract the ext-arr mirror path
  // already relies on.
  void ndarray_copy_to_host(const Ndarray *ndarray, void *dst, std::size_t dst_bytes);
  void ndarray_copy_from_host(Ndarray *ndarray, const void *src, std::size_t src_bytes);

  Ndarray *create_ndarray(const DataType type,
                          const std::vector<int> &shape,
                          ExternalArrayLayout layout = ExternalArrayLayout::kNull,
                          bool zero_fill = false,
                          const DebugInfo &dbg_info = DebugInfo(),
                          bool host_visible = false);

  std::string get_kernel_return_data_layout() {
    return program_impl_->get_kernel_return_data_layout();
  };

  std::string get_kernel_argument_data_layout() {
    return program_impl_->get_kernel_argument_data_layout();
  };

  std::pair<const StructType *, size_t> get_struct_type_with_data_layout(const StructType *old_ty,
                                                                         const std::string &layout);

  void delete_ndarray(Ndarray *ndarray);

  // CPU-10 补充 26 (cuda bring-up capture line): stream-capture-aware ndarray
  // teardown. While a capture window is open, destroying a temporary Ndarray
  // must NOT free its device memory synchronously (cuMemFreeAsync with the
  // legacy stream is forbidden while capturing and aborts the capture); the
  // allocation is parked in `capture_deferred_frees_` and released at
  // `capture_end`. This is the generic capture-scoped API of the graph
  // backend slot (metal = command-buffer amortization, cuda = cudaGraph,
  // cpu = direct dispatch); the whole-step graph capture consumes it.
  void capture_begin();
  void capture_begin(uint64 stream_handle);
  // CPU-10 补充 26: program-level default CUDA stream. The per-launch path
  // resets the current stream to 0 (legacy) after each launch; with a default
  // stream set, the reset resolves to it instead — enabling whole-step
  // stream capture without threading qd_stream through every call site.
  void set_default_cuda_stream(uint64 stream_handle);
  uint64 get_default_cuda_stream() const {
    return reinterpret_cast<uint64>(default_stream_);
  }
  void reset_current_cuda_stream();
  void capture_end();
  bool capture_active() const {
    return program_capture_depth() > 0;
  }

  // ---- CPU-10 补充 27: whole-step CUDA graph (segment capture) ----
  //
  // The step-level graph backend of the graph factory: a recorded launch
  // segment (the plan recording layer's pre / solver-iteration / post runs)
  // is re-issued inside a stream-capture window, materialized as one
  // cudaGraph, and every later step replays the segment with a single
  // cuGraphLaunch. This is the CUDA sibling of Metal's command-buffer
  // amortization: N launches per segment collapse to one graph launch.
  //
  // begin: creates (once) a dedicated non-blocking capture stream, makes it
  // the program default launch stream, and starts stream capture (RELAXED
  // mode so unrelated torch/other-stream activity elsewhere in the process
  // cannot abort the window). Returns false on non-CUDA archs.
  bool step_capture_begin();
  // end: ends capture, instantiates the graph, registers it, restores the
  // default launch stream, and returns the graph handle (>= 0). Returns -1
  // when the window was poisoned (an unsupported op ran inside it — e.g. a
  // stream-parallel group, a host-resident transfer, a synchronous read) or
  // the driver rejected the capture; the recorded ops were never executed,
  // so the caller must re-run the segment eagerly.
  int64 step_capture_end();
  // Poison the open window: the launcher calls this for ops that must not
  // enter (or cannot legally run during) a capture. The window still ends
  // cleanly at step_capture_end (which reports -1).
  static void step_capture_poison(const std::string &reason);
  // T3-P5(2026-12-23): 窗内毒标志查询 — 外源 raw 捕获窗(rev-graph)在实例化前
  // 必须查询: transfers/unsafe op 毒化后的图含半捕获态, instantiate =
  // libcuda 内部自旋锁解引用段错误(§161 实录)。与 step_capture_end 的
  // g_step_capture_poisoned 检查同纪律。
  static bool capture_poisoned();
  // T3-P6(2026-12-23): 外部(python raw 窗)图的实例化入口 — 走与引擎图同一
  // graph_instantiate_any 路径(QD_GRAPH_INSTANTIATE_FLAGS / M194 WithParams
  // 逃逸门生效), 返回 exec 句柄; 失败返回 0。
  static void *instantiate_graph_external(void *graph, unsigned long long flags);
  // CPU-10 补充 28: per-launch private-args mode (see program.cpp). The Python
  // capture driver toggles this around launches of kernels that run multiple
  // times per step with different args; the launcher then gives each such
  // launch its own graph-lifetime pinned staging + device arg buffer instead
  // of the shared per-handle scratch (whose frozen content all of that
  // kernel's graph nodes would otherwise read).
  static void set_capture_private_args(bool on);
  static bool capture_private_args();
  // D6-R2: inside a step_while_capture_begin..end body capture, byte-mismatched
  // launches must NOT emit H2D memcpy nodes (conditional bodies reject them,
  // instantiate CUDA error 1 -- 八召/十一召实测). The launcher instead uploads
  // the new bytes synchronously at build time (uncaptured, executes once),
  // refreshes the shadow, and the kernel node reads the per-handle scratch.
  static bool step_while_body_capture();
  static void *freeze_upload_stream();
  // Register a private-args pinned staging allocation (graph-lifetime: the
  // replayed memcpy nodes re-read its frozen bytes; released at finalize).
  static void capture_register_private_pinned(void *ptr, std::size_t bytes);
  // Abort without instantiating: discards the capture (recorded ops are
  // never executed) and restores stream state. For exceptions mid-window.
  void step_capture_abort();
  // Replay one captured segment: a single cuGraphLaunch on the launch stream.
  void step_graph_launch(int64 handle);
  // Destroy one captured graph (session teardown).
  void step_graph_destroy(int64 handle);
  std::size_t step_graph_count() const {
    return step_graph_execs_.size();
  }

  // ---- D6: in-graph conditional iteration (step-graph while wrapper) ----
  //
  // step_graph_wrap_while takes a RETAINED iteration-segment graph (captured
  // via step_capture_end_retained) and builds an explicit conditional-WHILE
  // wrapper graph around it:
  //
  //   [reset node] -> [cond_init node] -> WHILE(handle)
  //                                        body: [child node(iter segment)]
  //                                              -> [cond_tail node]
  //
  // - cond_init / cond_tail are 1-thread kernels from the pre-built
  //   graph_step_while_cond fatbin; the tail re-evaluates the device-side
  //   convergence flag (`nsolving`, atomic decrement counter written by the
  //   solver iteration body, same semantics as the eager host loop's
  //   `read_int([0]) == 0 -> break`) and enforces the device-side iteration
  //   cap `max_iterations` (dead-loop guard; the eager loop's
  //   `for _ in range(iterations)` bound). The decision surface
  //   (solver_niter / overflow) is written by the iteration body exactly as
  //   in eager mode; only the loop control domain moves host -> device.
  // - The wrapper handle replays with step_graph_launch (or the
  //   step_graph_launch_while alias) — one cuGraphLaunch per solve replaces
  //   the eager `k * (graph launch + convergence read + Python glue)`.
  // - Single-instance protocol (CUDA docs + prototype test6/test7): a graph
  //   containing a conditional node cannot be cloned and allows exactly one
  //   instantiated exec at a time. The wrapper is therefore rebuilt by
  //   destroying the old handle first (step_graph_destroy). The consumed
  //   iter segment handle is drained by the wrap (its exec and graph are
  //   destroyed; the child node clones the graph content), so the caller
  //   must not reuse it afterwards.
  //
  // Returns the wrapper handle (>= 0), or -1 on any failure (unsupported SM
  // / driver, fatbin load failure, driver rejection) with the retained iter
  // graph cleaned up; nothing has executed at that point, so the caller
  // falls back to the eager loop for exactly-once semantics.
  int64 step_graph_wrap_while(int64 iter_handle, void *cond_array_dev, int32_t max_iterations);
  // Alias of step_graph_launch for the while wrapper (explicit call-site
  // documentation; the replay path is identical — one cuGraphLaunch).
  void step_graph_launch_while(int64 handle);
  // Whether `handle` is a while wrapper (test introspection).
  bool step_graph_is_while(int64 handle) const;
  // Device address of the while wrapper's debug scratch (8 x int32: init-runs,
  // entry-iters, max, *nsolving, tail-runs, last-done, last-*nsolving, pad) or
  // 0. Test-introspection only.
  intptr_t step_graph_while_dbg(int64 handle);
  // Synchronous host readback of the debug scratch (empty vector when the
  // handle is not a while wrapper). Test-introspection only.
  std::vector<int32_t> step_graph_while_dbg_read(int64 handle);

  // ---- D6-R2: warp-style two-phase while capture (no child indirection) ----
  //
  // R1 (step_graph_wrap_while) captured the iteration segment separately and
  // injected it as a CHILD graph node of the wrapper -- the child indirection
  // costs per-iteration re-dispatch in the graph executor (measured net
  // negative on pendula nw=4096, 八召 E4). R2 is the warp capture_while form
  // (warp.cu:4542-4610 isomorphic; prototype path B, sm86 5/5 PASS):
  //
  //   begin:  [open RELAXED capture -> G_main]
  //           launch reset node        (captured, root)
  //           launch cond_init node    (captured, dep=frontier)
  //           GetCaptureInfo_v2 -> G_main + frontier=[cond_init]
  //           EndCapture               (pause; G_main = reset->cond_init)
  //           add WHILE node (dep=cond_init) -> body graph out
  //           BeginCaptureToGraph(body)  <-- capture target switches to body
  //   (caller launches the iteration body -- nodes land in the body graph)
  //   end:    launch cond_tail node  (captured into body)
  //           EndCapture(body) -> instantiate G_main -> wrapper handle
  //
  // The body nodes are REAL graph nodes of G_main -- no clone, no child node,
  // no separate exec. Handle protocol = ASSIGN_DEFAULT (八召 relaunch-stability
  // 判定). Failure at any point returns false/-1 with NOTHING executed (the
  // captured launches never run), so the caller's eager loop stays
  // exactly-once. Poison discipline identical to the step-capture window.
  bool step_while_capture_begin(void *cond_array_dev, int32_t max_iterations);
  int64 step_while_capture_end();
  // §92 整步单图(E-F5): 嵌套 WHILE —— 在已开启的整步 capture 窗口内插入
  // device 条件迭代节点(pre → WHILE(iter body) → post = 单图单发射)。
  bool step_while_nested_alloc(void *cond_array_dev, int32_t max_iterations);
  bool step_while_nested_begin();
  void step_while_nested_end();
  // ---- feat/capture-if: wp.capture_if 对齐物 (capture_if_development_spec.md) ----
  //
  // 在活动 step_capture 窗口内插入 device 条件分支节点(condType=IF, 单体两
  // 节点形态 —— CUDA 12.8/12.9 多体 reparent bug 回避, 同 warp):
  //
  //   insert: GetCaptureInfo -> 图+前沿 -> handle_create(default=0)
  //           发射 set kernel(读条件数组 -> cudaGraphSetConditional)
  //           GetCaptureInfo -> 前沿2 -> EndCapture 暂停
  //           add IF 节点(双分支: 节点false 依 节点true) -> 体图句柄返回
  //           (python 在此跑分支 callable —— 见 capture_if.py)
  //   body_begin/body_end: 把捕获目标切到体图 / 关体图并校验非空
  //   resume: BeginCaptureToGraph(main, [seed]) —— seed 传递性支配全部前序
  //
  // 与 step_while_nested 同一条条件节点管线(同 fatbin 模块、同 type-13 节点),
  // 无循环簿记 scratch。失败 = poison 窗(python 报错, 调用方整段 eager 重跑;
  // 捕获 ops 从未执行 —— exactly-once)。前置违例(非 cuda/无窗/参数坏)返回
  // false 且不 poison 外层窗(house 纪律)。
  bool capture_if_insert(intptr_t cond_array_dev, bool has_true, bool has_false,
                         int64 *body_true_out, int64 *body_false_out);
  bool capture_if_body_capture_begin(int64 body_graph);
  bool capture_if_body_capture_end(int64 body_graph);
  bool capture_if_resume();
  // ensure_step_while_kernels_loaded + IF set kernels 就位判定(E2E 探测用;
  // 顺便在窗外预载模块, 使窗内首插不在捕获态做 module load)。
  bool capture_if_kernels_loaded();
  // Like step_capture_end, but additionally retains the materialized cuGraph
  // so step_graph_wrap_while can inject it as a child graph node. The handle
  // is launchable as usual (step_graph_launch). Must be paired with
  // step_graph_wrap_while or step_graph_destroy (the retained graph lives
  // until the handle is destroyed or consumed by a wrap).
  int64 step_capture_end_retained();

  intptr_t get_ndarray_data_ptr_as_int(const Ndarray *ndarray);

  void fill_ndarray_fast_u32(Ndarray *ndarray, uint32_t val);

  // [ad-batch-clear] Zero-fill a batch of ndarrays with one submission. On the gfx
  // backends all fills are encoded into a single command list and submitted once
  // (async, same-stream ordering), replacing N per-array `fill_ndarray` kernel
  // launches with one round trip; on the LLVM backends it loops the memset fast
  // path. Written bytes are identical to per-array `.fill(0)` (float/int zero is
  // all-zero bits either way). Used by `ad.clear_all_gradients`'s ndarray-grad
  // wipe (QD_AD_BATCH_CLEAR gate).
  void zero_fill_ndarray_batch(const std::vector<Ndarray *> &ndarrays);

  Identifier get_next_global_id(const std::string &name = "") {
    return Identifier(global_id_counter_++, name);
  }

  /** Enqueue a custom compute op to the current program execution flow.
   *
   *  @params op The lambda that is invoked to construct the custom compute Op
   *  @params image_refs The image resource references used in this compute Op
   */
  void enqueue_compute_op_lambda(std::function<void(Device *device, CommandList *cmdlist)> op,
                                 const std::vector<ComputeOpImageRef> &image_refs);

  /**
   * TODO(zhanlue): Remove this interface
   *
   * Gets the underlying ProgramImpl object
   *
   * This interface is essentially a hack to temporarily accommodate
   * historical design issues with LLVM backend
   *
   * Please limit its use to LLVM backend only
   */
  ProgramImpl *get_program_impl() {
    QD_ASSERT(arch_uses_llvm(compile_config().arch));
    return program_impl_.get();
  }

  size_t get_num_ndarrays() const {
    return ndarrays_.size();
  }

  StreamManager &stream_manager() {
    return stream_manager_;
  }

  // TODO(zhanlue): Move these members and corresponding interfaces to ProgramImpl Ideally, Program should serve as a
  // pure interface class and all the implementations should fall inside ProgramImpl
  //
  // Once we migrated these implementations to ProgramImpl, lower-level objects could store ProgramImpl rather than
  // Program.
  std::vector<Ndarray *> capture_deferred_erases_;
  void *default_stream_{nullptr};
  // CPU-10 补充 27: whole-step graph capture state. `step_capture_stream_`
  // is created lazily on first use and lives for the program; the execs
  // accumulate one entry per captured segment (pre / iter / post).
  void *step_capture_stream_{nullptr};
  std::vector<void *> step_graph_execs_;
  // D6: parallel slots to step_graph_execs_. `step_graph_defs_[h]` holds the
  // retained cuGraph when segment h was ended via step_capture_end_retained
  // (nullptr otherwise), and `step_graph_while_[h]` is non-null iff handle h
  // is a while wrapper produced by step_graph_wrap_while.
  std::vector<void *> step_graph_defs_;
  struct StepWhileMeta {
    void *graph{nullptr};      // wrapper root cuGraph
    void *iters_dev{nullptr};  // device int32 iteration counter (owned)
    void *dbg_dev{nullptr};    // device debug scratch (owned; 8 x int32)
  };
  std::vector<StepWhileMeta> step_graph_while_;
  // D6-R2: state between step_while_capture_begin and step_while_capture_end.
  struct StepWhilePending {
    bool active{false};
    void *main_graph{nullptr};   // G_main (reset->cond_init->WHILE), paused
    void *body_graph{nullptr};   // the WHILE node's body (capture target)
    unsigned long long handle{0};
    void *cond_dev{nullptr};     // baked nsolving pointer for the tail launch
    int32_t max_iterations{0};
    void *iters_dev{nullptr};
    void *dbg_dev{nullptr};
    // §92 整步单图: G_main 中显式加入的条件节点。nested_end 恢复整步捕获时
    // 必须以它为上游种子(cuStreamBeginCaptureToGraph 的 dependencies 参数
    // 只描述"捕获期首个节点的上游", 不传 = post 段与 WHILE 并发 — 图拓扑
    // 缺 while→post 边, 回放期 post 段与 solver 环竞态)。
    void *cond_node{nullptr};
  };
  static StepWhilePending step_while_pending_;
  // §92 整步单图: 嵌套 WHILE 的窗口间状态(alloc 在整步开窗前; g_whole 暂停/
  // 恢复引用由 nested begin/end 维护, iters/dbg 在 finalize 释放)。
  struct StepWhileNested {
    bool alloc_done{false};
    void *iters_dev{nullptr};
    void *dbg_dev{nullptr};
    void *cond_dev{nullptr};
    int32_t max_iterations{0};
  };
  StepWhileNested step_while_nested_{};
  // §102 层1: 当前 step_capture_end 关闭的窗口若含 nested WHILE(整步单图),
  // 物化后须由引擎侧发射一次完成该步 — python 侧 whole 形态无 3 段形态的
  // pre/iter/post 显式发射序列, 捕获调用否则静默丢步(步序列整体后移,
  // solver_niter 呈跨步陈旧值)。nested_end 成功恢复后置位; step_capture_end
  // 消费(单次自动发射)后与 step_capture_begin/abort 复位。
  bool step_while_nested_captured_{false};
  // feat/capture-if: 暂停期状态(insert 与 resume 之间)。main_graph = 被暂停
  // 的宿主图, seed_node = 最后加入的 IF 条件节点(resume 的依赖种子)。
  struct CaptureIfPending {
    bool active{false};
    void *main_graph{nullptr};
    void *seed_node{nullptr};
  };
  CaptureIfPending capture_if_pending_{};
  // 捕获恢复种子账目(step_while_nested_begin / capture_if_insert 共同维护):
  // 每次暂停后的恢复都以"最后一个显式节点"为 post 段依赖种子, 它传递性支配
  // 暂停前的全部前沿 —— capture_if 嵌在 WHILE 体内时, nested_end 的恢复种子
  // 必须升级为 IF 节点(否则 post 段与 IF 分支结构性并发)。无 capture_if 时
  // 恒 = cond_node, 零行为变化。step_capture_end/abort 复位。
  void *step_capture_resume_seed_{nullptr};
  // R2 freeze 上传专用 side stream(非 legacy, 非 capturing — 同步上传在
  // 捕获激活期从 legacy 流发起会触发 legacy 隐式同步语义 → 驱动段错误实测;
  // side stream + 同步等待 = 构建期立即执行且不与捕获交互)。
  static void *freeze_upload_stream_;
  // D6: lazily loaded step-while condition kernels (graph_step_while_cond
  // fatbin). `step_while_module_` is the CUmodule; the three CUfunctions are
  // the reset / entry-condition / tail-condition kernels. Null until the
  // first step_graph_wrap_while call; a failed load stays null and every
  // wrap attempt re-warns once and reports -1 (caller falls back to eager).
  void *step_while_module_{nullptr};
  void *step_while_reset_func_{nullptr};
  void *step_while_cond_init_func_{nullptr};
  void *step_while_cond_tail_func_{nullptr};
  // feat/capture-if: IF 分支 set kernels(同 fatbin 模块; 单线程发射,
  // cudaGraphSetConditional 并发 UB 约束同 WHILE 族)。
  void *capture_if_set_func_{nullptr};
  void *capture_if_set_neg_func_{nullptr};
  void *capture_if_set_two_func_{nullptr};
  void ensure_step_while_kernels_loaded();

 private:
  CompileConfig compile_config_;
  StreamManager stream_manager_{Arch::x64};  // re-initialized in constructor after arch is known

  uint64 ndarray_writer_counter_{0};
  uint64 ndarray_reader_counter_{0};
  int global_id_counter_{0};

  // SNode information that requires using Program.
  SNodeFieldMap snode_to_fields_;
  SNodeRwAccessorsBank snode_rw_accessors_bank_;

  std::vector<std::unique_ptr<SNodeTree>> snode_trees_;
  // Lazy cache for `get_snode_by_id`. Invalidated by `add_snode_tree` and `destroy_snode_tree`.
  std::unordered_map<int, SNode *> snode_id_cache_;
  // Adstack-specific state (per-task metadata caches, bytecode cache, size-expr results, generation counters,
  // identity registry, diagnose-time launch snapshot). All adstack-specific surface lives in
  // `program/adstack_size_expr_eval.{h,cpp}`; routed through `adstack_cache()` getter.
  std::unique_ptr<AdStackCache> adstack_cache_;
  std::stack<int> free_snode_tree_ids_;

  std::vector<std::unique_ptr<Function>> functions_;
  std::unordered_map<FunctionKey, Function *> function_map_;

  std::unique_ptr<ProgramImpl> program_impl_;
  float64 total_compilation_time_{0.0};
  static std::atomic<int> num_instances_;
  bool finalized_{false};
  size_t num_offloaded_tasks_on_last_call_{0};
  int batch_replay_depth_{0};

  // TODO: Move ndarrays_ to be managed by runtime
  std::unordered_map<void *, std::unique_ptr<Ndarray>> ndarrays_;
};

}  // namespace quadrants::lang

// Source for the step-graph conditional-iteration (D6) kernels.
//
// After editing, regenerate the pre-built fatbin:
//
//   python scripts/build_step_while_cond_fatbin.py
//
// D6 立项 (docs/D6_conditional_iteration_立项.md §5.1): Program::step_graph_wrap_while
// wraps an already-captured solver-iteration segment graph into an explicit
// conditional-WHILE wrapper graph:
//
//   [reset node] -> [cond_init node] -> WHILE(handle)
//                                        body: [child node(iter segment graph)]
//                                              -> [cond_tail node]
//
// The iteration segment itself is captured by the caller (stream capture,
// Program::step_capture_begin / step_capture_end_retained) and injected as a
// child graph node; these kernels only provide the loop control that CUDA's
// conditional node needs:
//
// - entry condition (cond_init): continue iff the host-baked iteration cap
//   has not been reached. Evaluated exactly once per graph launch, before the
//   first body iteration. This mirrors the eager host loop
//   (`for _ in range(max_iterations)`, mujoqo solver.py:6586) whose first
//   iteration runs unconditionally: nsolving is intentionally NOT consulted
//   here (the solver pre-segment resets it to nworld, and the eager loop
//   likewise always executes its first iteration).
// - tail condition (cond_tail): runs after each body iteration. Continues
//   iff the iteration cap has not been reached AND not every world has
//   converged (nsolving != 0). This is the eager loop's per-iteration
//   `nsolving.arr.read_int([0]) == 0 -> break` (solver.py:6591-6597), moved
//   on-device: the decision points and the solver_niter / overflow data flow
//   are unchanged, only the loop control domain moves from host to device.
//
// All three kernels must be launched with exactly one thread (grid 1x1x1,
// block 1x1x1): concurrent cudaGraphSetConditional calls are undefined
// behaviour (cuda_device_runtime_api.h:476), the same constraint the
// graph_do_while condition kernels and the warp/mjwarp condition kernels
// operate under (see _probe/d6_conditional_graph/d6_conditional_while.cu).
//
// capture_if (feat/capture-if): three IF-branch set kernels, same module.
// The two-handle kernel writes both branch handles from one launch (two
// sequential cudaGraphSetConditional calls in ONE thread are legal; warp's
// set_conditional_if_else_handles_kernel does the same). Values are
// normalized to 0/1: the IF node fires its body iff handle != 0, so this is
// semantically identical to warp's raw `*value` passthrough for every
// nonzero int32 bit pattern.

// IF-only branch: handle = (cond[0] != 0).
extern "C" __global__ void _qd_capture_if_set(cudaGraphConditionalHandle handle,
                                              const int32_t *cond) {
  cudaGraphSetConditional(handle, (*cond != 0) ? 1u : 0u);
}

// ELSE-only branch (no on_true): handle = (cond[0] == 0).
extern "C" __global__ void _qd_capture_if_set_neg(cudaGraphConditionalHandle handle,
                                                  const int32_t *cond) {
  cudaGraphSetConditional(handle, (*cond == 0) ? 1u : 0u);
}

// Dual branch: one launch writes both handles (warp two-single-body-node
// form; CUDA 12.8/12.9 mis-reparent multi-body IF nodes during instantiate,
// fixed in 13.0 -- keep the portable shape for the 12.4+ driver range).
extern "C" __global__ void _qd_capture_if_set_two(cudaGraphConditionalHandle handle_true,
                                                  cudaGraphConditionalHandle handle_false,
                                                  const int32_t *cond) {
  cudaGraphSetConditional(handle_true, (*cond != 0) ? 1u : 0u);
  cudaGraphSetConditional(handle_false, (*cond == 0) ? 1u : 0u);
}

#include <cstdint>
#include <cuda_runtime.h>

// Zeroes the per-solve device iteration counter. First node of the wrapper
// graph, so every graph launch restarts the count from 0 (no host-side reset
// launch, no memset node needed).
extern "C" __global__ void _qd_step_while_reset(int32_t *iters) {
  *iters = 0;
}

// Entry condition kernel. `iters` is always 0 here (reset node runs first on
// the same dependency edge), so this is `max_iterations > 0` in practice; the
// explicit read keeps the semantics independent of node ordering assumptions.
extern "C" __global__ void _qd_step_while_cond_init(cudaGraphConditionalHandle handle,
                                                    const int32_t *nsolving,
                                                    const int32_t *iters,
                                                    int32_t max_iterations,
                                                    int32_t *dbg) {
  unsigned int cont = (*iters < max_iterations) ? 1u : 0u;
  if (dbg != nullptr) {
    atomicAdd(&dbg[0], 1);        // init runs
    dbg[1] = *iters;              // entry seen cap-counter value
    dbg[2] = max_iterations;
    dbg[3] = *nsolving;
  }
  cudaGraphSetConditional(handle, cont);
}

// Tail condition kernel (D6 E2: the device-side iteration cap). Runs once per
// completed body iteration. The iteration counter is the dead-loop guard: at
// `max_iterations` the WHILE stops even if some world has not converged, so a
// non-converging solve cannot spin forever inside the graph (mjwarp
// solver.py:3990-3993 comment, same policy: the cap forces the loop out; the
// per-world solver_niter / overflow bookkeeping inside the iteration body is
// the decision surface and is untouched by this kernel).
extern "C" __global__ void _qd_step_while_cond_tail(cudaGraphConditionalHandle handle,
                                                    const int32_t *nsolving,
                                                    int32_t *iters,
                                                    int32_t max_iterations,
                                                    int32_t *dbg) {
  int32_t done = atomicAdd(iters, 1) + 1;
  unsigned int cont = ((*nsolving != 0) && (done < max_iterations)) ? 1u : 0u;
  if (dbg != nullptr) {
    atomicAdd(&dbg[4], 1);        // tail runs
    dbg[5] = done;                // last done value
    dbg[6] = *nsolving;           // last convergence value seen
  }
  cudaGraphSetConditional(handle, cont);
}

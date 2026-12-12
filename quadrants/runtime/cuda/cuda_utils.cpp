#include "quadrants/program/program.h"
#include "quadrants/runtime/cuda/cuda_utils.h"
#include "quadrants/rhi/cuda/cuda_context.h"

#include <mutex>
#include <unordered_map>

namespace quadrants::lang {
namespace cuda {

namespace {
// §165e: 指针分类缓存 — on_cuda_device 的干净答案按指针记忆。外部数组参数
// 跨步指针稳定(ARG-STABILITY 同源), 首次干净分类后捕获窗内的探测全部走
// 缓存零驱动调用; 瞬时竞态失败(F5)也由缓存兜住。
std::mutex g_probe_cache_mutex;
std::unordered_map<void *, bool> g_probe_cache;
}  // namespace

bool on_cuda_device(void *ptr) {
  // F5 (2026-12-04, cuda-bringup; ledger §76.16 compute-sanitizer 病址实录):
  // 单次 CU_POINTER_ATTRIBUTE_MEMORY_TYPE 探测会与流序 alloc/free 在途竞态 —
  // 驱动瞬时错(INVALID_VALUE/NOT_INITIALIZED 类)把活的 DEVICE 指针误判为
  // host, 发射路径走错分支(host-resident H2D 套设备指针 → 数据腐蚀)。
  // 修复 = sync-retry: 仅在探测报错(非干净 host 答案)时 cuCtxSynchronize
  // 排空上下文全部流(含 NON_BLOCKING 会话流 — legacy NULL 流同步不覆盖)
  // 后重试一次。干净答案(host/device)零额外开销。
  //
  // §165e capture-safe: 捕获窗激活时 cuCtxSynchronize 非法
  // (CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED) — rod 整步图(QD_STEP_GRAPH)
  // 建窗回放 pre 段时每个 host 指针探测都走 sync-retry → 一次同步即废窗,
  // 整步会话静默失败实录(tracer: RuntimeError ... while calling
  // context_synchronize)。捕获期行为:
  //   1. 缓存命中 → 直接用(首次干净分类跨步有效);
  //   2. 未命中 → 免 sync 重试一次(窗内指针均为暖机期已分类的长命数组,
  //      F5 的流序 alloc/free 在途竞态在窗内不存在 — 捕获期发射只录不执);
  //   3. 重试仍失败 → Program::step_capture_poison + 返回 true(device 路径):
  //      窗已被毒化将整体废弃, kernel 节点不执行; 返回 true 使 launcher 走
  //      device 分支避免 host-resident H2D 套设备指针的腐蚀形态。
  {
    std::lock_guard<std::mutex> _(g_probe_cache_mutex);
    auto it = g_probe_cache.find(ptr);
    if (it != g_probe_cache.end()) {
      return it->second;
    }
  }
  auto probe = [](void *p, bool *ok) {
    unsigned int attr_val = 0;
    uint32_t ret_code =
        CUDADriver::get_instance().mem_get_attribute.call(&attr_val, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, (void *)p);
    *ok = (ret_code == CUDA_SUCCESS);
    return *ok && attr_val == CU_MEMORYTYPE_DEVICE;
  };
  bool probe_ok = false;
  bool is_device = probe(ptr, &probe_ok);
  if (!probe_ok) {
    if (program_capture_depth() > 0) {
      is_device = probe(ptr, &probe_ok);
      if (!probe_ok) {
        Program::step_capture_poison(
            fmt::format("on_cuda_device probe failed twice inside capture window (ptr={})", ptr));
        return true;
      }
    } else {
      CUDAContext::get_instance().make_current();
      CUDADriver::get_instance().context_synchronize();
      is_device = probe(ptr, &probe_ok);
    }
  }
  if (probe_ok) {
    std::lock_guard<std::mutex> _(g_probe_cache_mutex);
    g_probe_cache[ptr] = is_device;
  }
  return is_device;
}

}  // namespace cuda
}  // namespace quadrants::lang

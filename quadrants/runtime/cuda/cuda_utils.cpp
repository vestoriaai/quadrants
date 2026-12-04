#include "quadrants/runtime/cuda/cuda_utils.h"
#include "quadrants/rhi/cuda/cuda_context.h"

namespace quadrants::lang {
namespace cuda {

bool on_cuda_device(void *ptr) {
  // F5 (2026-12-04, cuda-bringup; ledger §76.16 compute-sanitizer 病址实录):
  // 单次 CU_POINTER_ATTRIBUTE_MEMORY_TYPE 探测会与流序 alloc/free 在途竞态 —
  // 驱动瞬时错(INVALID_VALUE/NOT_INITIALIZED 类)把活的 DEVICE 指针误判为
  // host, 发射路径走错分支(host-resident H2D 套设备指针 → 数据腐蚀)。
  // 修复 = sync-retry: 仅在探测报错(非干净 host 答案)时 cuCtxSynchronize
  // 排空上下文全部流(含 NON_BLOCKING 会话流 — legacy NULL 流同步不覆盖)
  // 后重试一次。干净答案(host/device)零额外开销。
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
    CUDAContext::get_instance().make_current();
    CUDADriver::get_instance().context_synchronize();
    is_device = probe(ptr, &probe_ok);
  }
  return is_device;
}

}  // namespace cuda
}  // namespace quadrants::lang

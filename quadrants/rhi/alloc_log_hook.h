#pragma once
// QD_ALLOC_LOG 取证钩子(flush-serialize 线 S1): Metal RHI 在 QD_ALLOC_LOG 环境门下注册
// 发射函数, GfxRuntime(runtime.cpp 'R' 事件)调用之。未注册 = no-op。
// 采用函数指针注册而非跨 TU weak symbol -- Mach-O ld 对 weak undef 引用仍会硬错。
#include <cstdint>

namespace quadrants::lang {

using AllocLogFn = void (*)(char kind, unsigned long long gpu_addr, unsigned long long size, void *slot_id);

inline AllocLogFn &alloc_log_hook() {
  static AllocLogFn fn = nullptr;
  return fn;
}

inline void qd_alloc_log_emit(char kind, unsigned long long gpu_addr, unsigned long long size, void *slot_id) {
  AllocLogFn fn = alloc_log_hook();
  if (fn != nullptr) {
    fn(kind, gpu_addr, size, slot_id);
  }
}

}  // namespace quadrants::lang

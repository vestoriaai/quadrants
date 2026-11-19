#pragma once
// QD_ALLOC_LOG 取证钩子(flush-serialize 线 S1): Metal RHI 在 QD_ALLOC_LOG 环境门下注册
// 发射函数, GfxRuntime(runtime.cpp 'R' 事件)调用之。未注册 = no-op。
// 采用函数指针注册而非跨 TU weak symbol -- Mach-O ld 对 weak undef 引用仍会硬错。
//
// A1 移交①(perf/flush-island 线)扩展: alloc_id 生命周期插装。
//   - AllocLogFn 追加 aux1/aux2 两个 u64 通道(旧行为不变: 未用通道 = 0),
//     日志行格式追加两个十进制字段, 供对账脚本区分同一槽位的第几代实例。
//   - 新增 AllocProbeFn 探针: 给定 alloc_id(SyncedPtrStableObjectList 槽位地址),
//     返回 (gen << 1) | live。gen = 该槽位累计被 acquire 的代数(每次 +1),
//     live = guard 尚未 drop(dealloc_memory 未到)。返回 0 = 未知槽位
//     (非 Metal / 未注册 / 该地址从未分配过)。'N'/'H' 路由事件用它判定
//     "路由时刻引用的 alloc_id 是否已死+是第几代", 即 impl_support.h:119
//     槽位复用 ABA 的存活状态对账依据。
#include <cstdint>

namespace quadrants::lang {

using AllocLogFn = void (*)(char kind, unsigned long long gpu_addr, unsigned long long size, void *slot_id,
                            unsigned long long aux1, unsigned long long aux2);

// 返回 (gen << 1) | live; 0 = 未知槽位。见文件头注释。
using AllocProbeFn = unsigned long long (*)(unsigned long long alloc_id);

inline AllocLogFn &alloc_log_hook() {
  static AllocLogFn fn = nullptr;
  return fn;
}

inline AllocProbeFn &alloc_probe_hook() {
  static AllocProbeFn fn = nullptr;
  return fn;
}

inline void qd_alloc_log_emit(char kind, unsigned long long gpu_addr, unsigned long long size, void *slot_id,
                              unsigned long long aux1 = 0, unsigned long long aux2 = 0) {
  AllocLogFn fn = alloc_log_hook();
  if (fn != nullptr) {
    fn(kind, gpu_addr, size, slot_id, aux1, aux2);
  }
}

// 'H' 路由对账事件专用: 现场探针 alloc_id 存活状态。未注册/未知 = 0。
inline unsigned long long qd_alloc_probe(unsigned long long alloc_id) {
  AllocProbeFn fn = alloc_probe_hook();
  return fn != nullptr ? fn(alloc_id) : 0ULL;
}

}  // namespace quadrants::lang

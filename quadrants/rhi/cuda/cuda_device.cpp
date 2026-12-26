#include "quadrants/rhi/cuda/cuda_device.h"
#include "quadrants/rhi/llvm/device_memory_pool.h"

#include "quadrants/jit/jit_module.h"

namespace quadrants::lang {
#include <atomic>
#include <vector>
#include <utility>
bool program_capture_depth();
void *program_capture_stream();
}  // namespace quadrants::lang

namespace quadrants::lang {

namespace cuda {

CudaDevice::CudaDevice() : CudaDevice(/*skip_initialize_memory_pool=*/false) {
}

CudaDevice::CudaDevice(bool skip_initialize_memory_pool) {
  if (!skip_initialize_memory_pool) {
    // graph-capture-external (2026-12-02, TODO §九 "step-graph 默认 ON 恢复"):
    // 预增长捕获专用 arena(64MB, ctor 期 cuMemAlloc 合法) — 外源流捕获
    // (warp wp.ScopedCapture)期间 cuMemAlloc/cuMemAllocAsync 全被禁
    // (capture-unsafe), 此时的小分配从 arena bump 挖(零 driver 调用), 使
    // 外源捕获窗内的冷路径分配存活。单指针释放 = no-op(is_capture_arena_ptr
    // 门), arena 生命周期 = 设备。QD_CUDA_CAPTURE_RESERVE=0 退出。
    static const std::size_t capture_reserve = [] {
      const char *v = std::getenv("QD_CUDA_CAPTURE_RESERVE");
      if (v != nullptr) {
        return static_cast<std::size_t>(std::atoll(v));
      }
      return static_cast<std::size_t>(64) << 20;
    }();
    if (capture_reserve > 0) {
      CUDADriver::get_instance().init_capture_arena(capture_reserve);
    }
  }
}

CudaDevice::AllocInfo CudaDevice::get_alloc_info(const DeviceAllocation handle) {
  validate_device_alloc(handle);
  return allocations_[handle.alloc_id];
}

RhiResult CudaDevice::allocate_memory(const AllocParams &params, DeviceAllocation *out_devalloc) {
  AllocInfo info;

  auto &mem_pool = DeviceMemoryPool::get_instance(Arch::cuda, /*merge_upon_release=*/true);

  bool managed = params.host_read || params.host_write;
  void *ptr = mem_pool.allocate(params.size, DeviceMemoryPool::page_size, managed);
  if (ptr == nullptr) {
    return RhiResult::out_of_memory;
  }

  info.ptr = ptr;
  info.size = params.size;
  info.is_imported = false;
  info.use_cached = false;
  info.use_preallocated = false;

  // graph-capture-external: sync memset banned inside capture — async on the
  // non-blocking fallback stream (ordering caveat: scratch arrays are fully
  // written before use; documented in TODO §九).
  CUDADriver::get_instance().memset_capture_safe((void *)info.ptr, 0, info.size,
                                                   quadrants::lang::program_capture_depth() > 0
                                                       ? quadrants::lang::program_capture_stream()
                                                       : nullptr);

  *out_devalloc = DeviceAllocation{};
  out_devalloc->alloc_id = allocations_.size();
  out_devalloc->device = this;

  allocations_.push_back(info);
  return RhiResult::success;
}

DeviceAllocation CudaDevice::allocate_memory_runtime(const LlvmRuntimeAllocParams &params) {
  AllocInfo info;
  bool capture_pool_fallback_memset_done = false;
  bool capture_pool_fallback = false;
  info.size = quadrants::iroundup(params.size, quadrants_page_size);
  if (info.size == 0) {
    info.ptr = nullptr;
  } else if (params.use_memory_pool) {
    // CPU-10 补充 26 (capture line): nullptr = legacy stream, forbidden while
    // capturing — route to the capture stream (legal graph memory node).
    void *cap_stream = quadrants::lang::program_capture_depth() > 0
                           ? quadrants::lang::program_capture_stream()
                           : nullptr;
    static std::atomic<int> dbg{0};
    if (std::getenv("QD_CAPTURE_BACKTRACE") != nullptr && dbg++ < 3) {
      std::fprintf(stderr, "[alloc-route] depth=%d stream=%p size=%zu\n",
                   quadrants::lang::program_capture_depth(), cap_stream, info.size);
    }
    // graph-capture-external (2026-12-02): 外源捕获(程序级 capture_depth==0,
    // warp ScopedCapture 等)期间 cuMemAlloc/cuMemAllocAsync 全为 capture-unsafe
    // (900/906)。回退 = caching pool 宿主级子分配 — ctor 预增长的 64MB 空闲块
    // 使其零 driver 调用(见 ctor 注)。dealloc: mem_free_async 在捕获窗关闭后
    // 执行(ndarray 生存期 ≫ 捕获窗), 合法。
    try {
      CUDADriver::get_instance().malloc_async((void **)&info.ptr, info.size, cap_stream);
    } catch (const std::string &) {
      // QD_ERROR 路径抛 std::string(Logger::error `throw s`), 非 std::exception。
      // malloc_async 内部已回退 arena; arena 枯竭才抛到这里。
      DeviceAllocation fail_alloc;
      fail_alloc.alloc_id = kDeviceAllocationFailed;
      fail_alloc.device = this;
      return fail_alloc;
    }
    if (CUDADriver::is_capture_arena_ptr(info.ptr)) {
      capture_pool_fallback = true;
    }
    // 捕获回退分配的清零: sync memset 被禁(隐式同步), 走非阻塞回退流的
    // async memset(不同步, THREAD_LOCAL 捕获下合法; 图外执行, 时序 = 分配
    // 后任何捕获图重放前 — CUDA 同一设备流序保证)。零后跳过尾部 sync memset。
    bool capture_pool_fallback_memset_done = false;
    if (capture_pool_fallback) {
      static CUstream fb_stream = nullptr;
      if (fb_stream == nullptr) {
        CUDADriver::get_instance().stream_create(&fb_stream, 0x1 /*CU_STREAM_NON_BLOCKING*/);
      }
      if (fb_stream != nullptr) {
        CUDADriver::get_instance().memset_async((void *)info.ptr, 0, info.size, fb_stream);
        capture_pool_fallback_memset_done = true;
      }
    }
  } else {
    info.ptr =
        DeviceMemoryPool::get_instance(Arch::cuda, /*merge_upon_release=*/true).allocate_with_cache(this, params);

    if (!info.ptr) {
      DeviceAllocation fail_alloc;
      fail_alloc.alloc_id = kDeviceAllocationFailed;
      fail_alloc.device = this;

      return fail_alloc;
    }
  }

  if (info.ptr && !capture_pool_fallback_memset_done) {
    // CPU-10 补充 26 (capture line): sync memset is forbidden while
    // capturing — async variant on the capture stream (same arguments).
    if (void *zs = quadrants::lang::program_capture_depth() > 0
                       ? quadrants::lang::program_capture_stream()
                       : nullptr) {
      // D8 async: byte-count semantics identical to the sync variant above
      CUDADriver::get_instance().memset_async((void *)info.ptr, 0, info.size, zs);
    } else {
      // graph-capture-external: 外源捕获下 sync memset 被禁(隐式同步) —
      // 回退非阻塞回退流 async(图外执行; 使用方先写后读纪律, TODO §九)。
      CUDADriver::get_instance().memset_capture_safe((void *)info.ptr, 0, info.size,
                                                   quadrants::lang::program_capture_depth() > 0
                                                       ? quadrants::lang::program_capture_stream()
                                                       : nullptr);
    }
  }

  info.is_imported = false;
  info.use_cached = true;
  info.use_preallocated = true;
  info.use_memory_pool = params.use_memory_pool;
  // graph-capture-external: 回退分配实际来自 caching pool(非 mem pool) —
  // dealloc 必须走 use_cached 分支(release 回 free list), 否则
  // cuMemFreeAsync 对非池指针报 INVALID_VALUE。
  if (capture_pool_fallback) {
    info.use_memory_pool = false;
  }

  DeviceAllocation alloc;
  alloc.alloc_id = allocations_.size();
  alloc.device = this;

  allocations_.push_back(info);
  return alloc;
}

uint64_t *CudaDevice::allocate_llvm_runtime_memory_jit(const LlvmRuntimeAllocParams &params) {
  // An aborted allocation can leave the result slot untouched. Clear it first so the host detects failure instead
  // of using a stale pointer. Clear and wait on the allocation kernel's stream; a device memset needs no host buffer.
  void *active_stream = get_stream();
  allocation_memset(params.result_buffer, 0, sizeof(uint64), active_stream);
  params.runtime_jit->call<void *, std::size_t, std::size_t>("runtime_memory_allocate_aligned", params.runtime,
                                                             params.size, quadrants_page_size, params.result_buffer);
  allocation_synchronize(active_stream);
  uint64 *ret{nullptr};
  allocation_copy_to_host(&ret, params.result_buffer, sizeof(uint64));
  QD_ERROR_IF(ret == nullptr,
              "Out of CUDA pre-allocated memory. Consider using qd.init(device_memory_fraction=0.9) or "
              "qd.init(device_memory_GB=N) to allocate more GPU memory.");
  return ret;
}

void *CudaDevice::get_stream() {
  return CUDAContext::get_instance().get_stream();
}

void CudaDevice::allocation_memset(void *dst, uint8 value, std::size_t size, void *stream) {
  CUDADriver::get_instance().memset_async(dst, value, size, stream);
}

void CudaDevice::allocation_synchronize(void *stream) {
  CUDADriver::get_instance().stream_synchronize(stream);
}

void CudaDevice::allocation_copy_to_host(void *dst, void *src, std::size_t size) {
  CUDADriver::get_instance().memcpy_device_to_host(dst, src, size);
}

void CudaDevice::dealloc_memory(DeviceAllocation handle) {
  // After reset, all allocations are invalid
  if (allocations_.empty())
    return;

  validate_device_alloc(handle);
  AllocInfo &info = allocations_[handle.alloc_id];

  if (info.size == 0) {
    return;
  }
  if (info.ptr == nullptr) {
    QD_ERROR("the DeviceAllocation is already deallocated");
  }
  QD_ASSERT(!info.is_imported);
  if (CUDADriver::is_capture_arena_ptr(info.ptr)) {
    // graph-capture-external: arena 指针单指针释放 = no-op(生命周期 = 设备)。
    info.ptr = nullptr;
    return;
  }
  if (info.use_memory_pool) {
    // CPU-10 补充 26 (capture line): nullptr = legacy stream, forbidden while
    // capturing — route to the capture stream so the free becomes a legal
    // graph memory node.
    // graph-capture-external: 外源捕获(程序级 depth==0)期间 legacy free 亦禁
    // — 推迟: 入 g_pending_deallocs_, 程序级 depth==0 的下一次 dealloc/alloc
    // 时清(捕获窗关闭后 mem_free_async legacy 合法; 未清即泄漏, 窗口尺度小)。
    static std::vector<std::pair<void *, std::size_t>> g_pending_deallocs;
    if (quadrants::lang::program_capture_depth() > 0) {
      CUDADriver::get_instance().mem_free_async(
          info.ptr, quadrants::lang::program_capture_stream());
    } else {
      if (!g_pending_deallocs.empty()) {
        for (auto [p, sz] : g_pending_deallocs) {
          CUDADriver::get_instance().mem_free_async(p, nullptr);
        }
        g_pending_deallocs.clear();
      }
      try {
        CUDADriver::get_instance().mem_free_async(info.ptr, nullptr);
      } catch (const std::string &) {
        g_pending_deallocs.emplace_back(info.ptr, info.size);
      }
    }
  } else if (info.use_cached) {
    DeviceMemoryPool::get_instance(Arch::cuda, /*merge_upon_release=*/true)
        .release(info.size, (uint64_t *)info.ptr, false);
  } else if (!info.use_preallocated) {
    auto &mem_pool = DeviceMemoryPool::get_instance(Arch::cuda, /*merge_upon_release=*/true);
    mem_pool.release(info.size, info.ptr, true /*release_raw*/);
  }
  info.ptr = nullptr;
}

RhiResult CudaDevice::upload_data(DevicePtr *device_ptr, const void **data, size_t *size, int num_alloc) noexcept {
  if (!device_ptr || !data || !size) {
    return RhiResult::invalid_usage;
  }

  for (int i = 0; i < num_alloc; i++) {
    if (device_ptr[i].device != this || !data[i]) {
      return RhiResult::invalid_usage;
    }

    AllocInfo &info = allocations_[device_ptr[i].alloc_id];
    CUDADriver::get_instance().memcpy_host_to_device((uint8_t *)info.ptr + device_ptr[i].offset, (void *)data[i],
                                                     size[i]);
  }

  return RhiResult::success;
}

RhiResult CudaDevice::readback_data(DevicePtr *device_ptr,
                                    void **data,
                                    size_t *size,
                                    int num_alloc,
                                    const std::vector<StreamSemaphore> &wait_sema) noexcept {
  if (!device_ptr || !data || !size) {
    return RhiResult::invalid_usage;
  }

  for (int i = 0; i < num_alloc; i++) {
    if (device_ptr[i].device != this || !data[i]) {
      return RhiResult::invalid_usage;
    }

    AllocInfo &info = allocations_[device_ptr[i].alloc_id];
    CUDADriver::get_instance().memcpy_device_to_host(data[i], (uint8_t *)info.ptr + device_ptr[i].offset, size[i]);
  }

  return RhiResult::success;
}

RhiResult CudaDevice::map(DeviceAllocation alloc, void **mapped_ptr) {
  AllocInfo &info = allocations_[alloc.alloc_id];
  size_t size = info.size;
  info.mapped = new char[size];
  // FIXME: there should be a better way to do this...
  CUDADriver::get_instance().memcpy_device_to_host(info.mapped, info.ptr, size);
  *mapped_ptr = info.mapped;
  return RhiResult::success;
}

void CudaDevice::unmap(DeviceAllocation alloc) {
  AllocInfo &info = allocations_[alloc.alloc_id];
  CUDADriver::get_instance().memcpy_host_to_device(info.ptr, info.mapped, info.size);
  delete[] static_cast<char *>(info.mapped);
  return;
}

void CudaDevice::memcpy_internal(DevicePtr dst, DevicePtr src, uint64_t size) {
  void *dst_ptr = static_cast<char *>(allocations_[dst.alloc_id].ptr) + dst.offset;
  void *src_ptr = static_cast<char *>(allocations_[src.alloc_id].ptr) + src.offset;
  // §173 判定修正: 同步 DtoD(cuMemcpyDtoD_v2)= 宿主屏障 — 返回即完成, 任何
  // 后续发射(含会话流)所见序正确, 与 4cb7100 教义(enqueue-and-return 的
  // legacy 异步发射零序)不冲突, 保持原形。async 化首版会让 Ndarray::read 的
  // map-after-copy 宿主读经 legacy 流 DtoH 读到未完成 staging(位变实录
  // hash 471a/781e → 7332/aad2), 已回退。
  CUDADriver::get_instance().memcpy_device_to_device(dst_ptr, src_ptr, size);
}

DeviceAllocation CudaDevice::import_memory(void *ptr, size_t size) {
  AllocInfo info;
  info.ptr = ptr;
  info.size = size;
  info.is_imported = true;

  DeviceAllocation alloc;
  alloc.alloc_id = allocations_.size();
  alloc.device = this;

  allocations_.push_back(info);
  return alloc;
}

}  // namespace cuda
}  // namespace quadrants::lang

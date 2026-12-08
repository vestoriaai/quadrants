#include "quadrants/rhi/cuda/cuda_driver.h"

#include "quadrants/common/dynamic_loader.h"
#include "quadrants/rhi/cuda/cuda_context.h"
#include "quadrants/util/environ_config.h"

namespace quadrants::lang {

bool program_capture_depth();
void *program_capture_stream();

std::string get_cuda_error_message(uint32 err) {
  const char *err_name_ptr;
  const char *err_string_ptr;
  CUDADriver::get_instance_without_context().get_error_name(err, &err_name_ptr);
  CUDADriver::get_instance_without_context().get_error_string(err, &err_string_ptr);
  return fmt::format("CUDA Error {}: {}", err_name_ptr, err_string_ptr);
}

CUDADriverBase::CUDADriverBase() {
  disabled_by_env_ = (get_environ_config("QD_ENABLE_CUDA", 1) == 0);
  if (disabled_by_env_) {
    QD_TRACE("CUDA driver disabled by enviroment variable \"QD_ENABLE_CUDA\".");
  }
}

bool CUDADriverBase::load_lib(std::string lib_linux, std::string lib_windows) {
#if defined(QD_PLATFORM_LINUX)
  auto lib_name = lib_linux;
#elif defined(QD_PLATFORM_WINDOWS)
  auto lib_name = lib_windows;
#else
  static_assert(false, "Quadrants CUDA driver supports only Windows and Linux.");
#endif

  loader_ = std::make_unique<DynamicLoader>(lib_name);
  if (!loader_->loaded()) {
    QD_WARN("{} lib not found.", lib_name);
    return false;
  } else {
    QD_TRACE("{} loaded!", lib_name);
    return true;
  }
}

bool CUDADriverBase::check_lib_loaded(std::string lib_linux, std::string lib_windows) {
#if defined(QD_PLATFORM_LINUX)
  auto lib_name = lib_linux;
#elif defined(QD_PLATFORM_WINDOWS)
  auto lib_name = lib_windows;
#else
  static_assert(false, "Quadrants CUDA driver supports only Windows and Linux.");
#endif

  return DynamicLoader::check_lib_loaded(lib_name);
}

std::string get_lib_name_linux(const std::string &lib_name, int version) {
  return "lib" + lib_name + ".so." + std::to_string(version);
}

std::string get_lib_name_windows(const std::string &lib_name, const std::string &win_arch_name, int version) {
  return lib_name + win_arch_name + std::to_string(version) + ".dll";
}

bool CUDADriverBase::try_load_lib_any_version(const std::string &lib_name,
                                              const std::string &win_arch_name,
                                              const std::vector<int> &versions_to_try) {
  // Check if any versions of this lib are already loaded.
  for (auto version : versions_to_try) {
    std::string lib_name_linux = get_lib_name_linux(lib_name, version);
    std::string lib_name_windows = get_lib_name_windows(lib_name, win_arch_name, version);
    if (check_lib_loaded(lib_name_linux, lib_name_windows)) {
      load_lib(lib_name_linux, lib_name_windows);
      return true;
    }
  }

  // Try load any version of this lib if none of them are loaded.
  bool loaded = false;
  if (!loaded) {
#ifdef WIN32
    for (auto version : versions_to_try) {
      std::string lib_name_windows = get_lib_name_windows(lib_name, win_arch_name, version);
      loader_ = std::make_unique<DynamicLoader>(lib_name_windows);
      loaded = loader_->loaded();
      if (loaded) {
        break;
      }
    }
#else
    for (auto version : versions_to_try) {
      std::string lib_name_linux = get_lib_name_linux(lib_name, version);
      loader_ = std::make_unique<DynamicLoader>(lib_name_linux);
      loaded = loader_->loaded();
      if (loaded) {
        break;
      }
    }
    if (!loaded) {
      // Use the default version on linux.
      std::string lib_name_linux = "lib" + lib_name + ".so";
      loader_ = std::make_unique<DynamicLoader>(lib_name_linux);
      loaded = loader_->loaded();
    }
#endif
  }
  return loaded;
}

bool CUDADriver::detected() {
  return !disabled_by_env_ && cuda_version_valid_ && loader_->loaded();
}

CUDADriver::CUDADriver() {
  if (!load_lib("libcuda.so", "nvcuda.dll"))
    return;

  loader_->load_function("cuGetErrorName", get_error_name);
  loader_->load_function("cuGetErrorString", get_error_string);
  loader_->load_function("cuDriverGetVersion", driver_get_version);

  int version;
  driver_get_version(&version);
  QD_TRACE("CUDA driver API (v{}.{}) loaded.", version / 1000, version % 1000 / 10);

  // CUDA versions should >= 10.
  if (version < 10000) {
    QD_WARN("The Quadrants CUDA backend requires at least CUDA 10.0, got v{}.{}.", version / 1000, version % 1000 / 10);
    return;
  }

  cuda_version_valid_ = true;
  version_major_ = version / 1000;
  version_minor_ = version % 1000 / 10;

#define PER_CUDA_FUNCTION(name, symbol_name, ...) \
  name.set(loader_->load_function(#symbol_name)); \
  name.set_lock(&lock_);                          \
  name.set_names(#name, #symbol_name);
#include "quadrants/rhi/cuda/cuda_driver_functions.inc.h"
#undef PER_CUDA_FUNCTION
}

// This is for initializing the CUDA driver itself
CUDADriver &CUDADriver::get_instance_without_context() {
  // Thread safety guaranteed by C++ compiler
  // Note this is never deleted until the process finishes
  static CUDADriver *instance = new CUDADriver();
  return *instance;
}

CUDADriver &CUDADriver::get_instance() {
  // initialize the CUDA context so that the driver APIs can be called later
  CUDAContext::get_instance();
  return get_instance_without_context();
}

// graph-capture-external arena(重建 2026-12-04, §76 追踪十六: 原实现随
// 工作树未提交件遗失 — 依使用语义重建: 设备 bump 分配器, 外源捕获窗内的
// 冷路径分配从 arena 挖(零 driver 调用), 单指针释放 = no-op
// (is_capture_arena_ptr 门), arena 生命周期 = 设备)。
namespace {
struct CaptureArena {
  std::mutex mut;
  void *base{nullptr};
  std::size_t size{0};
  std::size_t used{0};
};
CaptureArena g_capture_arena;
}  // namespace

bool CUDADriver::capture_arena_active() {
  std::lock_guard<std::mutex> _(g_capture_arena.mut);
  return g_capture_arena.base != nullptr && g_capture_arena.used > 0;
}

bool CUDADriver::is_capture_arena_ptr(void *ptr) {
  std::lock_guard<std::mutex> _(g_capture_arena.mut);
  if (g_capture_arena.base == nullptr) {
    return false;
  }
  auto *p = static_cast<uint8 *>(ptr);
  auto *b = static_cast<uint8 *>(g_capture_arena.base);
  return p >= b && p < b + g_capture_arena.size;
}

void *CUDADriver::capture_arena_alloc(std::size_t size) {
  std::lock_guard<std::mutex> _(g_capture_arena.mut);
  // R-DEF-5 fix (2026-12-05, cuda-bringup; ledger §83.1.9): bump allocations
  // MUST be 128-byte aligned - kernel arg buffers are read by kernels whose
  // ABI/vectorized loads assume launcher-staging alignment (the pinned
  // staging path is 128-aligned), and a raw-size bump produces offsets like
  // 0x18/0x98 -> misaligned vector loads -> CUDA_ERROR_ILLEGAL_ADDRESS that
  // surfaces on the next driver call (cuModuleLoadDataEx/GetFunction, R-line
  // observation). 128 matches the pinned staging alignment.
  constexpr std::size_t kArenaAlign = 128;
  const std::size_t aligned_used = (g_capture_arena.used + (kArenaAlign - 1)) & ~(kArenaAlign - 1);
  if (g_capture_arena.base == nullptr || aligned_used + size > g_capture_arena.size) {
    return nullptr;
  }
  void *p = static_cast<uint8 *>(g_capture_arena.base) + aligned_used;
  g_capture_arena.used = aligned_used + size;
  return p;
}

void CUDADriver::init_capture_arena(std::size_t bytes) {
  std::lock_guard<std::mutex> _(g_capture_arena.mut);
  if (g_capture_arena.base != nullptr) {
    return;
  }
  CUDAContext::get_instance().make_current();
  CUDADriver::get_instance().malloc(&g_capture_arena.base, bytes);
  g_capture_arena.size = bytes;
}

void CUDADriver::memset_capture_safe(void *dst, uint8 value, std::size_t size, CUstream stream) {
  // 捕获窗内: memset 入捕获流(图节点); 窗外: 原流 async(与
  // memcpy_htod_capture_safe 对称)。
  CUstream s = stream;
  if (quadrants::lang::program_capture_depth() > 0) {
    if (void *cap = quadrants::lang::program_capture_stream()) {
      s = reinterpret_cast<CUstream>(cap);
    }
  }
  // K4 fix (2026-12-04, cuda-bringup): 窗外 nullptr 回退当前发射流(thread_local
  // CUDAContext::stream_), 而非硬编码 legacy — 会话流(NON_BLOCKING, 与 legacy
  // 无隐式同步)上分配清零必须与该流上的后续写有序。stream_ == nullptr(默认
  // 态)⇒ legacy, 行为逐位不变。
  if (s == nullptr) {
    s = reinterpret_cast<CUstream>(CUDAContext::get_instance().get_stream());
  }
  memset_async.call(dst, value, size, s);
}

void CUDADriver::malloc_async(void **dev_ptr, size_t size, CUstream stream) {
  // R-DEF-2 fix (2026-12-04, cuda-bringup; ledger §83.1.5): an in-window
  // cuMemAllocAsync bakes a graph MEMORY ALLOC node into the captured graph -
  // the exec then rejects its second cuGraphLaunch
  // (CUDA_ERROR_INVALID_VALUE, single-shot; 6 MEM_ALLOC nodes at nw>=512,
  // R-line _scan_nodes). Route in-window allocations through the capture
  // arena instead: zero driver calls (no nodes), device-lifetime storage,
  // replay-stable addresses. Arena exhausted -> fall back to the pool path
  // (rare overflow keeps the pre-fix single-shot behavior).
  if (program_capture_depth() > 0) {
    if (void *p = capture_arena_alloc(size)) {
      *dev_ptr = p;
      return;
    }
  }
  if (CUDAContext::get_instance().supports_mem_pool()) {
    malloc_async_impl(dev_ptr, size, stream);
  } else {
    malloc(dev_ptr, size);
  }
}

void CUDADriver::mem_free_async(void *dev_ptr, CUstream stream) {
  // R-DEF-2: arena-derived pointers are never freed (device-lifetime arena,
  // F4/malloc_async routing) - a cuMemFreeAsync on them is INVALID_VALUE.
  if (is_capture_arena_ptr(dev_ptr)) {
    return;
  }
  if (CUDAContext::get_instance().supports_mem_pool()) {
    mem_free_async_impl(dev_ptr, stream);
  } else {
    mem_free(dev_ptr);
  }
}

CUSPARSEDriver::CUSPARSEDriver() {
}

CUSPARSEDriver &CUSPARSEDriver::get_instance() {
  static CUSPARSEDriver *instance = new CUSPARSEDriver();
  return *instance;
}

bool CUSPARSEDriver::load_cusparse() {
  /*
  Load the cuSparse lib whose version follows the CUDA driver's version.
  See load_cusolver() for more information.
  */
  // Get the CUDA Driver's version
  int cuda_version = CUDADriver::get_instance().get_version_major();
  // Try to load the cusparse lib whose version is derived from the CUDA driver
  cusparse_loaded_ = try_load_lib_any_version("cusparse", "64_", {cuda_version, cuda_version - 1});
  if (!cusparse_loaded_) {
    return false;
  }
#define PER_CUSPARSE_FUNCTION(name, symbol_name, ...) \
  name.set(loader_->load_function(#symbol_name));     \
  name.set_lock(&lock_);                              \
  name.set_names(#name, #symbol_name);
#include "quadrants/rhi/cuda/cusparse_functions.inc.h"
#undef PER_CUSPARSE_FUNCTION
  return cusparse_loaded_;
}

CUSOLVERDriver::CUSOLVERDriver() {
}

CUSOLVERDriver &CUSOLVERDriver::get_instance() {
  static CUSOLVERDriver *instance = new CUSOLVERDriver();
  return *instance;
}

bool CUSOLVERDriver::load_cusolver() {
  /*
  Load the cuSolver lib whose version follows the CUDA driver's version.
  Note that cusolver's filename is NOT necessarily the same with CUDA Toolkit
  (on Windows). For instance, CUDA Toolkit 12.2 ships a cusolver64_11.dll
  (checked on 2023.7.13) Therefore, the following function attempts to load a
  cusolver lib which is one version backward from the CUDA Driver's version.
  */
  // Get the CUDA Driver's version
  int cuda_version = CUDADriver::get_instance().get_version_major();
  // Try to load the cusolver lib whose version is derived from the CUDA driver
  cusolver_loaded_ = try_load_lib_any_version("cusolver", "64_", {cuda_version, cuda_version - 1});
  if (!cusolver_loaded_) {
    return false;
  }
#define PER_CUSOLVER_FUNCTION(name, symbol_name, ...) \
  name.set(loader_->load_function(#symbol_name));     \
  name.set_lock(&lock_);                              \
  name.set_names(#name, #symbol_name);
#include "quadrants/rhi/cuda/cusolver_functions.inc.h"
#undef PER_CUSOLVER_FUNCTION
  return cusolver_loaded_;
}

CUBLASDriver::CUBLASDriver() {
}

CUBLASDriver &CUBLASDriver::get_instance() {
  static CUBLASDriver *instance = new CUBLASDriver();
  return *instance;
}

bool CUBLASDriver::load_cublas() {
  /* Load a versioned cuBLAS SONAME (e.g. libcublas.so.12) rather than the unversioned libcublas.so. In a PyTorch
   * environment torch has already loaded its own cuBLAS; matching a versioned SONAME reuses torch's copy, whereas
   * libcublas.so would pull in a second, conflicting system cuBLAS.
   *
   * FIXME: the version list is hardcoded. Ideally we would both derive fresh-load candidates from the detected driver
   * version (like load_cusolver()/load_cusparse()) and still scan a broad set for torch's already-loaded cuBLAS.
   */
  cublas_loaded_ = try_load_lib_any_version("cublas", "64_", {11, 12, 13});
  if (!cublas_loaded_) {
    return false;
  }
#define PER_CUBLAS_FUNCTION(name, symbol_name, ...) \
  name.set(loader_->load_function(#symbol_name));   \
  name.set_lock(&lock_);                            \
  name.set_names(#name, #symbol_name);
#include "quadrants/rhi/cuda/cublas_functions.inc.h"
#undef PER_CUBLAS_FUNCTION
  return cublas_loaded_;
}

}  // namespace quadrants::lang

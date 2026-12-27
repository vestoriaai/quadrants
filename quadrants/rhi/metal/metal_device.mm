#include "quadrants/rhi/metal/metal_device.h"
#include <CommonCrypto/CommonDigest.h>
#include <sys/stat.h>
#include <unordered_map>
#include <unordered_set>
#include <mutex>
#include <dispatch/dispatch.h>
#include <spawn.h>
#include <fcntl.h>
#include <vector>
#include <string>
extern char **environ;
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#include <glob.h>
#include <chrono>
#include <thread>
#include "quadrants/rhi/device.h"
#include "quadrants/rhi/device_capability.h"
#include "quadrants/rhi/impl_support.h"
#include "quadrants/rhi/alloc_log_hook.h"
#include "spirv_msl.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>

namespace quadrants::lang {
namespace metal {

#include "quadrants/rhi/metal/metal_rhi_enum_mappings.h"

// [H1 管线缓存] ----------------------------------------------------------------
// 目标:把对 Apple XPC 编译守护进程的依赖从"每进程 444 次"(222 get_mtl_library +
// 222 newComputePipelineState,io_test 实测)降到每 kernel 生命周期 1 次。
// 守护进程间歇性停摆时(TODO.md H1: 同一 315KB MSL CLI 1.3s / XPC 路径分钟级~∞),
// 命中缓存路径完全不经过守护进程。QD_PIPELINE_CACHE=0 回退旧路径。
namespace {

std::mutex g_pipeline_cache_mu;
std::unordered_map<std::string, MTLLibrary_id> g_metallib_cache;   // key -> retained
id<MTLBinaryArchive> g_binary_archive = nil;
std::string g_archive_path;
std::unordered_set<std::string> g_archive_added;   // 本进程已 add 的管线名
int g_archive_unserialized = 0;
bool g_archive_disabled = false;   // 损坏/异常后本进程禁用(H2)
std::unordered_set<std::string> g_archive_names;   // 已归档管线名(持久化清单)
bool g_archive_names_dirty = false;

// H3: 库编译离线化 —— MSL→AIR 也走 Apple 编译守护进程, 窗口外同样楔死(实录:
// archive 全命中的进程卡在下一个 kernel 的 newLibraryWithSource)。缓存未命中时
// 改为子进程调离线 metal CLI(不经守护进程)编 metallib 再 newLibraryWithData,
// 同时保证 archive 录制与查找用的是同一份 AIR(否则窗口内 daemon AIR 录的 PSO,
// 窗口外 CLI AIR 查不到)。
// 返回 CLI 前缀 argv。cryptex 挂载目录对 glob 不可列举(重启后实测), 默认经
// /usr/bin/xcrun 解析 Metal Toolchain; QD_METAL_CLI 可指定绝对路径。
std::vector<std::string> qd_metal_cli_prefix() {
  if (const char *e = std::getenv("QD_METAL_CLI")) return {e};
  if (access("/usr/bin/xcrun", X_OK) == 0) return {"/usr/bin/xcrun", "-sdk", "macosx", "metal"};
  return {};
}

// 子进程运行 argv, 超时 kill。返回 true = 退出码 0。
bool qd_run_with_timeout(const std::vector<std::string> &args, double timeout_s) {
  std::vector<char *> argv;
  for (auto &a : args) argv.push_back(const_cast<char *>(a.c_str()));
  argv.push_back(nullptr);
  posix_spawn_file_actions_t fa;
  posix_spawn_file_actions_init(&fa);
  posix_spawn_file_actions_addopen(&fa, 1, "/dev/null", O_WRONLY, 0);
  posix_spawn_file_actions_addopen(&fa, 2, "/dev/null", O_WRONLY, 0);
  pid_t pid = 0;
  int rc = posix_spawn(&pid, argv[0], &fa, nullptr, argv.data(), environ);
  posix_spawn_file_actions_destroy(&fa);
  if (rc != 0) return false;
  auto t0 = std::chrono::steady_clock::now();
  int status = 0;
  while (true) {
    pid_t r = waitpid(pid, &status, WNOHANG);
    if (r == pid) return WIFEXITED(status) && WEXITSTATUS(status) == 0;
    if (r < 0) return false;
    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > timeout_s) {
      kill(pid, SIGKILL);
      waitpid(pid, &status, 0);
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
}

// MSL→metallib 离线编译(与 tools/prime_pipelines.py 同旗标)。成功返回 true。
bool qd_cli_compile_metallib(const std::string &src_text, bool lv30, bool fast_math, const std::string &out_path) {
  static const std::vector<std::string> cli = qd_metal_cli_prefix();
  if (cli.empty()) return false;
  char tmpl[] = "/tmp/qd_cli_XXXXXX";
  if (mkdtemp(tmpl) == nullptr) return false;
  std::string dir(tmpl), src = dir + "/k.metal", air = dir + "/k.air", lib = dir + "/k.metallib";
  std::FILE *f = std::fopen(src.c_str(), "w");
  if (f == nullptr) return false;
  std::fwrite(src_text.data(), 1, src_text.size(), f);
  std::fclose(f);
  std::vector<std::string> flags;
  if (!fast_math) flags.push_back("-fno-fast-math");
  if (lv30) flags.push_back("-std=metal3.0");
  std::vector<std::string> c1(cli);
  c1.insert(c1.end(), flags.begin(), flags.end());
  c1.insert(c1.end(), {"-c", src, "-o", air});
  std::vector<std::string> c2(cli);
  c2.insert(c2.end(), flags.begin(), flags.end());
  c2.insert(c2.end(), {air, "-o", lib});
  bool ok = qd_run_with_timeout(c1, 120.0) && qd_run_with_timeout(c2, 120.0);
  if (ok) ok = (std::rename(lib.c_str(), out_path.c_str()) == 0);
  std::remove(src.c_str());
  std::remove(air.c_str());
  std::remove(lib.c_str());
  rmdir(dir.c_str());
  return ok;
}

void qd_archive_load_names_locked() {
  std::FILE *nf = std::fopen((g_archive_path + ".names").c_str(), "r");
  if (nf == nullptr) return;
  char buf[1024];
  while (std::fgets(buf, sizeof(buf), nf) != nullptr) {
    std::string s(buf);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
    if (!s.empty()) g_archive_names.insert(s);
  }
  std::fclose(nf);
}

// H2: 退出时统一序列化(静态析构 = 进程退出钩子)。此前"每 add 全量重写一次"
// 在 run1 连写 262 次后产生损坏容器, run2 加载即 out_of_range→abort(实录);
// 单次收尾写把损坏暴露面从 O(N) 降到 1, 丢批的代价只是下次进程重编译
// (kernel 名已内容寻址化, 重编译后仍会以同名归档, 进度可累积)。
void qd_archive_serialize_locked() {
  if (g_binary_archive == nil || g_archive_path.empty()) return;
  if (g_archive_unserialized == 0 && !g_archive_names_dirty) return;
  if (g_archive_unserialized > 0) {
  NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:g_archive_path.c_str()]];
  NSError *serr = nil;
  if (![g_binary_archive serializeToURL:url error:&serr]) {
    if (std::getenv("QD_PIPELINE_LOG")) {
      std::fprintf(stderr, "[Metal] archive serialize failed: %s\n",
                   serr.localizedDescription ? serr.localizedDescription.UTF8String : "?");
      std::fflush(stderr);
    }
  }
  }
  // H2: 同步落管线名清单 —— STRICT 熔丝的"搜索前拒绝"依据(搜索 miss 路径
  // 也要过守护进程, 窗口外连搜索都会楔死, 必须在搜索前用名单拦截)。
  std::FILE *nf = std::fopen((g_archive_path + ".names").c_str(), "w");
  if (nf != nullptr) {
    for (const auto &n : g_archive_names) std::fputs(n.c_str(), nf), std::fputc('\n', nf);
    std::fclose(nf);
  }
  g_archive_unserialized = 0;
  g_archive_names_dirty = false;
}

struct QdArchiveFlushAtExit {
  ~QdArchiveFlushAtExit() {
    try {
      std::lock_guard<std::mutex> lock(g_pipeline_cache_mu);
      qd_archive_serialize_locked();
    } catch (...) {
    }
  }
};
static QdArchiveFlushAtExit g_archive_flush_at_exit;

bool qd_pipeline_cache_enabled() {
  const char *v = std::getenv("QD_PIPELINE_CACHE");
  return v == nullptr || v[0] != '0';
}

std::string qd_pipeline_cache_dir(const MetalDevice &device) {
  const char *home = std::getenv("HOME");
  std::string base = (home ? std::string(home) : std::string("/tmp")) + "/.cache/quadrants/metal";
  NSString *dev_name = device.mtl_device().name;
  std::string dev = dev_name ? std::string(dev_name.UTF8String) : "gpu";
  for (auto &ch : dev) {
    if (!((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '-' || ch == '_')) {
      ch = '_';
    }
  }
  return base + "/" + dev;
}

std::string qd_sha256_hex(const std::string &data) {
  uint8_t digest[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(data.data(), (CC_LONG)data.size(), digest);
  static const char *hex = "0123456789abcdef";
  std::string out;
  out.reserve(CC_SHA256_DIGEST_LENGTH * 2);
  for (uint8_t b : digest) {
    out.push_back(hex[b >> 4]);
    out.push_back(hex[b & 0xF]);
  }
  return out;
}

bool qd_mkdir_p(const std::string &path) {
  std::string cur;
  for (size_t i = 0; i <= path.size(); ++i) {
    if (i == path.size() || path[i] == '/') {
      cur = path.substr(0, i);
      if (!cur.empty() && mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) return false;
    }
  }
  return true;
}

}  // namespace


MetalMemory::MetalMemory(MTLBuffer_id mtl_buffer, bool can_map) : mtl_buffer_(mtl_buffer), can_map_(can_map) {}
MetalMemory::~MetalMemory() {
  if (!dont_destroy_) {
    [mtl_buffer_ release];
  }
}

void MetalMemory::dont_destroy() { dont_destroy_ = true; }

MTLBuffer_id MetalMemory::mtl_buffer() const { return mtl_buffer_; }
size_t MetalMemory::size() const { return (size_t)[mtl_buffer_ length]; }
RhiResult MetalMemory::mapped_ptr(void **mapped_ptr) const {
  if (!can_map_) {
    if (getenv("QD_BLIT_DEBUG") != nullptr) {
      std::fprintf(stderr, "[blitdbg] map FAIL: can_map=false buffer=%p len=%zu\n",
                   (void *)mtl_buffer_, (size_t)[mtl_buffer_ length]);
    }
    return RhiResult::invalid_usage;
  }
  void *ptr = [mtl_buffer_ contents];
  if (ptr == nullptr) {
    if (getenv("QD_BLIT_DEBUG") != nullptr) {
      std::fprintf(stderr, "[blitdbg] map FAIL: contents nil buffer=%p len=%zu\n",
                   (void *)mtl_buffer_, (size_t)[mtl_buffer_ length]);
    }
    return RhiResult::invalid_usage;
  } else {
    *mapped_ptr = ptr;
    return RhiResult::success;
  }
}

MetalImage::MetalImage(MTLTexture_id mtl_texture) : mtl_texture_(mtl_texture) {}
MetalImage::~MetalImage() {
  if (!dont_destroy_) {
    [mtl_texture_ release];
  }
}

void MetalImage::dont_destroy() { dont_destroy_ = true; }

MTLTexture_id MetalImage::mtl_texture() const { return mtl_texture_; }

MetalSampler::MetalSampler(MTLSamplerState_id mtl_sampler_state) : mtl_sampler_state_(mtl_sampler_state) {}
MetalSampler::~MetalSampler() { [mtl_sampler_state_ release]; }

MTLSamplerState_id MetalSampler::mtl_sampler_state() const { return mtl_sampler_state_; }

MetalRasterLibraries::MetalRasterLibraries() : vertex(nil), fragment(nil) {}

MetalRasterFunctions::MetalRasterFunctions() : vertex(nil), fragment(nil) {}

void MetalRasterLibraries::destroy() {
  [vertex release];
  [fragment release];
}

void MetalRasterFunctions::destroy() {
  [vertex release];
  [fragment release];
}

MetalPipeline::MetalPipeline(const MetalDevice &device, MTLLibrary_id mtl_library, MTLFunction_id mtl_function,
                             MTLComputePipelineState_id mtl_compute_pipeline_state, MetalWorkgroupSize workgroup_size)
    : device_(&device), mtl_compute_library_(mtl_library), mtl_compute_function_(mtl_function),
      mtl_compute_pipeline_state_(mtl_compute_pipeline_state), workgroup_size_(workgroup_size) {}

MetalPipeline::MetalPipeline(const MetalDevice &device, MetalRasterLibraries &mtl_libraries,
                             MetalRasterFunctions &mtl_functions, MTLVertexDescriptor *vertex_descriptor,
                             const MetalShaderBindingMapping &mapping, const RasterParams &raster_params)
    : MetalPipeline(device, nil, nil, nil, MetalWorkgroupSize{0, 0, 0}) {
  mtl_raster_libraries_ = std::move(mtl_libraries);
  mtl_raster_functions_ = std::move(mtl_functions);
  vertex_descriptor_ = vertex_descriptor;
  binding_mapping_ = mapping;
  raster_params_ = raster_params;
  is_raster_pipeline_ = true;
}

MetalPipeline::~MetalPipeline() {
  [mtl_compute_pipeline_state_ release];
  [mtl_compute_function_ release];
  [mtl_compute_library_ release];

  for (auto &pipe : built_pipelines_) {
    [pipe.second release];
  }

  mtl_raster_libraries_.destroy();
  mtl_raster_functions_.destroy();
}

MetalPipeline *MetalPipeline::create_compute_pipeline(const MetalDevice &device, const uint32_t *spv_data,
                                                      size_t spv_size, const std::string &name) {
  RHI_ASSERT((size_t)spv_data % sizeof(uint32_t) == 0);
  RHI_ASSERT(spv_size % sizeof(uint32_t) == 0);
  spirv_cross::CompilerMSL compiler(spv_data, spv_size / sizeof(uint32_t));
  spirv_cross::CompilerMSL::Options options{};
  options.enable_decoration_binding = true;

  // Choose a proper msl version according to the device capability.
  DeviceCapabilityConfig caps = device.get_caps();
  bool feature_simd_scoped_permute_operations = caps.contains(DeviceCapability::spirv_has_subgroup_vote) ||
                                                caps.contains(DeviceCapability::spirv_has_subgroup_ballot);
  bool feature_simd_scoped_reduction_operations = caps.contains(DeviceCapability::spirv_has_subgroup_arithmetic);

  if (feature_simd_scoped_permute_operations || feature_simd_scoped_reduction_operations) {
    // Subgroups are only supported in Metal 2.1 and up.
    options.set_msl_version(2, 1, 0);
  }
  bool feature_64_bit_integer_math = caps.contains(DeviceCapability::spirv_has_int64);
  if (feature_64_bit_integer_math) {
    options.set_msl_version(2, 3, 0);
  }
  // OpAtomicFAddEXT -> SPIRV-Cross emits `atomic_float` / atomic_fetch_add_explicit, which require
  // Metal Shading Language 3.0. Without this (and a matching MTLCompileOptions languageVersion in
  // get_mtl_library), newLibraryWithSource fails with "unknown type name 'atomic_float'" and the
  // subsequent nil computeFunction triggers an ObjC assert (Abort trap: 6).
  if (caps.contains(DeviceCapability::spirv_has_atomic_float_add) ||
      caps.contains(DeviceCapability::spirv_has_atomic_float)) {
    options.set_msl_version(3, 0, 0);
  }

  compiler.set_msl_options(options);

  std::string msl = "";
  try {
    msl = compiler.compile();
  } catch (const spirv_cross::CompilerError &e) {
    std::array<char, 4096> msgbuf;
    snprintf(msgbuf.data(), msgbuf.size(), "(spirv-cross compiler) %s: %s", name.c_str(), e.what());
    RHI_LOG_ERROR(msgbuf.data());
    return nullptr;
  }

  if (const char *dump = std::getenv("QD_DUMP_MSL")) {
    if (std::string(dump) == "1") {
      fprintf(stderr, "=== MSL for kernel '%s' ===\n%s\n=== END MSL ===\n", name.c_str(), msl.c_str());
    }
  }

  MTLLibrary_id mtl_library = device.get_mtl_library(msl);
  if (mtl_library == nil) {
    return nullptr;
  }

  MTLFunction_id mtl_function = device.get_mtl_function(mtl_library, std::string("main0"));
  if (mtl_function == nil) {
    // Avoid -[MTLComputePipelineDescriptorInternal setComputeFunction:]: `computeFunction must not
    // be nil` which hard-aborts the process (Abort trap: 6) instead of returning RhiResult::error.
    return nullptr;
  }

  const spirv_cross::SPIREntryPoint &entry_point =
      compiler.get_entry_point("main", spv::ExecutionModel::ExecutionModelGLCompute);
  MetalWorkgroupSize workgroup_size{};
  workgroup_size.x = entry_point.workgroup_size.x;
  workgroup_size.y = entry_point.workgroup_size.y;
  workgroup_size.z = entry_point.workgroup_size.z;
  MTLComputePipelineState_id mtl_compute_pipeline_state = nil;
  {
    NSError *err = nil;
    // [挂死诊断] 该调用会 dispatch_sync 到 MTLCompilerConnectionQueue,其块内向
    // com.apple.metal 编译守护进程发同步 XPC 请求(见 TODO.md 卡死条目栈证据)。
    // 守护进程无响应时主线程无限期阻塞——此日志让挂死可归因到具体 kernel。
    if (std::getenv("QD_PIPELINE_LOG") != nullptr) {
      std::fprintf(stderr, "[Metal] compiling pipeline '%s' (msl_bytes=%zu)\n", name.c_str(), msl.size());
      std::fflush(stderr);
    }

    // ---- H1 ② + H2 加固: MTLBinaryArchive 管线缓存 ----
    // 命中 = 完全不触碰编译守护进程;未命中 = 编译 + 记录, 退出时一次序列化。
    // H2 加固(实录两起事故): (a) 损坏容器加载会以 C++ 异常 out_of_range 炸出
    // (→ 无处理者 → abort), 所以 open/create 全程 try/catch, 异常即本进程禁用
    // archive 落回旧路径; (b) add+serialize 曾无锁并发(管线多线程创建), 全程
    // 持 g_pipeline_cache_mu; (c) 序列化收敛到退出钩子(64 条检查点)。
    if (qd_pipeline_cache_enabled() && std::getenv("QD_PIPELINE_ARCHIVE") != nullptr) {
      if (@available(macOS 11.0, *)) {
        try {
          std::lock_guard<std::mutex> lock(g_pipeline_cache_mu);
          if (g_binary_archive == nil && !g_archive_disabled) {
            g_archive_path = qd_pipeline_cache_dir(device) + "/pipeline_archive.bin";
            MTLBinaryArchiveDescriptor *ad = [[MTLBinaryArchiveDescriptor alloc] init];
            if ([[NSFileManager defaultManager] fileExistsAtPath:[NSString stringWithUTF8String:g_archive_path.c_str()]]) {
              ad.url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:g_archive_path.c_str()]];
            }
            @try {
              g_binary_archive = [device.mtl_device() newBinaryArchiveWithDescriptor:ad error:&err];
            } @catch (...) {
              g_binary_archive = nil;
            }
            [ad release];
            if (g_binary_archive == nil) {
              g_archive_disabled = true;  // 损坏缓存: 本进程不再重试 open(防 abort)
              QD_WARN("[metal_device.mm] binary archive open failed (disabled this run): {}",
                      err.localizedDescription ? std::string(err.localizedDescription.UTF8String) : std::string("nil error"));
            } else {
              qd_archive_load_names_locked();
            }
          }
          id<MTLBinaryArchive> archive = g_archive_disabled ? nil : g_binary_archive;
          if (archive == nil && !g_archive_disabled &&
              std::getenv("QD_PIPELINE_ARCHIVE_STRICT") != nullptr) {
            // H2 熔丝: archive 打不开(损坏已隔离)时窗口外无法安全编译, 直接失败。
            std::fprintf(stderr,
                         "[Metal] STRICT: archive unavailable, refusing daemon compile for '%s' "
                         "(reboot, then run tools/warm_pipelines.py)\n", name.c_str());
            std::fflush(stderr);
            return nullptr;
          }
          if (archive != nil) {
            if (std::getenv("QD_PIPELINE_ARCHIVE_STRICT") != nullptr &&
                g_archive_names.find(name) == g_archive_names.end()) {
              // H2 熔丝(搜索前拒绝): 搜索 miss 路径同样要过守护进程, 窗口外连
              // 搜索都会楔死 —— 用持久化名单在搜索前拦截。名单随序列化同步落盘。
              std::fprintf(stderr,
                           "[Metal] STRICT: pipeline '%s' not in archive name list; refusing "
                           "(reboot, then run tools/warm_pipelines.py)\n", name.c_str());
              std::fflush(stderr);
              return nullptr;
            }
            // H2 语义修正(实录三起): (1) options=0 下 miss 会静默走编译且不记录
            // ("Nothing to serialize"); (2) FailOnBinaryArchiveMiss 下命中必为真
            // 命中; (3) add 的 descriptor 不得挂 binaryArchives(旧实现挂了 add,
            // 与搜索共用同一 pd —— 容器损坏 run2 反序列化 abort 的根因)。
            MTLComputePipelineDescriptor *pd = [[MTLComputePipelineDescriptor alloc] init];
            pd.computeFunction = mtl_function;
            pd.label = [NSString stringWithUTF8String:name.c_str()];
            pd.binaryArchives = @[archive];
            mtl_compute_pipeline_state = [device.mtl_device()
                newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                              reflection:nullptr error:&err];
            if (mtl_compute_pipeline_state != nil) {
              if (g_archive_names.insert(name).second) g_archive_names_dirty = true;
              [pd release];
              return new MetalPipeline(device, mtl_library, mtl_function, mtl_compute_pipeline_state, workgroup_size);
            }
            // archive miss(nil) → 走下方旧路径编译, 成功后用干净 descriptor add
            if (std::getenv("QD_PIPELINE_LOG")) {
              std::fprintf(stderr, "[Metal] archive miss '%s'\n", name.c_str());
              std::fflush(stderr);
            }
            err = nil;
            [pd release];
            if (std::getenv("QD_PIPELINE_ARCHIVE_STRICT") != nullptr) {
              // H2 熔丝(miss 分支): 窗口外的未归档管线只会楔死整条 GPU 队列,
              // 快速失败替代整机卡死。
              std::fprintf(stderr,
                           "[Metal] STRICT: pipeline '%s' not in archive; refusing daemon compile "
                           "outside the cooperative window (reboot, then run tools/warm_pipelines.py)\n",
                           name.c_str());
              std::fflush(stderr);
              return nullptr;
            }
          }
        } catch (...) {
          // Metal 加载/记录路径的 C++ 异常(实测损坏容器 out_of_range): 本进程
          // 禁用 archive, 落回旧 daemon 路径 —— 绝不因缓存机制炸进程。
          std::lock_guard<std::mutex> lock(g_pipeline_cache_mu);
          g_archive_disabled = true;
          g_binary_archive = nil;
          g_archive_path.clear();
          if (std::getenv("QD_PIPELINE_LOG")) {
            std::fprintf(stderr, "[Metal] archive exception, disabled this run, falling back\n");
            std::fflush(stderr);
          }
        }
        // archive 不可用 → 走下方旧路径
      }
    }
    mtl_compute_pipeline_state = [device.mtl_device() newComputePipelineStateWithFunction:mtl_function error:&err];
    // H2: 编译成功 → 记录进 archive(干净 descriptor, 无 binaryArchives —— Apple
    // add 语义), 退出钩子统一序列化。同名管线只在 miss 时 add, 天然去重。
    if (mtl_compute_pipeline_state != nil && qd_pipeline_cache_enabled() && std::getenv("QD_PIPELINE_ARCHIVE") != nullptr) {
      if (@available(macOS 11.0, *)) {
        try {
          std::lock_guard<std::mutex> lock(g_pipeline_cache_mu);
          if (!g_archive_disabled && g_binary_archive != nil && g_archive_added.insert(name).second) {
            MTLComputePipelineDescriptor *pd_add = [[MTLComputePipelineDescriptor alloc] init];
            pd_add.computeFunction = mtl_function;
            pd_add.label = [NSString stringWithUTF8String:name.c_str()];
            NSError *aerr = nil;
            @try {
              [g_binary_archive addComputePipelineFunctionsWithDescriptor:pd_add error:&aerr];
              if (aerr != nil && std::getenv("QD_PIPELINE_LOG")) {
                std::fprintf(stderr, "[Metal] archive add failed ('%s'): %s\n", name.c_str(),
                             aerr.localizedDescription ? aerr.localizedDescription.UTF8String : "?");
              }
            } @catch (...) {
              if (std::getenv("QD_PIPELINE_LOG")) {
                std::fprintf(stderr, "[Metal] archive add exception ('%s'), disabled this run\n", name.c_str());
                std::fflush(stderr);
              }
              g_archive_disabled = true;
            }
            [pd_add release];
            if (!g_archive_disabled) g_archive_names.insert(name);
            g_archive_unserialized += 1;
            if (g_archive_unserialized >= 128) {  // 检查点; 主收尾在退出钩子
              qd_archive_serialize_locked();
            }
          }
        } catch (...) {
        }
      }
    }

    if (mtl_compute_pipeline_state == nil) {
      std::array<char, 4096> msgbuf;
      if (err != nil) {
        snprintf(msgbuf.data(), msgbuf.size(),
                 "cannot create compute pipeline state for kernel '%s' "
                 "(msl_bytes=%zu): %s (code=%d)",
                 name.c_str(), msl.size(), err.localizedDescription.UTF8String, (int)err.code);
      } else {
        // Apple's `com.apple.MTLCompilerService` returned nil pipeline + nil
        // NSError, meaning the XPC service dropped its connection mid-compile.
        // One known trigger is the kernel hitting a per-process memory cap on
        // the XPC service while compiling the AIR; large reverse-grad kernels
        // are the typical offender. Surface the kernel name and MSL byte size
        // so the offending kernel can be targeted without bisecting.
        snprintf(msgbuf.data(), msgbuf.size(),
                 "Apple's Metal compiler service dropped its XPC connection "
                 "while compiling the compute pipeline "
                 "for kernel '%s' (cross-compiled MSL size: %zu bytes), "
                 "returning nil with no NSError. This can "
                 "happen when the cross-compiled kernel is large enough that "
                 "the compiler service exceeds a "
                 "per-process memory budget mid-compile. Reducing the "
                 "cross-compiled MSL / AIR working set for this "
                 "kernel is the most reliable workaround.",
                 name.c_str(), msl.size());
      }
      // Use QD_WARN (log + no-throw) rather than QD_ERROR (log + `throw
      // std::string`). `QD_ERROR` here would unwind through
      // `MetalDevice::create_pipeline`, which is `noexcept` and only catches
      // `std::exception`; `std::string` is not derived from it, so the throw
      // would cross the `noexcept` boundary and trip `std::terminate`,
      // replacing the existing clean `RhiResult::error -> Python RuntimeError`
      // translation path with a fatal process abort. The detailed message above
      // is logged at warn level; the caller's `runtime.cpp:298 QD_ERROR_IF(res
      // != success, ...)` then raises the kernel-name-bearing Python error.
      QD_WARN("[metal_device.mm] {}", msgbuf.data());
      return nullptr;
    }
  }

  return new MetalPipeline(device, mtl_library, mtl_function, mtl_compute_pipeline_state, workgroup_size);
}

MTLRenderPipelineState_id
MetalPipeline::build_mtl_render_pipeline(const MetalRenderPassTargetDetails &renderpass_details) {
  // Create render pipeline
  MTLRenderPipelineDescriptor *rpd = [MTLRenderPipelineDescriptor new];
  rpd.vertexFunction = mtl_raster_functions_.vertex;
  rpd.fragmentFunction = mtl_raster_functions_.fragment;
  rpd.inputPrimitiveTopology = topotype2mtl(raster_params_.prim_topology);
  rpd.vertexDescriptor = vertex_descriptor_;

  rpd.depthAttachmentPixelFormat = format2mtl(renderpass_details.depth_attach_format);

  for (int i = 0; i < renderpass_details.color_attachments.size(); i++) {
    MTLPixelFormat format = format2mtl(renderpass_details.color_attachments[i].first);
    rpd.colorAttachments[i].pixelFormat = format;
  }

  for (int i = 0; i < raster_params_.blending.size(); i++) {
    BlendingParams blending = raster_params_.blending[i];
    rpd.colorAttachments[i].blendingEnabled = blending.enable;
    rpd.colorAttachments[i].rgbBlendOperation = blendop2mtl(blending.color.op);
    rpd.colorAttachments[i].alphaBlendOperation = blendop2mtl(blending.alpha.op);
    rpd.colorAttachments[i].destinationRGBBlendFactor = blendfactor2mtl(blending.color.dst_factor);
    rpd.colorAttachments[i].sourceRGBBlendFactor = blendfactor2mtl(blending.color.src_factor);
    rpd.colorAttachments[i].destinationAlphaBlendFactor = blendfactor2mtl(blending.alpha.dst_factor);
    rpd.colorAttachments[i].sourceAlphaBlendFactor = blendfactor2mtl(blending.alpha.src_factor);
  }

  MTLRenderPipelineState_id rps = nil;
  {
    NSError *err = nil;
    rps = [device_->mtl_device() newRenderPipelineStateWithDescriptor:rpd error:&err];

    if (rps == nil) {
      if (err != nil) {
        std::array<char, 4096> msgbuf;
        snprintf(msgbuf.data(), msgbuf.size(), "cannot create render pipeline state: %s (code=%d)",
                 err.localizedDescription.UTF8String, (int)err.code);
        RHI_LOG_ERROR(msgbuf.data());
      }
      return nullptr;
    }
  }

  return rps;
}

MetalShaderResourceSet::MetalShaderResourceSet(const MetalDevice &device) : device_(&device) {}
MetalShaderResourceSet::~MetalShaderResourceSet() {}

ShaderResourceSet &MetalShaderResourceSet::buffer(uint32_t binding, DevicePtr ptr, size_t size) {
  RHI_ASSERT(ptr.device == (Device *)device_);
  const MetalMemory &memory = device_->get_memory(ptr.alloc_id);

  MetalShaderResource rsc{};
  rsc.ty = MetalShaderResourceType::buffer;
  rsc.binding = binding;
  rsc.buffer.buffer = memory.mtl_buffer();
  rsc.buffer.offset = ptr.offset;
  rsc.buffer.size = size;
  resources_.push_back(std::move(rsc));

  return *this;
}
ShaderResourceSet &MetalShaderResourceSet::buffer(uint32_t binding, DeviceAllocation alloc) {
  RHI_ASSERT(alloc.device == (Device *)device_);
  const MetalMemory &memory = device_->get_memory(alloc.alloc_id);

  MetalShaderResource rsc{};
  rsc.ty = MetalShaderResourceType::buffer;
  rsc.binding = binding;
  rsc.buffer.buffer = memory.mtl_buffer();
  rsc.buffer.offset = 0;
  rsc.buffer.size = memory.size();
  resources_.push_back(std::move(rsc));

  return *this;
}

ShaderResourceSet &MetalShaderResourceSet::rw_buffer(uint32_t binding, DevicePtr ptr, size_t size) {
  RHI_ASSERT(ptr.device == (Device *)device_);
  const MetalMemory &memory = device_->get_memory(ptr.alloc_id);

  MetalShaderResource rsc{};
  rsc.ty = MetalShaderResourceType::buffer;
  rsc.binding = binding;
  rsc.buffer.buffer = memory.mtl_buffer();
  rsc.buffer.offset = ptr.offset;
  rsc.buffer.size = size;
  resources_.push_back(std::move(rsc));

  return *this;
}
ShaderResourceSet &MetalShaderResourceSet::rw_buffer(uint32_t binding, DeviceAllocation alloc) {
  RHI_ASSERT(alloc.device == (Device *)device_);
  const MetalMemory &memory = device_->get_memory(alloc.alloc_id);

  MetalShaderResource rsc{};
  rsc.ty = MetalShaderResourceType::buffer;
  rsc.binding = binding;
  rsc.buffer.buffer = memory.mtl_buffer();
  rsc.buffer.offset = 0;
  rsc.buffer.size = memory.size();
  resources_.push_back(std::move(rsc));

  return *this;
}

ShaderResourceSet &MetalShaderResourceSet::image(uint32_t binding, DeviceAllocation alloc,
                                                 ImageSamplerConfig sampler_config) {
  RHI_ASSERT(alloc.device == (Device *)device_);
  const MetalImage &image = device_->get_image(alloc.alloc_id);

  MetalShaderResource rsc{};
  rsc.ty = MetalShaderResourceType::texture;
  rsc.binding = binding;
  rsc.texture.texture = image.mtl_texture();
  rsc.texture.is_sampled = true;
  resources_.push_back(std::move(rsc));

  return *this;
}

ShaderResourceSet &MetalShaderResourceSet::rw_image(uint32_t binding, DeviceAllocation alloc, int lod) {
  RHI_ASSERT(alloc.device == (Device *)device_);
  const MetalImage &image = device_->get_image(alloc.alloc_id);

  MetalShaderResource rsc{};
  rsc.ty = MetalShaderResourceType::texture;
  rsc.binding = binding;
  rsc.texture.texture = image.mtl_texture();
  rsc.texture.is_sampled = false;
  resources_.push_back(std::move(rsc));

  return *this;
}

RasterResources &MetalRasterResources::vertex_buffer(DevicePtr ptr, uint32_t binding) {
  MTLBuffer_id buffer = (ptr != kDeviceNullPtr) ? device_->get_memory(ptr.alloc_id).mtl_buffer() : nullptr;
  if (buffer == nullptr) {
    vertex_buffers.erase(binding);
  } else {
    vertex_buffers[binding] = {buffer, ptr.offset};
  }
  return *this;
}

RasterResources &MetalRasterResources::index_buffer(DevicePtr ptr, size_t index_width) {
  MTLBuffer_id buffer = (ptr != kDeviceNullPtr) ? device_->get_memory(ptr.alloc_id).mtl_buffer() : nullptr;
  if (buffer == nullptr) {
    index_binding = BufferBinding();
  } else {
    index_binding = {buffer, ptr.offset};
    if (index_width == 16) {
      index_type_enum = (uint32_t)MTLIndexType::MTLIndexTypeUInt16;
    } else {
      index_type_enum = (uint32_t)MTLIndexType::MTLIndexTypeUInt32;
    }
  }
  return *this;
}
MetalCommandList::MetalCommandList(const MetalDevice &device, MTLCommandQueue_id cmd_queue) : device_(&device) {
  @autoreleasepool {
    cmdbuf_ = [cmd_queue commandBuffer];
    [cmdbuf_ retain];
  }
}

MetalCommandList::~MetalCommandList() {
  flush_pending_encoder();
  [cmdbuf_ release];
}

// End the persistent compute encoder if one is open. Called before any op that
// needs a different encoder type (blit / render) and before the cmdbuf is
// returned for commit, so a long chain of `dispatch()` calls collapses to a
// single MTLComputeCommandEncoder while incompatible ops still observe the
// right per-encoder boundary that Metal's hazard tracking relies on.
void MetalCommandList::flush_pending_encoder() {
  if (current_compute_encoder_ != nil) {
    [current_compute_encoder_ endEncoding];
    [current_compute_encoder_ release];
    current_compute_encoder_ = nullptr;
    compute_encoder_resident_alloc_ids_.clear();
  }
}

void MetalCommandList::bind_pipeline(Pipeline *p) noexcept {
  RHI_ASSERT(p != nullptr);
  current_pipeline_ = (MetalPipeline *)p;

  auto pipeline = static_cast<MetalPipeline *>(p);

  if (pipeline->is_graphics()) {
    current_shader_resource_set_.reset();
    current_raster_resources_.reset();
    // Check if PSO is already built for current render pass parameters
    if (pipeline->built_pipelines_.count(current_renderpass_details_) == 0) {
      // Not built, need to build
      MTLRenderPipelineState_id rps = pipeline->build_mtl_render_pipeline(current_renderpass_details_);
      pipeline->built_pipelines_[current_renderpass_details_] = rps;
    }
  }
}
RhiResult MetalCommandList::bind_shader_resources(ShaderResourceSet *res, int set_index) noexcept {
  RHI_ASSERT(set_index == 0);
  if (res == nullptr)
    return RhiResult::invalid_usage;
  MetalShaderResourceSet *res_metal = static_cast<MetalShaderResourceSet *>(res);
  current_shader_resource_set_ = std::make_unique<MetalShaderResourceSet>(*res_metal);
  return RhiResult::success;
}

RhiResult MetalCommandList::bind_raster_resources(RasterResources *_res) noexcept {
  MetalRasterResources *res = static_cast<MetalRasterResources *>(_res);

  if (!current_pipeline_->is_graphics() || res == nullptr) {
    return RhiResult::invalid_usage;
  }
  current_raster_resources_ = std::make_unique<MetalRasterResources>(*res);
  return RhiResult::success;
}

void MetalCommandList::buffer_barrier(DeviceAllocation alloc) noexcept {}
void MetalCommandList::buffer_barrier(DevicePtr ptr, size_t size) noexcept {}
void MetalCommandList::memory_barrier() noexcept {
  // NOTE: (penguinliong) Resources created from `MTLDevice` (which is the only
  // available way to allocate resource here) are `MTLHazardTrackingModeTracked`
  // by default. So we don't have to barrier explicitly.
  // However, buffers accessed via physical storage buffer pointers bypass
  // Metal's resource tracking and are handled in dispatch() via useResource:.
}
void MetalCommandList::track_physical_buffer(DeviceAllocation alloc) noexcept {
  tracked_physical_buffers_.push_back(alloc);
}

void MetalCommandList::buffer_copy(DevicePtr dst, DevicePtr src, size_t size) noexcept {
  flush_pending_encoder();
  const MetalMemory &src_memory = device_->get_memory(src.alloc_id);
  const MetalMemory &dst_memory = device_->get_memory(dst.alloc_id);

  if (size == kBufferSizeEntireSize) {
    size_t src_size = src_memory.size();
    size_t dst_size = dst_memory.size();
    RHI_ASSERT(src_size == dst_size);
    size = src_size;
  }

  MTLBuffer_id src_mtl_buffer = src_memory.mtl_buffer();
  MTLBuffer_id dst_mtl_buffer = dst_memory.mtl_buffer();

  @autoreleasepool {
    MTLBlitCommandEncoder_id encoder = [cmdbuf_ blitCommandEncoder];
    [encoder copyFromBuffer:src_mtl_buffer
               sourceOffset:NSUInteger(src.offset)
                   toBuffer:dst_mtl_buffer
          destinationOffset:NSUInteger(dst.offset)
                       size:size];
    [encoder endEncoding];
  }
}

void MetalCommandList::buffer_fill(DevicePtr ptr, size_t size, uint32_t data) noexcept {
  RHI_ASSERT(data == 0);
  flush_pending_encoder();

  const MetalMemory &memory = device_->get_memory(ptr.alloc_id);

  if (size == kBufferSizeEntireSize) {
    size = memory.size();
  }

  MTLBuffer_id mtl_buffer = memory.mtl_buffer();

  @autoreleasepool {
    MTLBlitCommandEncoder_id encoder = [cmdbuf_ blitCommandEncoder];
    [encoder fillBuffer:mtl_buffer range:NSMakeRange((NSUInteger)ptr.offset, (NSUInteger)size) value:0];
    [encoder endEncoding];
  }
}

RhiResult MetalCommandList::dispatch(uint32_t x, uint32_t y, uint32_t z) noexcept {
  RHI_ASSERT(current_pipeline_);
  RHI_ASSERT(current_shader_resource_set_);

  MTLComputePipelineState_id mtl_compute_pipeline_state = current_pipeline_->mtl_compute_pipeline_state();

  NSUInteger local_x = current_pipeline_->workgroup_size().x;
  NSUInteger local_y = current_pipeline_->workgroup_size().y;
  NSUInteger local_z = current_pipeline_->workgroup_size().z;

  // [P3③] Bind by const reference instead of copying: nothing mutates the current
  // set between `bind_shader_resources` and this dispatch (the set object is
  // cmdlist-owned and only replaced by the NEXT bind call), so the per-dispatch
  // vector copy was pure allocation overhead on the replay hot path.
  const std::vector<MetalShaderResource> &shader_resources = current_shader_resource_set_->resources();

  @autoreleasepool {
    // Reuse the persistent compute encoder across consecutive dispatches in
    // this cmdlist. MTLComputeCommandEncoder defaults to MTLDispatchTypeSerial,
    // so per-dispatch ordering inside one encoder is the same as separate
    // encoders, but we save the ~700 us of encoder-end / encoder-begin gap that
    // the Metal System Trace surfaces between every quadrants dispatch. The
    // encoder is torn down by `flush_pending_encoder` whenever an
    // encoder-incompatible op (blit / render / cmdbuf finalize) needs to start.
    if (current_compute_encoder_ == nullptr) {
      // `[cmdbuf_ computeCommandEncoder]` returns an autoreleased encoder.
      // Retain it so the encoder survives past the enclosing `@autoreleasepool`
      // drain into the next `dispatch()` call; without this the autoreleased
      // encoder is freed before we end it, and Metal's
      // `_MTLCommandEncoder dealloc` asserts "Command encoder released without
      // endEncoding". Released by `flush_pending_encoder` after `endEncoding`.
      current_compute_encoder_ = [[cmdbuf_ computeCommandEncoder] retain];
    }
    MTLComputeCommandEncoder_id encoder = current_compute_encoder_;

    for (const MetalShaderResource &resource : shader_resources) {
      switch (resource.ty) {
      case MetalShaderResourceType::buffer: {
        [encoder setBuffer:resource.buffer.buffer offset:resource.buffer.offset atIndex:resource.binding];
        break;
      }
      case MetalShaderResourceType::texture: {
        [encoder setTexture:resource.texture.texture atIndex:resource.binding];
        if (resource.texture.is_sampled) {
          [encoder setSamplerState:device_->get_default_sampler().mtl_sampler_state() atIndex:resource.binding];
        }
        break;
      }
      default:
        RHI_ASSERT(false);
      }
    }

    for (const DeviceAllocation &alloc : tracked_physical_buffers_) {
      // `useResource:` only needs to be issued once per (encoder, resource)
      // pair: a resource declared resident at one point in the encoder stays
      // resident until the encoder ends. Skip re-declaring any allocation we
      // already announced in the current encoder lifetime; this drops the
      // per-dispatch driver work on benches that bind the same physical buffer
      // (e.g. the ndarray data ptr and adstack heap on every backward kernel)
      // into every dispatch.
      if (compute_encoder_resident_alloc_ids_.insert(alloc.alloc_id).second) {
        const MetalMemory &mem = device_->get_memory(alloc.alloc_id);
        [encoder useResource:mem.mtl_buffer() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
      }
    }
    tracked_physical_buffers_.clear();

    [encoder setComputePipelineState:mtl_compute_pipeline_state];
    [encoder dispatchThreadgroups:MTLSizeMake(x, y, z) threadsPerThreadgroup:MTLSizeMake(local_x, local_y, local_z)];
  };

  return RhiResult::success;
}

RhiResult MetalCommandList::dispatch_indirect(DevicePtr dim3_ptr) noexcept {
  RHI_ASSERT(current_pipeline_);
  RHI_ASSERT(current_shader_resource_set_);

  MTLComputePipelineState_id mtl_compute_pipeline_state = current_pipeline_->mtl_compute_pipeline_state();

  NSUInteger local_x = current_pipeline_->workgroup_size().x;
  NSUInteger local_y = current_pipeline_->workgroup_size().y;
  NSUInteger local_z = current_pipeline_->workgroup_size().z;

  std::vector<MetalShaderResource> shader_resources = current_shader_resource_set_->resources();

  // Resolve the indirect buffer through the same device allocation path the SSBO binds use.
  // `dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:` is the standard Metal
  // indirect-compute primitive (Metal 2+, all relevant hardware). The buffer holds three consecutive uint32 workgroup
  // counts at `dim3_ptr.offset` (little-endian; matches Vulkan / SPIR-V layout). A dispatch with `(0, 0, 0)` is a no-op
  // at the encoder level - Metal records the indirect dispatch but the GPU schedules zero threadgroups.
  const MetalMemory &mem = device_->get_memory(dim3_ptr.alloc_id);
  MTLBuffer_id mtl_indirect_buffer = mem.mtl_buffer();

  @autoreleasepool {
    // Reuse the persistent compute encoder across consecutive dispatches in this cmdlist. Same rationale and lifetime
    // rules as the direct `dispatch()` path above; flush_pending_encoder() tears it down on an encoder-incompatible op.
    if (current_compute_encoder_ == nullptr) {
      current_compute_encoder_ = [[cmdbuf_ computeCommandEncoder] retain];
    }
    MTLComputeCommandEncoder_id encoder = current_compute_encoder_;

    for (const MetalShaderResource &resource : shader_resources) {
      switch (resource.ty) {
      case MetalShaderResourceType::buffer: {
        [encoder setBuffer:resource.buffer.buffer offset:resource.buffer.offset atIndex:resource.binding];
        break;
      }
      case MetalShaderResourceType::texture: {
        [encoder setTexture:resource.texture.texture atIndex:resource.binding];
        if (resource.texture.is_sampled) {
          [encoder setSamplerState:device_->get_default_sampler().mtl_sampler_state() atIndex:resource.binding];
        }
        break;
      }
      default:
        RHI_ASSERT(false);
      }
    }

    for (const DeviceAllocation &alloc : tracked_physical_buffers_) {
      if (compute_encoder_resident_alloc_ids_.insert(alloc.alloc_id).second) {
        const MetalMemory &mem_tracked = device_->get_memory(alloc.alloc_id);
        [encoder useResource:mem_tracked.mtl_buffer() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
      }
    }
    tracked_physical_buffers_.clear();

    // The indirect buffer is read by the GPU at dispatch issue time - declare it resident on the encoder.
    [encoder useResource:mtl_indirect_buffer usage:MTLResourceUsageRead];

    [encoder setComputePipelineState:mtl_compute_pipeline_state];
    [encoder dispatchThreadgroupsWithIndirectBuffer:mtl_indirect_buffer
                               indirectBufferOffset:dim3_ptr.offset
                              threadsPerThreadgroup:MTLSizeMake(local_x, local_y, local_z)];
  };

  return RhiResult::success;
}

void MetalCommandList::begin_renderpass(int x0, int y0, int x1, int y1, uint32_t num_color_attachments,
                                        DeviceAllocation *color_attachments, bool *color_clear,
                                        std::vector<float> *clear_colors, DeviceAllocation *depth_attachment,
                                        bool depth_clear) {
  flush_pending_encoder();
  current_renderpass_details_.clear_depth = depth_clear;

  int rendertarget_height = 0;

  RHI_ASSERT(render_targets_.empty() && "Renderpass already started");

  if (depth_attachment) {
    const MetalImage &depth_attach = device_->get_image(depth_attachment->alloc_id);
    depth_target_ = depth_attach.mtl_texture();
    RHI_ASSERT(depth_target_ != nil && "Invalid depth attachment");
    BufferFormat format = mtl2format(depth_target_.pixelFormat);
    current_renderpass_details_.depth_attach_format = format;
    rendertarget_height = depth_target_.height;
  } else {
    current_renderpass_details_.depth_attach_format = BufferFormat::unknown;
  }

  for (int i = 0; i < num_color_attachments; i++) {
    const MetalImage &col_attach = device_->get_image(color_attachments[i].alloc_id);
    MTLTexture_id col_attach_mtl = col_attach.mtl_texture();
    RHI_ASSERT(col_attach_mtl != nil && "Invalid color attachment");
    BufferFormat format = mtl2format(col_attach_mtl.pixelFormat);
    bool clear = color_clear[i];
    current_renderpass_details_.color_attachments.emplace_back(format, clear);
    std::array<float, 4> clear_color{0.0, 0.0, 0.0, 0.0};
    if (clear) {
      clear_color = {clear_colors[i][0], clear_colors[i][1], clear_colors[i][2], clear_colors[i][3]};
    }
    clear_colors_.push_back(clear_color);
    render_targets_.push_back(col_attach_mtl);
    rendertarget_height = col_attach_mtl.height;
  }

  // Flip framebuffer Y
  current_viewport_.x = x0;
  current_viewport_.y = rendertarget_height - y0;
  current_viewport_.width = x1 - x0;
  current_viewport_.height = y0 - y1;
}

void MetalCommandList::end_renderpass() {
  depth_target_ = nil;
  render_targets_.clear();
  current_renderpass_details_.color_attachments.clear();
  clear_colors_.clear();
  is_renderpass_active_ = false;
}

void MetalCommandList::bind_mtl_shader_resources(MetalShaderResourceSet *resource_set, MTLRenderCommandEncoder_id rce,
                                                 const MetalShaderBindingMapping *mapping) {
  for (const MetalShaderResource &resource : resource_set->resources()) {
    bool is_used_in_vertex = mapping->vertex.count(resource.binding) > 0;
    bool is_used_in_fragment = mapping->fragment.count(resource.binding) > 0;

    std::pair<int, int> msl_vert_index_pair = std::make_pair(-1, -1);
    std::pair<int, int> msl_frag_index_pair = std::make_pair(-1, -1);
    if (is_used_in_vertex)
      msl_vert_index_pair = mapping->vertex.at(resource.binding);
    if (is_used_in_fragment)
      msl_frag_index_pair = mapping->fragment.at(resource.binding);

    switch (resource.ty) {
    case MetalShaderResourceType::buffer: {
      // If resource isn't used in the MSL code, don't bind it.
      if (is_used_in_vertex) {
        [rce setVertexBuffer:resource.buffer.buffer offset:resource.buffer.offset atIndex:msl_vert_index_pair.first];
      }
      if (is_used_in_fragment) {
        [rce setFragmentBuffer:resource.buffer.buffer offset:resource.buffer.offset atIndex:msl_frag_index_pair.first];
      }
      break;
    }
    case MetalShaderResourceType::texture: {
      if (is_used_in_vertex) {
        [rce setVertexTexture:resource.texture.texture atIndex:msl_vert_index_pair.first];
      }
      if (is_used_in_fragment) {
        [rce setFragmentTexture:resource.texture.texture atIndex:msl_frag_index_pair.first];
      }
      if (resource.texture.is_sampled) {
        if (is_used_in_vertex) {
          RHI_ASSERT(msl_vert_index_pair.second != -1);
          [rce setVertexSamplerState:device_->get_default_sampler().mtl_sampler_state()
                             atIndex:msl_vert_index_pair.second];
        }
        if (is_used_in_fragment) {
          RHI_ASSERT(msl_frag_index_pair.second != -1);
          [rce setFragmentSamplerState:device_->get_default_sampler().mtl_sampler_state()
                               atIndex:msl_frag_index_pair.second];
        }
      }
      break;
    }
    default:
      RHI_ASSERT(false);
    }
  }
}

MTLRenderPassDescriptor *MetalCommandList::create_render_pass_desc(bool depth_write, bool noclear) {

  MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor new];
  int i = 0;
  for (auto &pair : current_renderpass_details_.color_attachments) {
    rpd.colorAttachments[i].texture = render_targets_[i];
    rpd.colorAttachments[i].loadAction = (pair.second && !noclear) ? MTLLoadActionClear : MTLLoadActionLoad;
    rpd.colorAttachments[i].storeAction = MTLStoreActionStore;
    rpd.colorAttachments[i].clearColor =
        MTLClearColorMake(clear_colors_[i][0], clear_colors_[i][1], clear_colors_[i][2], clear_colors_[i][3]);
    i++;
  }

  if (current_renderpass_details_.depth_attach_format != BufferFormat::unknown) {
    rpd.depthAttachment.texture = depth_target_;
    rpd.depthAttachment.loadAction =
        (current_renderpass_details_.clear_depth && !noclear) ? MTLLoadActionClear : MTLLoadActionLoad;
    rpd.depthAttachment.storeAction = depth_write ? MTLStoreActionStore : MTLStoreActionDontCare;
    rpd.depthAttachment.clearDepth = 0.0;
  }

  return rpd;
}

bool MetalCommandList::is_renderpass_active() const { return is_renderpass_active_; }

void MetalCommandList::set_renderpass_active() { is_renderpass_active_ = true; }

MTLRenderCommandEncoder_id MetalCommandList::pre_draw_setup() {
  flush_pending_encoder();
  const RasterParams *raster_params = current_pipeline_->raster_params();

  MTLRenderPassDescriptor *rpd = create_render_pass_desc(raster_params->depth_write, is_renderpass_active_);
  RHI_ASSERT(current_pipeline_);

  MTLRenderCommandEncoder_id rce = [cmdbuf_ renderCommandEncoderWithDescriptor:rpd];
  [rpd release];
  [rce setRenderPipelineState:current_pipeline_->built_pipelines_.at(current_renderpass_details_)];

  [rce setViewport:(MTLViewport){(double)current_viewport_.x, (double)current_viewport_.y,
                                 (double)current_viewport_.width, (double)current_viewport_.height, 0.0, 1.0}];

  [rce setTriangleFillMode:fillmode2mtl(raster_params->polygon_mode)];
  MTLCullMode cull_mode = MTLCullModeNone;
  if (raster_params->back_face_cull) {
    cull_mode = MTLCullModeBack;
  } else if (raster_params->front_face_cull) {
    cull_mode = MTLCullModeFront;
  }
  [rce setCullMode:cull_mode];

  // Set depth state
  MTLDepthStencilDescriptor *depthDescriptor = [MTLDepthStencilDescriptor new];
  depthDescriptor.depthCompareFunction =
      raster_params->depth_test ? MTLCompareFunctionGreaterEqual : MTLCompareFunctionAlways;
  depthDescriptor.depthWriteEnabled = raster_params->depth_write;
  MTLDepthStencilState_id depthState = [device_->mtl_device() newDepthStencilStateWithDescriptor:depthDescriptor];
  [rce setDepthStencilState:depthState];

  // Bind vertex stage input buffers
  for (auto &[binding, buffer] : current_raster_resources_->vertex_buffers) {
    int mapped_index = binding + current_pipeline_->bind_map()->max_vert_buffer_index + 1;
    [rce setVertexBuffer:buffer.buffer offset:buffer.offset atIndex:mapped_index];
  }

  // Bind shader buffers & images
  if (current_shader_resource_set_) {
    bind_mtl_shader_resources(current_shader_resource_set_.get(), rce, current_pipeline_->bind_map());
  }

  is_renderpass_active_ = true;

  return rce;
}

void MetalCommandList::draw(uint32_t num_verticies, uint32_t start_vertex) {
  @autoreleasepool {

    MTLRenderCommandEncoder_id rce = pre_draw_setup();

    const RasterParams *raster_params = current_pipeline_->raster_params();

    [rce drawPrimitives:primtype2mtl(raster_params->prim_topology) vertexStart:start_vertex vertexCount:num_verticies];
    [rce endEncoding];
  }
}

void MetalCommandList::draw_instance(uint32_t num_verticies, uint32_t num_instances, uint32_t start_vertex,
                                     uint32_t start_instance) {
  @autoreleasepool {

    MTLRenderCommandEncoder_id rce = pre_draw_setup();

    const RasterParams *raster_params = current_pipeline_->raster_params();

    [rce drawPrimitives:primtype2mtl(raster_params->prim_topology)
            vertexStart:start_vertex
            vertexCount:num_verticies
          instanceCount:num_instances
           baseInstance:start_instance];
    [rce endEncoding];
  }
}

void MetalCommandList::draw_indexed(uint32_t num_indicies, uint32_t start_vertex, uint32_t start_index) {
  @autoreleasepool {

    MTLRenderCommandEncoder_id rce = pre_draw_setup();

    const RasterParams *raster_params = current_pipeline_->raster_params();

    // indexBufferOffset must be multiple of 4. But if index type is 16 bit,
    // this math to get offset using the start_index might not work.
    // Except it does work fine for some reason.
    size_t index_size = current_raster_resources_->index_type_enum == (uint32_t)MTLIndexType::MTLIndexTypeUInt16
                            ? 2  // 16 bit
                            : 4; // 32 bit
    size_t index_offset = current_raster_resources_->index_binding.offset + start_index * index_size;

    [rce drawIndexedPrimitives:primtype2mtl(raster_params->prim_topology)
                    indexCount:num_indicies
                     indexType:(MTLIndexType)current_raster_resources_->index_type_enum
                   indexBuffer:current_raster_resources_->index_binding.buffer
             indexBufferOffset:index_offset
                 instanceCount:1
                    baseVertex:start_vertex
                  baseInstance:0];
    [rce endEncoding];
  }
}

void MetalCommandList::draw_indexed_instance(uint32_t num_indicies, uint32_t num_instances, uint32_t start_vertex,
                                             uint32_t start_index, uint32_t start_instance) {
  @autoreleasepool {

    MTLRenderCommandEncoder_id rce = pre_draw_setup();

    const RasterParams *raster_params = current_pipeline_->raster_params();

    size_t index_size = current_raster_resources_->index_type_enum == (uint32_t)MTLIndexType::MTLIndexTypeUInt16
                            ? 2  // 16 bit
                            : 4; // 32 bit
    size_t index_offset = current_raster_resources_->index_binding.offset + start_index * index_size;

    [rce drawIndexedPrimitives:primtype2mtl(raster_params->prim_topology)
                    indexCount:num_indicies
                     indexType:(MTLIndexType)current_raster_resources_->index_type_enum
                   indexBuffer:current_raster_resources_->index_binding.buffer
             indexBufferOffset:index_offset
                 instanceCount:num_instances
                    baseVertex:start_vertex
                  baseInstance:start_instance];
    [rce endEncoding];
  }
}
void MetalCommandList::set_line_width(float width) {
  // There is no way to set width in metal for rasterizing lines.
  return;
}
void MetalCommandList::begin_profiler_scope(const std::string &kernel_name) {
  // A72: attribution is the submitted command buffer's GPUStartTime/GPUEndTime
  // span, so the scope just tags the cmdlist; MetalStream::submit consumes the
  // name (GfxRuntime flushes per task in profiler mode, so exactly one name is
  // pending at submit time).
  profiler_scope_name_ = kernel_name;
}
void MetalCommandList::end_profiler_scope() {
  // No in-list end marker: the buffer span covers the whole task.
}
void MetalCommandList::image_transition(DeviceAllocation img, ImageLayout old_layout, ImageLayout new_layout) {}
struct MetalBufferImageCopyDesc {
  // Other params
  MTLSize source_size;

  // Buffer params
  NSUInteger buffer_offset;
  NSUInteger bytes_per_row;
  NSUInteger bytes_per_image;

  // Image params
  NSUInteger image_slice;
  NSUInteger image_mip_level;
  MTLOrigin image_origin;
};
inline void buffer_image_copy_params_to_mtl(const BufferImageCopyParams &params, uint32_t buffer_offset,
                                            MTLTexture_id tex, MetalBufferImageCopyDesc *out_params) {
  out_params->buffer_offset = buffer_offset;
  uint32_t buff_width = params.buffer_row_length;
  if (buff_width == 0)
    buff_width = params.image_extent.x;
  uint32_t buff_height = params.buffer_image_height;
  if (buff_height == 0)
    buff_height = params.image_extent.y;

  // Only correct for ordinary and packed pixel formats, not for compressed
  // formats.
  out_params->bytes_per_row = buff_width * mtlformat2size(tex.pixelFormat);
  out_params->bytes_per_image = buff_height * out_params->bytes_per_row;
  if (tex.textureType == MTLTextureType3D)
    out_params->bytes_per_image = 0;

  out_params->image_slice = params.image_base_layer;
  out_params->image_mip_level = params.image_mip_level;
  out_params->image_origin = MTLOriginMake(params.image_offset.x, params.image_offset.y, params.image_offset.z);
  out_params->source_size = MTLSizeMake(params.image_extent.x, params.image_extent.y, params.image_extent.z);
}

void MetalCommandList::buffer_to_image(DeviceAllocation dst_img, DevicePtr src_buf, ImageLayout img_layout,
                                       const BufferImageCopyParams &params) {

  const MetalMemory &src_buffer = device_->get_memory(src_buf.alloc_id);
  const MetalImage &dst_image = device_->get_image(dst_img.alloc_id);

  MetalBufferImageCopyDesc mtl_params;
  buffer_image_copy_params_to_mtl(params, src_buf.offset, dst_image.mtl_texture(), &mtl_params);

  flush_pending_encoder();
  @autoreleasepool {
    MTLBlitCommandEncoder_id encoder = [cmdbuf_ blitCommandEncoder];
    [encoder copyFromBuffer:src_buffer.mtl_buffer()
               sourceOffset:mtl_params.buffer_offset
          sourceBytesPerRow:mtl_params.bytes_per_row
        sourceBytesPerImage:mtl_params.bytes_per_image
                 sourceSize:mtl_params.source_size
                  toTexture:dst_image.mtl_texture()
           destinationSlice:mtl_params.image_slice
           destinationLevel:mtl_params.image_mip_level
          destinationOrigin:mtl_params.image_origin];
    [encoder endEncoding];
  }
}

void MetalCommandList::image_to_buffer(DevicePtr dst_buf, DeviceAllocation src_img, ImageLayout img_layout,
                                       const BufferImageCopyParams &params) {

  const MetalImage &src_image = device_->get_image(src_img.alloc_id);
  const MetalMemory &dst_buffer = device_->get_memory(dst_buf.alloc_id);

  MetalBufferImageCopyDesc mtl_params;
  buffer_image_copy_params_to_mtl(params, dst_buf.offset, src_image.mtl_texture(), &mtl_params);

  flush_pending_encoder();
  @autoreleasepool {
    MTLBlitCommandEncoder_id encoder = [cmdbuf_ blitCommandEncoder];
    [encoder copyFromTexture:src_image.mtl_texture()
                     sourceSlice:mtl_params.image_slice
                     sourceLevel:mtl_params.image_mip_level
                    sourceOrigin:mtl_params.image_origin
                      sourceSize:mtl_params.source_size
                        toBuffer:dst_buffer.mtl_buffer()
               destinationOffset:mtl_params.buffer_offset
          destinationBytesPerRow:mtl_params.bytes_per_row
        destinationBytesPerImage:mtl_params.bytes_per_image];
    [encoder endEncoding];
  }
}

void MetalCommandList::copy_image(DeviceAllocation dst_img, DeviceAllocation src_img, ImageLayout dst_img_layout,
                                  ImageLayout src_img_layout, const ImageCopyParams &params) {

  const MetalImage &src_image = device_->get_image(src_img.alloc_id);
  const MetalImage &dst_image = device_->get_image(dst_img.alloc_id);

  flush_pending_encoder();
  @autoreleasepool {
    MTLBlitCommandEncoder_id encoder = [cmdbuf_ blitCommandEncoder];
    [encoder copyFromTexture:src_image.mtl_texture()
                 sourceSlice:0
                 sourceLevel:0
                sourceOrigin:MTLOriginMake(0, 0, 0)
                  sourceSize:MTLSizeMake(params.width, params.height, params.depth)
                   toTexture:dst_image.mtl_texture()
            destinationSlice:0
            destinationLevel:0
           destinationOrigin:MTLOriginMake(0, 0, 0)];
    [encoder endEncoding];
  }
}

void MetalCommandList::blit_image(DeviceAllocation dst_img, DeviceAllocation src_img, ImageLayout dst_img_layout,
                                  ImageLayout src_img_layout, const ImageCopyParams &params) {
  copy_image(dst_img, src_img, dst_img_layout, src_img_layout, params);
}

MTLCommandBuffer_id MetalCommandList::finalize() {
  flush_pending_encoder();
  return cmdbuf_;
}

MetalStream::MetalStream(const MetalDevice &device, MTLCommandQueue_id mtl_command_queue, bool owns_queue)
    : device_(&device), mtl_command_queue_(mtl_command_queue), owns_queue_(owns_queue) {
  // 跨 cmdbuf 顺序化链开关(QD_METAL_ORDERING_EVENT=0 = 逐字回退裸重叠时序)。
  if (std::getenv("QD_METAL_ORDERING_EVENT") != nullptr &&
      std::string(std::getenv("QD_METAL_ORDERING_EVENT")) == "0") {
    return;
  }
  ordering_event_ = [device.mtl_device() newSharedEvent];
}
MetalStream::~MetalStream() { destroy(); }

MetalStream *MetalStream::create(const MetalDevice &device) {
  MTLCommandQueue_id compute_queue = [device.mtl_device() newCommandQueue];
  return new MetalStream(device, compute_queue, /*owns_queue=*/true);
}
MetalStream *MetalStream::create_with_external_queue(const MetalDevice &device, MTLCommandQueue_id external_queue) {
  return new MetalStream(device, external_queue, /*owns_queue=*/false);
}
void MetalStream::destroy() {
  if (!is_destroyed_) {
    command_sync();
    if (ordering_event_ != nullptr) {
      [ordering_event_ release];
      ordering_event_ = nullptr;
    }
    if (owns_queue_) {
      [mtl_command_queue_ release];
    }
    is_destroyed_ = true;
  }
}

RhiResult MetalStream::new_command_list(CommandList **out_cmdlist) noexcept {
  *out_cmdlist = new MetalCommandList(*device_, mtl_command_queue_);
  return RhiResult::success;
}

static void qd_alloc_log(char kind, MTLBuffer_id buf, size_t size, void *slot_id = nullptr,
                         unsigned long long aux1 = 0, unsigned long long aux2 = 0);
StreamSemaphore MetalStream::submit(CommandList *cmdlist, const std::vector<StreamSemaphore> &wait_semaphores) {
  MetalCommandList *cmdlist2 = (MetalCommandList *)cmdlist;

  MTLCommandBuffer_id cmdbuf = [cmdlist2->finalize() retain];
  // 跨 cmdbuf 顺序化链(2026-12-27, metal AD 反放游走错值修复): Metal 单队列只保证
  // cmdbuf 的提交顺序, 不保证前棒完成后才开始下一棒(允许重叠执行), 而引擎全模型
  // 假设 "completion is in submission order"(GfxRuntime flush 注释), 跨棒 RAW 依赖
  // 因此裸奔 —— metal AD 反放实测 1.7-3% 游走错值(反向核读到前向未写入的零页
  // residual, x.grad 全零; 独立放大器 300 轮可复现, tape 内插一次 qd.sync() 即全绿)。
  // 修复 = MTLSharedEvent 链: 每棒提交时(encodeWait 对整棒生效, 与编码位置无关,
  // 已用永不满足 wait 探针实证)先 wait 上一棒完成值、结束时 signal 下一值, 恢复
  // 严格按提交序串行完成的语义。GPU 侧等待, host 提交流水线不受阻; 依赖关系
  // 天然正确 —— adstack sizer 等合法的"后创建先提交"路径, 提交序即其真实依赖序。
  // QD_METAL_ORDERING_EVENT=0 = 逐字回退裸重叠时序(bisect 旋钮)。
  if (ordering_event_ != nullptr) {
    [cmdbuf encodeWaitForEvent:ordering_event_ value:ordering_value_];
    [cmdbuf encodeSignalEvent:ordering_event_ value:ordering_value_ + 1];
    ordering_value_ += 1;
  }
  // A72 kernel profiler: a command buffer tagged by begin_profiler_scope carries
  // exactly one task (GfxRuntime flushes per task in profiler mode), so its
  // GPUStartTime/GPUEndTime span is that kernel's GPU time. The completion handler
  // runs on Metal's internal queue and pushes into the mutex-guarded device sink;
  // profiler_pending_ tracks in-flight scoped buffers for profiler_sync's wait.
  if (!cmdlist2->profiler_scope_name_.empty()) {
    auto *dev = const_cast<MetalDevice *>(device_);
    auto name = std::move(cmdlist2->profiler_scope_name_);
    cmdlist2->profiler_scope_name_.clear();
    dev->profiler_pending_ += 1;
    [cmdbuf addCompletedHandler:^(id<MTLCommandBuffer> done) {
      double ms = (done.GPUEndTime - done.GPUStartTime) * 1e3;
      dev->profiler_record(std::move(name), ms);
    }];
  }
  // QD_GPU_TIME=1/2: device-side execution time per committed command buffer, printed by the
  // completion handler (no host wait involved). With QD_GPU_TIME=2 GfxRuntime forces one flush
  // per kernel launch, so each line is one kernel's true GPU time in the pipelined stream.
  static const int gpu_time_mode = std::getenv("QD_GPU_TIME") != nullptr ? std::atoi(std::getenv("QD_GPU_TIME")) : 0;
  if (gpu_time_mode > 0) {
    uint64_t seq = gpu_time_seq_++;
    __block MTLCommandBuffer_id cb = cmdbuf;
    [cmdbuf addCompletedHandler:^(id<MTLCommandBuffer> done) {
      double ms = (done.GPUEndTime - done.GPUStartTime) * 1e3;
      fprintf(stderr, "QDGPU seq=%llu gpu_ms=%.4f status=%ld\n", (unsigned long long)seq, ms, (long)done.status);
      (void)cb;
    }];
  }
  // H4: 本次提交之前 dealloc 的显存, 随本命令缓冲完成后释放(见 deferred_frees_)。
  {
    auto *dev = const_cast<MetalDevice *>(device_);
    std::vector<MetalMemory *> *frees = nullptr;
    {
      std::lock_guard<std::mutex> lock(dev->deferred_free_mu_);
      if (!dev->deferred_frees_.empty()) {
        frees = new std::vector<MetalMemory *>(std::move(dev->deferred_frees_));
        dev->deferred_frees_.clear();
      }
    }
    if (frees != nullptr) {
      // S1 取证: 'S' 标记本提交携带的 frees 批大小(n=批大小, slot=本 cmdbuf 指针)。
      if (std::getenv("QD_ALLOC_LOG") != nullptr) {
        qd_alloc_log('S', nil, frees->size(), (void *)cmdbuf);
      }
      [cmdbuf addCompletedHandler:^(id<MTLCommandBuffer> done) {
        for (MetalMemory *mem : *frees) {
          qd_alloc_log('F', mem->mtl_buffer(), mem->size(), (void *)mem);
          dev->memory_allocs_.release(mem);
        }
        delete frees;
      }];
    }
  }
  [cmdbuf commit];
  // Retire already-finished command buffers from the front of the pending list. The queue is FIFO so completion is
  // in submission order; stopping at the first unfinished buffer keeps this O(completed). Without this the list only
  // shrank in `command_sync()`, which is why GfxRuntime had to force a full drain every kMaxPendingLaunches launches.
  // `status >= Completed` also covers `Error`, matching `command_sync()` which never inspected the status either.
  size_t done = 0;
  while (done < pending_cmdbufs_.size() && [pending_cmdbufs_[done] status] >= MTLCommandBufferStatusCompleted) {
    [pending_cmdbufs_[done] release];
    ++done;
  }
  if (done > 0) {
    pending_cmdbufs_.erase(pending_cmdbufs_.begin(), pending_cmdbufs_.begin() + done);
  }
  pending_cmdbufs_.push_back(cmdbuf);

  return {};
}
StreamSemaphore MetalStream::submit_synced(CommandList *cmdlist, const std::vector<StreamSemaphore> &wait_semaphores) {
  auto sema = submit(cmdlist, wait_semaphores);
  command_sync();
  return sema;
}
void MetalStream::command_sync() {
  for (const auto &cmdbuf : pending_cmdbufs_) {
    [cmdbuf waitUntilCompleted];
    [cmdbuf release];
  }
  pending_cmdbufs_.clear();
}

DeviceCapabilityConfig collect_metal_device_caps(MTLDevice_id mtl_device) {
  // https://developer.apple.com/documentation/metal/mtlgpufamily/mtlgpufamilyapple8?language=objc
  // We do this so that it compiles under lower version of macOS
  [[maybe_unused]] constexpr auto kMTLGPUFamilyApple8 = MTLGPUFamily(1008);
  constexpr auto kMTLGPUFamilyApple7 = MTLGPUFamily(1007);
  constexpr auto kMTLGPUFamilyApple6 = MTLGPUFamily(1006);
  constexpr auto kMTLGPUFamilyApple5 = MTLGPUFamily(1005);
  constexpr auto kMTLGPUFamilyApple4 = MTLGPUFamily(1004);
  constexpr auto kMTLGPUFamilyApple3 = MTLGPUFamily(1003);

  bool family_mac2 = [mtl_device supportsFamily:MTLGPUFamilyMac2];
  bool family_apple7 = [mtl_device supportsFamily:kMTLGPUFamilyApple7];
  bool family_apple6 = [mtl_device supportsFamily:kMTLGPUFamilyApple6] | family_apple7;
  bool family_apple5 = [mtl_device supportsFamily:kMTLGPUFamilyApple5] | family_apple6;
  bool family_apple4 = [mtl_device supportsFamily:kMTLGPUFamilyApple4] | family_apple5;
  bool family_apple3 = [mtl_device supportsFamily:kMTLGPUFamilyApple3] | family_apple4;

  bool feature_64_bit_integer_math = family_apple3;
  bool feature_floating_point_atomics = family_apple7 | family_mac2;
  bool feature_quad_scoped_permute_operations = family_apple4 | family_mac2;
  bool feature_simd_scoped_permute_operations = family_apple6 | family_mac2;
  bool feature_simd_scoped_reduction_operations = family_apple7 | family_mac2;

  DeviceCapabilityConfig caps{};
  caps.set(DeviceCapability::spirv_version, 0x10500);
  caps.set(DeviceCapability::spirv_has_int8, 1);
  caps.set(DeviceCapability::spirv_has_int16, 1);
  caps.set(DeviceCapability::spirv_has_float16, 1);
  caps.set(DeviceCapability::spirv_has_subgroup_basic, 1);
  // Apple silicon (M1+) and every AMD / Intel discrete GPU we support on macOS
  // run with a 32-wide SIMD group.  Metal exposes `threadExecutionWidth` only
  // on a compiled `MTLComputePipelineState`, not on the device, but every
  // shipping family is 32 so we hard-code it here.  Surfaces via
  // `Program::subgroup_size()` and goes into the fe-ll cache key.
  caps.set(DeviceCapability::spirv_subgroup_size, 32);

  if (feature_64_bit_integer_math) {
    caps.set(DeviceCapability::spirv_has_int64, 1);
    caps.set(DeviceCapability::spirv_has_physical_storage_buffer, 1);
  }
  // Metal supports 64-bit atomics (atomic<ulong>) on Apple7+ and Mac2+.
  if (feature_floating_point_atomics) {
    caps.set(DeviceCapability::spirv_has_atomic_int64, 1);
  }
  if (feature_floating_point_atomics) {
    caps.set(DeviceCapability::spirv_has_atomic_float, 1);
    caps.set(DeviceCapability::spirv_has_atomic_float_add, 1);
  }
  if (feature_simd_scoped_permute_operations || feature_quad_scoped_permute_operations) {
    caps.set(DeviceCapability::spirv_has_subgroup_vote, 1);
    caps.set(DeviceCapability::spirv_has_subgroup_ballot, 1);
  }
  if (feature_simd_scoped_reduction_operations) {
    caps.set(DeviceCapability::spirv_has_subgroup_arithmetic, 1);
  }
  return caps;
}

std::unique_ptr<MetalSampler> create_sampler(id<MTLDevice> mtl_device) {
  MTLSamplerDescriptor *desc = [MTLSamplerDescriptor new];
  desc.magFilter = MTLSamplerMinMagFilterLinear;
  desc.minFilter = MTLSamplerMinMagFilterLinear;
  desc.sAddressMode = MTLSamplerAddressModeMirrorRepeat;
  desc.tAddressMode = MTLSamplerAddressModeMirrorRepeat;
  desc.rAddressMode = MTLSamplerAddressModeMirrorRepeat;
  desc.compareFunction = MTLCompareFunctionAlways;
  desc.mipFilter = MTLSamplerMipFilterLinear;

  id<MTLSamplerState> mtl_sampler_state = [mtl_device newSamplerStateWithDescriptor:desc];

  [desc release];

  return std::make_unique<MetalSampler>(mtl_sampler_state);
}

MetalSurface::MetalSurface(MetalDevice *device, const SurfaceConfig &config) : config_(config), device_(device) {

  width_ = config.width;
  height_ = config.height;

  image_format_ = kSwapChainImageFormat;

  layer_ = [CAMetalLayer layer];
  layer_.device = device->mtl_device();
  layer_.pixelFormat = format2mtl(image_format_);
  layer_.drawableSize = CGSizeMake(width_, height_);
  layer_.allowsNextDrawableTimeout = NO;
#if TARGET_OS_OSX
  // Older versions may not have this property so check if it exists first.
  layer_.displaySyncEnabled = config.vsync;
#endif
}

MetalSurface::~MetalSurface() {
  destroy_swap_chain();
  [layer_ release];
}

void MetalSurface::destroy_swap_chain() {
  for (auto &alloc : swapchain_images_) {
    device_->destroy_image(alloc.second);
  }
  swapchain_images_.clear();
}

StreamSemaphore MetalSurface::acquire_next_image() {
  current_drawable_ = [layer_ nextDrawable];
  current_swap_chain_texture_ = current_drawable_.texture;

  if (swapchain_images_.count(current_swap_chain_texture_) == 0) {
    swapchain_images_[current_swap_chain_texture_] = device_->import_mtl_texture(current_drawable_.texture);
    RHI_ASSERT(swapchain_images_.size() <= 50); // In case something goes wrong on Metal side, prevent this
                                                // map of images from growing each frame unbounded.
  }
  return nullptr;
}

DeviceAllocation MetalSurface::get_target_image() { return swapchain_images_.at(current_swap_chain_texture_); }

void MetalSurface::present_image(const std::vector<StreamSemaphore> &wait_semaphores) {

  [current_drawable_ present];

  device_->wait_idle();
}

std::pair<uint32_t, uint32_t> MetalSurface::get_size() { return std::make_pair(width_, height_); }

int MetalSurface::get_image_count() { return (int)layer_.maximumDrawableCount; }

BufferFormat MetalSurface::image_format() { return image_format_; }

void MetalSurface::resize(uint32_t width, uint32_t height) {
  destroy_swap_chain();
  width_ = width;
  height_ = height;
  layer_.drawableSize = CGSizeMake(width_, height_);
}

MetalDevice::MetalDevice(MTLDevice_id mtl_device, MTLCommandQueue_id external_command_queue) : mtl_device_(mtl_device) {
  if (external_command_queue != nil) {
    compute_stream_ =
        std::unique_ptr<MetalStream>(MetalStream::create_with_external_queue(*this, external_command_queue));
  } else {
    compute_stream_ = std::unique_ptr<MetalStream>(MetalStream::create(*this));
  }

  default_sampler_ = create_sampler(mtl_device);

  DeviceCapabilityConfig caps = collect_metal_device_caps(mtl_device);
  set_caps(std::move(caps));
}
MetalDevice::~MetalDevice() { destroy(); }

MetalDevice *MetalDevice::create() {
  MTLDevice_id mtl_device = MTLCreateSystemDefaultDevice();
  return new MetalDevice(mtl_device);
}
MetalDevice *MetalDevice::create_with_external_queue(uint64_t external_queue_ptr) {
  MTLDevice_id mtl_device = MTLCreateSystemDefaultDevice();
  auto *queue = reinterpret_cast<MTLCommandQueue_id>(external_queue_ptr);
  return new MetalDevice(mtl_device, queue);
}
void MetalDevice::destroy() {
  if (!is_destroyed_) {
    compute_stream_.reset();
    memory_allocs_.clear();
    [va_reserve_heap_ release];
    va_reserve_heap_ = nil;
    [mtl_device_ release];
    is_destroyed_ = true;
  }
}

// P2 (perf/flush-revival) A1 挂账③: resident-class VA 预留占位(QD_METAL_VA_RESERVE)。
//
// §五十二 定案的损坏通道 = 短命 args/metadata buffer(112/256B)在 flush 期释放 → VA 即刻复用
// → 常驻类 buffer(flaggpu 16B)创建时落在被 481 次循环使用过的 VA 上 → 陈旧 PSB 指针值路由的
// 16B {ptr,grad_ptr} 外来写恰好落在旗 buffer。A1 线实证: VA 稳定后 5 轮零旗损坏。
//
// 机制: 设备生命期一个 16MB 专用 MTLHeap, 其 VA 在创建时一次性预留, 常规 newBufferWithLength
// 分配永不进入该区间。resident-class 且 ≤1MB 的分配从堆内放置 → 常驻 gpuAddress 与短命 VA
// 复用池结构性隔离。堆满/创建失败回退常规分配(nil 返回, 零硬失败面)。QD_METAL_VA_RESERVE=0
// 逐字回退旧行为(验收门 f)。
static constexpr size_t kVaReserveHeapBytes = 16ull << 20;      // 16 MB 专用堆
static constexpr size_t kVaReserveMaxAllocBytes = 1ull << 20;   // 单块放置上限 1 MB

std::unique_ptr<Surface> MetalDevice::create_surface(const SurfaceConfig &config) {
  return std::make_unique<MetalSurface>(this, config);
}

// H4 取证: QD_ALLOC_LOG=<path|stderr> 记录每块缓冲 gpuAddress 区间与分配/真实释放事件,
// 故障后用 gpuEvent 的 bif0_fault.address 反查归属(越界 vs 释放后访问)。
// S1(flush-serialize 线)扩展: 每行前置全局事件序号 + 墙钟微秒 + MetalMemory 槽位地址,
// 使 alloc/free 与 GfxRuntime flush-释放('R')/旗轮询(stderr)可按序号-时间对齐:
//   <seq> <t_us_us> <kind> <gpu_addr> <size> <slot_id>
// kind: A=allocate_memory 新分配, D=dealloc 入队(guard 析构), S=提交携带 frees,
//       F=真实 objc release(deferred 完成 handler 或 eager), R=GfxRuntime retained-flush
//       期 ctx buffer 释放(经 rhi/alloc_log_hook.h 注册钩子注入)。
// QD_ALLOC_LOG=stderr 时写入 stderr, 与 [adstack_flag] 轮询/launch_seq 合并为单一有序流。
namespace {
std::atomic<uint64_t> g_qd_alloc_seq{0};
std::FILE *g_qd_alloc_log_file = nullptr;     // set once when QD_ALLOC_LOG=<path>
std::FILE *g_qd_alloc_log_stderr_sink = nullptr;  // set once when QD_ALLOC_LOG=stderr
std::once_flag g_qd_alloc_log_init;

// A1 移交①(perf/flush-island): alloc_id 槽位世代注册表。alloc_id = MetalMemory 在
// SyncedPtrStableObjectList(impl_support.h:119)中的槽位地址, release 后槽位可被
// 新 acquire 复用(同地址 = ABA)。gen 在每次 acquire 时 +1; live 在 dealloc_memory
// (guard drop)时清零, 'F'(槽位真实 release)后槽位可复用。探针
// (rhi/alloc_log_hook.h AllocProbeFn)返回 (gen << 1) | live, 0 = 未知槽位。
// 与 'A'(带 gen)/'C'(holder 创建时 gen)/'H'(路由时 gen)事件对账即可逐路由判定
// "陈旧 alloc_id 是死槽位还是已复用槽位", 并把持有者精确到 Ndarray 创建点 traceback。
std::mutex g_qd_slot_reg_mu;
std::unordered_map<uint64_t, uint64_t> g_qd_slot_gen;
std::unordered_set<uint64_t> g_qd_slot_live;

uint64_t qd_slot_on_acquire(uint64_t slot) {
  std::lock_guard<std::mutex> lock(g_qd_slot_reg_mu);
  uint64_t &gen = ++g_qd_slot_gen[slot];
  g_qd_slot_live.insert(slot);
  return gen;
}

void qd_slot_on_dealloc(uint64_t slot) {
  std::lock_guard<std::mutex> lock(g_qd_slot_reg_mu);
  g_qd_slot_live.erase(slot);
}

uint64_t qd_slot_probe(uint64_t slot) {
  std::lock_guard<std::mutex> lock(g_qd_slot_reg_mu);
  auto it = g_qd_slot_gen.find(slot);
  if (it == g_qd_slot_gen.end()) return 0;
  return (it->second << 1) | (g_qd_slot_live.count(slot) ? 1 : 0);
}

void qd_alloc_log_emit_line(char kind, unsigned long long addr, unsigned long long size, void *slot_id,
                            unsigned long long aux1 = 0, unsigned long long aux2 = 0) {
  std::FILE *sink = g_qd_alloc_log_stderr_sink ? g_qd_alloc_log_stderr_sink : g_qd_alloc_log_file;
  if (sink == nullptr) return;
  uint64_t seq = g_qd_alloc_seq.fetch_add(1, std::memory_order_relaxed);
  auto now_us =
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch())
          .count();
  std::fprintf(sink, "%llu %llu %c %llu %llu %p %llu %llu\n", (unsigned long long)seq, (unsigned long long)now_us,
               kind, addr, size, slot_id, aux1, aux2);
  std::fflush(sink);
}

void qd_alloc_log_init_once() {
  // A1 移交①: 钩子注册与 sink 开设解耦 —— QD_PTR_LOG=1 单独开门时('H'/'C' 事件)
  // 探针与发射钩子也必须注册; sink 为 null 时 emit_line 自然早退。
  const char *p = std::getenv("QD_ALLOC_LOG");
  if (p != nullptr) {
    if (std::strcmp(p, "stderr") == 0) {
      g_qd_alloc_log_stderr_sink = stderr;
    } else {
      g_qd_alloc_log_file = std::fopen(p, "a");
    }
  }
  // 注册 gfx runtime 的 'R' 事件发射钩子(见 rhi/alloc_log_hook.h)。
  quadrants::lang::alloc_log_hook() = [](char kind, unsigned long long gpu_addr, unsigned long long size,
                                         void *slot_id, unsigned long long aux1, unsigned long long aux2) {
    qd_alloc_log_emit_line(kind, gpu_addr, size, slot_id, aux1, aux2);
  };
  // A1 移交①: 'H'/'C' 路由与 holder 生命周期事件的槽位存活探针。
  quadrants::lang::alloc_probe_hook() = [](unsigned long long alloc_id) -> unsigned long long {
    return (unsigned long long)qd_slot_probe((uint64_t)alloc_id);
  };
}
}  // namespace

static void qd_alloc_log(char kind, MTLBuffer_id buf, size_t size, void *slot_id, unsigned long long aux1,
                         unsigned long long aux2) {
  // S1 挂账②修复: init 必须先于 nil-guard。'S' 事件(submit 携带 frees 批)传 nil buf,
  // 旧 nil-guard 早退把整个 call_once 连同 'S' 行一起吞掉(S 标记在 QD_ALLOC_LOG 流零出现)。
  std::call_once(g_qd_alloc_log_init, qd_alloc_log_init_once);
  uint64_t addr = 0;
  if (buf != nil) {
    if (__builtin_available(macOS 13.0, *)) addr = [buf gpuAddress];
  }
  qd_alloc_log_emit_line(kind, addr, (unsigned long long)size, slot_id, aux1, aux2);
}

MTLBuffer_id MetalDevice::place_va_reserve_buffer(size_t size) {
  std::lock_guard<std::mutex> lock(va_reserve_mu_);
  if (va_reserve_heap_ == nil) {
    MTLHeapDescriptor *desc = [[MTLHeapDescriptor alloc] init];
    desc.storageMode = MTLStorageModeShared;  // 统一内存: 常驻类 host_read/write 全兼容
    desc.cpuCacheMode = MTLCPUCacheModeDefaultCache;
    desc.size = kVaReserveHeapBytes;
    va_reserve_heap_ = [mtl_device_ newHeapWithDescriptor:desc];
    [desc release];
    if (va_reserve_heap_ == nil) {
      QD_WARN("QD_METAL_VA_RESERVE: MTLHeap creation failed; resident-class buffers fall back to the regular allocator");
      return nil;
    }
  }
  MTLResourceOptions options = (MTLStorageModeShared << MTLResourceStorageModeShift) |
                               (MTLCPUCacheModeDefaultCache << MTLResourceCPUCacheModeShift);
  MTLBuffer_id placed = [va_reserve_heap_ newBufferWithLength:size options:options];
  // [island-ctx-resident] Heap-exhaustion observability (memory-cost gate): a nil placement
  // silently falls back to the regular allocator, which re-opens the stale-VA replay window
  // for that buffer -- surface it once with the heap budget so a fallback never goes
  // unnoticed. Placement counter powers a low-noise periodic utilization line.
  static std::atomic<uint64_t> s_placements{0};
  if (placed == nil) {
    static std::once_flag s_exhaust_warn;
    std::call_once(s_exhaust_warn, [] {
      QD_WARN("QD_METAL_VA_RESERVE: heap exhausted; resident-class buffers (incl. per-launch ctx args under "
              "QD_ARGS_VA_RESERVE) fall back to the regular allocator");
    });
  } else if (++s_placements % 4096 == 0 && std::getenv("QD_ALLOC_LOG") != nullptr) {
    std::call_once(g_qd_alloc_log_init, qd_alloc_log_init_once);
    qd_alloc_log_emit_line('V', (unsigned long long)[placed gpuAddress],
                           (unsigned long long)[va_reserve_heap_ currentAllocatedSize],
                           (void *)(uintptr_t)s_placements.load());
  }
  // S1 取证: 'V' 事件 = 预留 VA 区间(首个 placed buffer 的 gpuAddress ~ +堆容量; MTLHeap 自身无
  // gpuAddress 属性)。与 'A' 事件对账可证常驻类分配全部落在该区间内、短命 args 全部落在区间外。
  static bool va_range_logged = false;  // va_reserve_mu_ 已持锁
  if (placed != nil && !va_range_logged) {
    va_range_logged = true;
    if (std::getenv("QD_ALLOC_LOG") != nullptr) {
      std::call_once(g_qd_alloc_log_init, qd_alloc_log_init_once);
      uint64_t heap_addr = 0;
      if (__builtin_available(macOS 13.0, *)) heap_addr = [placed gpuAddress];
      qd_alloc_log_emit_line('V', heap_addr, (unsigned long long)kVaReserveHeapBytes, nil);
    }
  }
  return placed;
}


RhiResult MetalDevice::allocate_memory(const AllocParams &params, DeviceAllocation *out_devalloc) {
  if (params.export_sharing) {
    RHI_LOG_ERROR("export sharing is not available in metal");
  }

  bool can_map = params.host_read || params.host_write;

  MTLStorageMode storage_mode;
  if (can_map) {
    storage_mode = MTLStorageModeShared;
  } else {
    storage_mode = MTLStorageModePrivate;
  }
  MTLCPUCacheMode cpu_cache_mode = MTLCPUCacheModeDefaultCache;
  MTLResourceOptions resource_options =
      (storage_mode << MTLResourceStorageModeShift) | (cpu_cache_mode << MTLResourceCPUCacheModeShift);

  // P2 (perf/flush-revival): resident-class 且 ≤1MB 的分配走 QD_METAL_VA_RESERVE 预留堆放置;
  // nil 回退常规分配。QD_METAL_VA_RESERVE=0 或非 Metal 后端 = 逐字旧路径。
  static const bool va_reserve_enabled = [] {
    const char *v = std::getenv("QD_METAL_VA_RESERVE");
    return v == nullptr || std::string(v) != "0";  // 默认开
  }();
  MTLBuffer_id buffer = nil;
  if (params.resident_class && va_reserve_enabled && params.size <= kVaReserveMaxAllocBytes) {
    buffer = place_va_reserve_buffer((size_t)params.size);
  }
  if (buffer == nil) {
    buffer = [mtl_device_ newBufferWithLength:params.size options:resource_options];
  }

  // `newBufferWithLength:` returns nil on allocation failure (most commonly
  // when `params.size` exceeds `mtl_device_.maxBufferLength`, which on Apple
  // Silicon is ~75% of unified memory). Without this check we would wrap nil in
  // `MetalMemory` and return `RhiResult::success`, and every subsequent
  // `bindings->rw_buffer(...)` call would `setBuffer:nil` on the Metal encoder
  // - shader writes drop silently and reads come back as zero, producing NaNs
  // through divide-by-zero in reverse-mode AD kernels (e.g. `.normalized()`'s
  // sqrt adjoint reloading a primal that was never actually written).
  if (buffer == nil) {
    std::string msg = "Metal newBufferWithLength:" + std::to_string(params.size) +
                      " returned nil (maxBufferLength=" + std::to_string(uint64_t([mtl_device_ maxBufferLength])) + ")";
    RHI_LOG_ERROR(msg);
    return RhiResult::out_of_memory;
  }

  MetalMemory &alloc = memory_allocs_.acquire(buffer, can_map);
  // A1 移交①: 槽位世代 +1 并登记存活; 'A' 行 aux1 = 本槽位第几代实例(ABA 对账锚)。
  uint64_t slot_gen = qd_slot_on_acquire(reinterpret_cast<uint64_t>(&alloc));
  qd_alloc_log('A', buffer, params.size, (void *)&alloc, slot_gen, 0);

  *out_devalloc = DeviceAllocation{};
  out_devalloc->device = this;
  out_devalloc->alloc_id = reinterpret_cast<uint64_t>(&alloc);

  return RhiResult::success;
}
DeviceAllocation MetalDevice::import_mtl_buffer(MTLBuffer_id buffer) {
  bool can_map = [buffer contents] != nullptr;
  MetalMemory &alloc = memory_allocs_.acquire(buffer, can_map);
  alloc.dont_destroy();
  qd_slot_on_acquire(reinterpret_cast<uint64_t>(&alloc));

  DeviceAllocation out{};
  out.device = this;
  out.alloc_id = reinterpret_cast<uint64_t>(&alloc);
  return out;
}
void MetalDevice::dealloc_memory(DeviceAllocation handle) {
  RHI_ASSERT(handle.device == this);
  // A1 移交①: guard drop 即"alloc_id 陈旧化"时刻 —— 从此刻起任何仍持有该 alloc_id 的
  // 侧本(DeviceAllocation 副本)经 get_memory 解析都不再受保护; 探针 live 位在此清零。
  qd_slot_on_dealloc(reinterpret_cast<uint64_t>(&get_memory(handle.alloc_id)));
  if (std::getenv("QD_METAL_EAGER_FREE") != nullptr) {
    qd_alloc_log('F', get_memory(handle.alloc_id).mtl_buffer(), 0, (void *)&get_memory(handle.alloc_id));
    memory_allocs_.release(&get_memory(handle.alloc_id));
    return;
  }
  // S1 取证: 'D' = dealloc 入队(guard 析构, 我们这边放弃引用)时刻; 后续 'F' = 完成 handler 里
  // 真实 objc release 时刻; 'S' = 携带本批 frees 的提交。三者按序号即可还原释放管线时序。
  if (std::getenv("QD_ALLOC_LOG") != nullptr) {
    qd_alloc_log('D', get_memory(handle.alloc_id).mtl_buffer(), 0, (void *)&get_memory(handle.alloc_id));
  }
  std::lock_guard<std::mutex> lock(deferred_free_mu_);
  deferred_frees_.push_back(&get_memory(handle.alloc_id));
}

uint64_t MetalDevice::get_memory_physical_pointer(DeviceAllocation handle) {
  const MetalMemory &memory = get_memory(handle.alloc_id);
  if (__builtin_available(macOS 13.0, iOS 16.0, *)) {
    return [memory.mtl_buffer() gpuAddress];
  }
  RHI_LOG_ERROR("gpuAddress requires macOS 13.0+");
  return 0;
}

DeviceAllocation MetalDevice::create_image(const ImageParams &params) {
  if (params.export_sharing) {
    RHI_LOG_ERROR("export sharing is not available in metal");
  }

  MTLTextureDescriptor *desc = [MTLTextureDescriptor new];
  desc.width = params.x;
  desc.height = params.y;
  desc.depth = params.z;
  desc.arrayLength = 1;
  desc.pixelFormat = format2mtl(params.format);
  desc.textureType = dimension2mtl(params.dimension);
  desc.usage = usage2mtl(params.usage);

  MTLTexture_id mtl_texture = [mtl_device_ newTextureWithDescriptor:desc];

  [desc release];

  MetalImage &alloc = image_allocs_.acquire(mtl_texture);

  DeviceAllocation out{};
  out.device = this;
  out.alloc_id = reinterpret_cast<uint64_t>(&alloc);
  return out;
}
DeviceAllocation MetalDevice::import_mtl_texture(MTLTexture_id texture) {
  MetalImage &alloc = image_allocs_.acquire(texture);
  alloc.dont_destroy();

  DeviceAllocation out{};
  out.device = this;
  out.alloc_id = reinterpret_cast<uint64_t>(&alloc);
  return out;
}
void MetalDevice::destroy_image(DeviceAllocation handle) {
  RHI_ASSERT(handle.device == this);
  image_allocs_.release(&get_image(handle.alloc_id));
}

const MetalMemory &MetalDevice::get_memory(DeviceAllocationId alloc_id) const {
  return *reinterpret_cast<MetalMemory *>(alloc_id);
}

MetalMemory &MetalDevice::get_memory(DeviceAllocationId alloc_id) { return *reinterpret_cast<MetalMemory *>(alloc_id); }

const MetalImage &MetalDevice::get_image(DeviceAllocationId alloc_id) const {
  return *reinterpret_cast<MetalImage *>(alloc_id);
}

MetalImage &MetalDevice::get_image(DeviceAllocationId alloc_id) { return *reinterpret_cast<MetalImage *>(alloc_id); }

RhiResult MetalDevice::map_range(DevicePtr ptr, uint64_t size, void **mapped_ptr) {
  const MetalMemory &memory = get_memory(ptr.alloc_id);

  size_t offset = (size_t)ptr.offset;
  RHI_ASSERT(offset + size <= memory.size());

  RhiResult result = map(ptr, mapped_ptr);
  *(const uint8_t **)mapped_ptr += offset;
  return result;
}
RhiResult MetalDevice::map(DeviceAllocation alloc, void **mapped_ptr) {
  const MetalMemory &memory = get_memory(alloc.alloc_id);
  return memory.mapped_ptr(mapped_ptr);
}
void MetalDevice::unmap(DevicePtr ptr) {}
void MetalDevice::unmap(DeviceAllocation ptr) {}

// Per-call commit model (R3b documentation, for consumers):
//
// `to_numpy` costs exactly one bridge-kernel cmdlist commit plus one drain. The kernel
// cmdlist is committed by the gfx runtime (`GfxRuntime` device_to_host, `submit()`), and
// the drain happens here: when every source buffer is host-visible (the common case --
// every external-array mirror this runtime allocates is `MTLStorageModeShared`), the
// "drain" is `wait_idle()`, i.e. `waitUntilCompleted` over already-committed cmdbufs. No
// staging buffer, no blit, and NO new command buffer is enqueued for the readback itself.
// Consumers reading N arrays per frame therefore pay N bridge-kernel commits + N drains;
// merging the arrays into one kernel launch (one commit, one drain, N memcpys) is the
// way to amortize the fixed per-call cost. A batching API on the qd side would be a
// separate, additive proposal (async/event-style readback is explicitly out of scope).
//
// R2 (byte path): a host-visible source is memcpy'd straight out of its mapped memory
// after the drain, instead of blit -> fresh Shared staging -> wait -> memcpy-from-staging.
// On UMA (Apple Silicon) the old blit was Shared -> Shared, a full extra hop over the bus
// plus one allocation and one commit per call; all of that is gone on this path.
//
// Why direct map+memcpy is coherent here: `MetalDevice::allocate_memory` maps every
// host-accessible allocation (`host_read || host_write`) to `MTLStorageModeShared` --
// this backend never allocates `MTLStorageModeManaged`, so `can_map()` implies
// host-visible Shared on every macOS target, Intel dGPUs included. The pre-R2 path made
// the exact same map()+memcpy on a Shared staging buffer written by a GPU blit, so
// visibility semantics (contents valid after `waitUntilCompleted`) are unchanged; only
// the number of hops differs. Sources that are NOT host-visible (`can_map() == false`,
// e.g. `MTLStorageModePrivate` user ndarrays read by `readback_graph_do_while_flag`)
// fall back to the generic staging-blit `Device::readback_data` for exactly that subset.
RhiResult MetalDevice::readback_data(DevicePtr *device_ptr,
                                     void **data,
                                     size_t *size,
                                     int num_alloc,
                                     const std::vector<StreamSemaphore> &wait_sema) noexcept {
  if (!device_ptr || !data || !size) {
    return RhiResult::invalid_usage;
  }

  std::vector<int> direct_idx;
  std::vector<int> staged_idx;
  direct_idx.reserve(num_alloc);
  staged_idx.reserve(num_alloc);
  for (int i = 0; i < num_alloc; i++) {
    if (device_ptr[i].device != this || !data[i]) {
      return RhiResult::invalid_usage;
    }
    if (get_memory(device_ptr[i].alloc_id).can_map()) {
      direct_idx.push_back(i);
    } else {
      staged_idx.push_back(i);
    }
  }

  if (!staged_idx.empty()) {
    // Non-host-visible subset: generic staging-blit path (fresh staging per call is fine
    // here -- this subset is the rare Private-source readback, not the per-frame mirror
    // traffic). Its `submit_synced` drains the compute stream (kernel cmdlists included),
    // which is also the drain the direct subset below needs before its memcpy.
    std::vector<DevicePtr> staged_ptrs;
    std::vector<void *> staged_data;
    std::vector<size_t> staged_sizes;
    staged_ptrs.reserve(staged_idx.size());
    staged_data.reserve(staged_idx.size());
    staged_sizes.reserve(staged_idx.size());
    for (int i : staged_idx) {
      staged_ptrs.push_back(device_ptr[i]);
      staged_data.push_back(data[i]);
      staged_sizes.push_back(size[i]);
    }
    RhiResult res = Device::readback_data(staged_ptrs.data(), staged_data.data(), staged_sizes.data(),
                                          int(staged_sizes.size()), wait_sema);
    if (res != RhiResult::success) {
      return res;
    }
  } else {
    // All sources host-visible: no cmdlist, no staging, no commit. Drain the compute
    // stream's already-committed cmdbufs (pure `waitUntilCompleted` loop; a no-op when
    // the stream is idle). Ordering semantics match the old path -- committing an empty
    // cmdlist and waiting it only ever ordered against this same compute queue's FIFO.
    // `wait_sema` stays ignored, as every other Metal submit path already does.
    wait_idle();
  }

  for (int i : direct_idx) {
    void *mapped{nullptr};
    RhiResult res = this->map_range(device_ptr[i], size[i], &mapped);
    if (res != RhiResult::success) {
      return res;
    }
    memcpy(data[i], mapped, size[i]);
    this->unmap(device_ptr[i]);
  }

  return RhiResult::success;
}

RhiResult MetalDevice::create_pipeline(Pipeline **out_pipeline, const PipelineSourceDesc &src, std::string name,
                                       PipelineCache *cache) noexcept {
  RHI_ASSERT(src.type == PipelineSourceType::spirv_binary);
  try {
    *out_pipeline = MetalPipeline::create_compute_pipeline(*this, (const uint32_t *)src.data, src.size, name);
  } catch (const std::exception &e) {
    return RhiResult::error;
  }
  // `create_compute_pipeline` returns nullptr on any rejection by Apple's MSL
  // translator or the Metal pipeline-state factory; the specific reason is
  // logged via `RHI_LOG_ERROR` inside (examples: translator-internal MSL
  // errors, `XPC_ERROR_CONNECTION_INTERRUPTED` from the XPC-backed MSL
  // service). Propagate the failure as an `RhiResult::error` so the caller
  // surfaces it as a Python-level exception instead of launching with a null
  // pipeline.
  if (*out_pipeline == nullptr) {
    return RhiResult::error;
  }
  return RhiResult::success;
}

void get_binding_mappings(spirv_cross::SmallVector<spirv_cross::Resource> *resource_list,
                          spirv_cross::CompilerMSL *compiler, MetalShaderBindingMapping *mapping, bool isVertexStage,
                          bool isCombinedSampler) {

  for (auto &resource : *resource_list) {
    int msl_index = compiler->get_automatic_msl_resource_binding(resource.id);
    int binding = compiler->get_decoration(resource.id, spv::DecorationBinding);
    int sampler_index = -1;
    if (isCombinedSampler) {
      sampler_index = compiler->get_automatic_msl_resource_binding_secondary(resource.id);
    }

    std::pair<int, int> MSL_index_pair = std::make_pair(msl_index, sampler_index);
    if (isVertexStage) {
      mapping->vertex[binding] = MSL_index_pair;
      mapping->max_vert_buffer_index = std::max(mapping->max_vert_buffer_index, msl_index);
    } else {
      mapping->fragment[binding] = MSL_index_pair;
    }
  }
}

std::unique_ptr<Pipeline> MetalDevice::create_raster_pipeline(const std::vector<PipelineSourceDesc> &src,
                                                              const RasterParams &raster_params,
                                                              const std::vector<VertexInputBinding> &vertex_inputs,
                                                              const std::vector<VertexInputAttribute> &vertex_attrs,
                                                              std::string name) {

  // (geometry shaders aren't supported in Vulkan backend either)
  RHI_ASSERT(src.size() == 2);
  bool has_vertex = false;
  bool has_fragment = false;
  for (auto &pipe_source_desc : src) {
    RHI_ASSERT(pipe_source_desc.type == PipelineSourceType::spirv_binary);
    if (pipe_source_desc.stage == PipelineStageType::vertex)
      has_vertex = true;
    if (pipe_source_desc.stage == PipelineStageType::fragment)
      has_fragment = true;
  }
  RHI_ASSERT(has_fragment && has_vertex);

  spirv_cross::CompilerMSL::Options options{};

  // Compile spirv binaries to MSL source
  MetalShaderBindingMapping mapping;
  std::string msl_vert_source = "";
  std::string msl_frag_source = "";
  for (int i = 0; i < 2; i++) {
    const uint32_t *spv_data = (const uint32_t *)src[i].data;

    RHI_ASSERT((size_t)spv_data % sizeof(uint32_t) == 0);
    RHI_ASSERT(src[i].size % sizeof(uint32_t) == 0);

    const bool isVertexStage = src[i].stage == PipelineStageType::vertex;

    spirv_cross::CompilerMSL compiler(spv_data, src[i].size / sizeof(uint32_t));
    compiler.set_msl_options(options);
    compiler.rename_entry_point(
        "main", isVertexStage ? std::string(kMetalVertFunctionName) : std::string(kMetalFragFunctionName),
        isVertexStage ? spv::ExecutionModelVertex : spv::ExecutionModelFragment);

    auto *msl_string = isVertexStage ? &msl_vert_source : &msl_frag_source;
    try {
      *msl_string = compiler.compile();
    } catch (const spirv_cross::CompilerError &e) {
      std::array<char, 4096> msgbuf;
      snprintf(msgbuf.data(), msgbuf.size(), "(spirv-cross compiler) %s: %s", name.c_str(), e.what());
      RHI_LOG_ERROR(msgbuf.data());
      return nullptr;
    }

    // Find mapping of GLSL binding to MSL index
    spirv_cross::ShaderResources shader_res = compiler.get_shader_resources(compiler.get_active_interface_variables());

    get_binding_mappings(&shader_res.uniform_buffers, &compiler, &mapping, isVertexStage, false);
    get_binding_mappings(&shader_res.storage_buffers, &compiler, &mapping, isVertexStage, false);
    get_binding_mappings(&shader_res.sampled_images, &compiler, &mapping, isVertexStage, true);
    get_binding_mappings(&shader_res.storage_images, &compiler, &mapping, isVertexStage, false);
  }

  // Compile MSL source to MTLLibrary
  MetalRasterLibraries raster_libs;
  raster_libs.vertex = get_mtl_library(msl_vert_source);
  raster_libs.fragment = get_mtl_library(msl_frag_source);

  // Get the MTLFunctions
  MetalRasterFunctions mtl_functions;
  mtl_functions.vertex = get_mtl_function(raster_libs.vertex, std::string(kMetalVertFunctionName)),
  mtl_functions.fragment = get_mtl_function(raster_libs.fragment, std::string(kMetalFragFunctionName));

  // Set vertex descriptor
  MTLVertexDescriptor *vd = [MTLVertexDescriptor new];
  for (auto &vert_attr : vertex_attrs) {
    int location = vert_attr.location;
    vd.attributes[location].format = vertexformat2mtl(vert_attr.format);
    vd.attributes[location].offset = vert_attr.offset;
    vd.attributes[location].bufferIndex = vert_attr.binding + mapping.max_vert_buffer_index + 1;
  }
  for (auto &vert_input : vertex_inputs) {
    int buffer_index = vert_input.binding + mapping.max_vert_buffer_index + 1;
    vd.layouts[buffer_index].stride = vert_input.stride;
    vd.layouts[buffer_index].stepFunction =
        vert_input.instance ? MTLVertexStepFunctionPerInstance : MTLVertexStepFunctionPerVertex;
    vd.layouts[buffer_index].stepRate = 1;
  }

  // Create the pipeline object
  return std::make_unique<MetalPipeline>(*this, raster_libs, mtl_functions, vd, mapping, raster_params);
}

MTLFunction_id MetalDevice::get_mtl_function(MTLLibrary_id mtl_lib, const std::string &func_name) const {

  MTLFunction_id mtl_function = nil;
  NSString *entry_name_ns = [[NSString alloc] initWithUTF8String:func_name.c_str()];
  mtl_function = [mtl_lib newFunctionWithName:entry_name_ns];
  [entry_name_ns release];
  if (mtl_function == nil) {
    RHI_LOG_ERROR("cannot extract entry point function from shader library");
  }
  return mtl_function;
}


MTLLibrary_id MetalDevice::get_mtl_library(const std::string &source) const {
  MTLLibrary_id mtl_library = nil;
  NSError *err = nil;
  // A69: floating-point contraction is a separate knob from the math mode on Metal
  // (MTLMathModeSafe makes division/compare IEEE but still lets the compiler fuse
  // a*b-c*d into FMA; measured 7234/20000 mismatches up to 1664 ulp vs step-wise f32).
  // The LLVM backends never contract without the fast_math flag, so strict mode also
  // pins contraction off at the source level.
  std::string src_text = fast_math_ ? source : ("#pragma METAL fp contract(off)\n" + source);
  NSString *msl_ns = [[NSString alloc] initWithUTF8String:src_text.c_str()];
  // Match SPIRV-Cross's MSL version. `atomic_float` (from OpAtomicFAddEXT) is only valid under
  // MTLLanguageVersion3_0+; compiling with options:nil rejects it as "unknown type name".
  // A69: options are now always built so the Program-level `fast_math` flag reaches the
  // shader compiler. Metal defaults to fast math (FMA contraction, reassociation, no-NaN/Inf
  // assumptions); `fast_math=False` selects the IEEE-strict mode that matches the LLVM
  // backends, which emit plain fmul/fadd without contraction when the flag is off.
  MTLCompileOptions *compile_opts = [[MTLCompileOptions alloc] init];
  DeviceCapabilityConfig caps = get_caps();
  if (caps.contains(DeviceCapability::spirv_has_atomic_float_add) ||
      caps.contains(DeviceCapability::spirv_has_atomic_float)) {
    if (@available(macOS 13.0, iOS 16.0, *)) {
      compile_opts.languageVersion = MTLLanguageVersion3_0;
    }
  }
  if (@available(macOS 15.0, iOS 18.0, *)) {
    compile_opts.mathMode = fast_math_ ? MTLMathModeFast : MTLMathModeSafe;
  } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    compile_opts.fastMathEnabled = fast_math_ ? YES : NO;
#pragma clang diagnostic pop
  }
  // ---- H1 ①: metallib 文件缓存(命中 = 本地反序列化,不经守护进程) ----
  // 写侧 = H1③ 预热工具(QD_DUMP_MSL_DIR 导出键控 .msl → 离线 metal CLI 编译,
  // 超时 kill 重试);运行时 MTLLibrary 不可序列化(MTLDynamicLibrary 不满足
  // MTLLibrary 协议),所以运行时只读缓存、不写。
  const bool cache_on = qd_pipeline_cache_enabled();
  std::string metallib_path;
  if (cache_on) {
    if (@available(macOS 11.0, *)) {
      DeviceCapabilityConfig caps_h = get_caps();
      const char *lv = (caps_h.contains(DeviceCapability::spirv_has_atomic_float_add) ||
                        caps_h.contains(DeviceCapability::spirv_has_atomic_float))
                           ? "lv30" : "lv22";
      std::string key = qd_sha256_hex(lv + src_text);
      metallib_path = qd_pipeline_cache_dir(*this) + "/" + key + ".metallib";
      qd_mkdir_p(qd_pipeline_cache_dir(*this));
      {
        std::lock_guard<std::mutex> lock(g_pipeline_cache_mu);
        auto it = g_metallib_cache.find(metallib_path);
        if (it != g_metallib_cache.end()) {
          return [it->second retain];
        }
      }
      if ([[NSFileManager defaultManager] fileExistsAtPath:[NSString stringWithUTF8String:metallib_path.c_str()]]) {
        NSData *data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:metallib_path.c_str()]];
        if (data != nil) {
          dispatch_data_t dd = dispatch_data_create(data.bytes, data.length, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
          MTLLibrary_id lib = [mtl_device_ newLibraryWithData:dd error:&err];
          if (lib != nil) {
            std::lock_guard<std::mutex> lock(g_pipeline_cache_mu);
            g_metallib_cache.emplace(metallib_path, lib);
            if (std::getenv("QD_PIPELINE_LOG") != nullptr) {
              std::fprintf(stderr, "[Metal] library cache HIT (%zu bytes msl)\n", src_text.size());
              std::fflush(stderr);
            }
            return [lib retain];
          }
          err = nil;  // 缓存损坏 → 源编译
        }
      }
      // 缓存未命中 → 下方源编译;导出键控 .msl 供 H1③ 预热工具离线编译
      // (运行时 MTLLibrary 不可序列化,写侧只能由 CLI 完成)。
      // QD_PIPELINE_PRIME=1 显式开启:大规模测试套件有数千独特 kernel,
      // 默认 dump 的 I/O 会拖慢 battery(实测 constraint 1.7min→13min)。
      if (std::getenv("QD_PIPELINE_PRIME") != nullptr) {
        std::string msl_dump_path = qd_pipeline_cache_dir(*this) + "/" + key + ".msl";
        std::FILE *f = std::fopen(msl_dump_path.c_str(), "w");
        if (f != nullptr) {
          // 首行标记 = 语言版本|数学模式(预热工具据此选 CLI 旗标;键仍为
          // sha256(lv+src_text),math 模式经 contract pragma 已内含于 src_text)
          std::fprintf(f, "%s|fm%d\n", lv, fast_math_ ? 1 : 0);
          std::fwrite(src_text.data(), 1, src_text.size(), f);
          std::fclose(f);
        }
      }
    }
  }
  if (cache_on && !metallib_path.empty() && std::getenv("QD_PIPELINE_ARCHIVE") != nullptr &&
      std::getenv("QD_PIPELINE_NO_CLI") == nullptr) {
    // H3: 未命中 → 离线 CLI 编 metallib(不经守护进程)→ 加载并入缓存。
    DeviceCapabilityConfig caps_c = get_caps();
    const bool lv30 = caps_c.contains(DeviceCapability::spirv_has_atomic_float_add) ||
                      caps_c.contains(DeviceCapability::spirv_has_atomic_float);
    if (std::getenv("QD_PIPELINE_LOG")) {
      std::fprintf(stderr, "[Metal] library cache MISS (%zu bytes msl) -> offline CLI\n", src_text.size());
      std::fflush(stderr);
    }
    if (qd_cli_compile_metallib(src_text, lv30, fast_math_, metallib_path)) {
      NSData *data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:metallib_path.c_str()]];
      if (data != nil) {
        dispatch_data_t dd = dispatch_data_create(data.bytes, data.length, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        MTLLibrary_id lib = [mtl_device_ newLibraryWithData:dd error:&err];
        if (lib != nil) {
          std::lock_guard<std::mutex> lock(g_pipeline_cache_mu);
          g_metallib_cache.emplace(metallib_path, lib);
          [compile_opts release];
          [msl_ns release];
          return [lib retain];
        }
        err = nil;
      }
    }
    if (std::getenv("QD_PIPELINE_ARCHIVE_STRICT") != nullptr) {
      std::fprintf(stderr,
                   "[Metal] STRICT: offline CLI compile failed (msl_bytes=%zu); refusing daemon "
                   "MSL compile outside the cooperative window\n", src_text.size());
      std::fflush(stderr);
      [compile_opts release];
      [msl_ns release];
      return nil;
    }
  }
  if (std::getenv("QD_PIPELINE_LOG")) {
    std::fprintf(stderr, "[Metal] library daemon compile (%zu bytes msl)\n", src_text.size());
    std::fflush(stderr);
  }
  mtl_library = [mtl_device_ newLibraryWithSource:msl_ns options:compile_opts error:&err];
  [compile_opts release];
  [msl_ns release];
  if (mtl_library == nil) {
    std::array<char, 4096> msgbuf;
    if (err != nil) {
      snprintf(msgbuf.data(), msgbuf.size(),
               "cannot compile metal library from source (msl_bytes=%zu): %s "
               "(code=%d)",
               source.size(), err.localizedDescription.UTF8String, (int)err.code);
    } else {
      // Apple's `com.apple.MTLCompilerService` returned nil library + nil
      // NSError - the XPC service dropped its connection during MSL -> AIR
      // compile. One known trigger is the compiler service exceeding a
      // per-process memory budget on a large source. Surface the MSL byte size
      // so the offending input is easy to spot.
      snprintf(msgbuf.data(), msgbuf.size(),
               "Apple's Metal compiler service dropped its XPC connection "
               "while compiling MSL -> AIR "
               "(cross-compiled MSL size: %zu bytes), returning nil with no "
               "NSError. This can happen when the "
               "cross-compiled source is large enough that the compiler "
               "service exceeds a per-process memory "
               "budget mid-compile. Reducing the cross-compiled MSL working "
               "set is the most reliable workaround.",
               source.size());
    }
    // QD_WARN rather than QD_ERROR: see `create_compute_pipeline` for the
    // noexcept-boundary rationale. Caller converts the nullptr return to a
    // `RhiResult::error` which then surfaces as a Python `RuntimeError`.
    QD_WARN("[metal_device.mm] {}", msgbuf.data());
    return nil;
  }
  return mtl_library;
}

ShaderResourceSet *MetalDevice::create_resource_set() { return new MetalShaderResourceSet(*this); }

RasterResources *MetalDevice::create_raster_resources() { return new MetalRasterResources(this); }

Stream *MetalDevice::get_compute_stream() { return compute_stream_.get(); }
Stream *MetalDevice::get_graphics_stream() {
  // FIXME: (penguinliong) Support true multistream in the future. We need a
  // working semaphore.
  return compute_stream_.get();
}
void MetalDevice::wait_idle() { compute_stream_->command_sync(); }

// A72 metal kernel profiler ----------------------------------------------------
void MetalDevice::profiler_record(std::string kernel_name, double gpu_ms) {
  std::lock_guard<std::mutex> lock(profiler_mu_);
  profiler_records_.emplace_back(std::move(kernel_name), gpu_ms);
  if (profiler_pending_ > 0) {
    profiler_pending_ -= 1;
  }
}

void MetalDevice::profiler_sync() {
  // synchronize() has already drained the queue via wait_idle; the completion
  // handlers fire on Metal's internal queue, which normally lands before
  // wait_idle returns. Bound the wait so a dropped handler degrades to a warn
  // instead of hanging the profiler.
  for (int i = 0; i < 2000 && profiler_pending_.load() > 0; ++i) {
    struct timespec ts = {0, 500 * 1000};  // 0.5 ms
    nanosleep(&ts, nullptr);
  }
  if (profiler_pending_.load() > 0) {
    QD_WARN(
        "[metal profiler] {} scoped command buffer(s) never reported GPU times; "
        "their records are dropped",
        profiler_pending_.load());
    profiler_pending_.store(0);
  }
}

std::vector<std::pair<std::string, double>> MetalDevice::profiler_flush_sampled_time() {
  std::lock_guard<std::mutex> lock(profiler_mu_);
  return std::move(profiler_records_);
}
// ------------------------------------------------------------------------------

void MetalDevice::memcpy_internal(DevicePtr dst, DevicePtr src, uint64_t size) {
  Stream *stream = get_compute_stream();
  auto [cmd, res] = stream->new_command_list_unique();
  RHI_ASSERT(res == RhiResult::success);
  cmd->buffer_copy(dst, src, size);
  stream->submit_synced(cmd.get());
}

} // namespace metal
} // namespace quadrants::lang

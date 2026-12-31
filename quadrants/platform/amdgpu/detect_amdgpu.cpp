#include "quadrants/platform/amdgpu/detect_amdgpu.h"

#if defined(QD_WITH_AMDGPU)
#include "quadrants/rhi/amdgpu/amdgpu_driver.h"
#include "quadrants/rhi/amdgpu/amdgpu_mcpu.h"
#endif

namespace quadrants {

bool is_rocm_api_available() {
#if defined(QD_WITH_AMDGPU)
  // Headless cross-compile (amd_support P0-2): QD_AMDGPU_MCPU declares the
  // compile pipeline usable without a HIP runtime/driver — arch selection
  // and Program creation proceed in compile-only mode (device ops gate on
  // amdgpu_headless_compile()).
  if (lang::amdgpu_headless_compile()) {
    return true;
  }
  return lang::AMDGPUDriver::get_instance_without_context().detected();
#else
  return false;
#endif
}

}  // namespace quadrants

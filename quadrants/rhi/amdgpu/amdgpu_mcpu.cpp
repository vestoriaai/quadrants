//
// Headless cross-compile support for the AMDGPU codegen pipeline
// (amd_support P0-2, 2026-12-29). See amdgpu_mcpu.h for the contract.
//
#include "quadrants/rhi/amdgpu/amdgpu_mcpu.h"

#include <cstdlib>

#include "quadrants/rhi/amdgpu/amdgpu_context.h"

namespace quadrants {
namespace lang {

std::string resolve_amdgpu_mcpu() {
  const char *override_mcpu = std::getenv("QD_AMDGPU_MCPU");
  if (override_mcpu != nullptr && override_mcpu[0] != '\0') {
    return std::string(override_mcpu);
  }
  return AMDGPUContext::get_instance().get_mcpu();
}

bool amdgpu_headless_compile() {
  const char *override_mcpu = std::getenv("QD_AMDGPU_MCPU");
  return override_mcpu != nullptr && override_mcpu[0] != '\0';
}

}  // namespace lang
}  // namespace quadrants

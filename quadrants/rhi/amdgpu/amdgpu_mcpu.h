//
// Headless cross-compile support for the AMDGPU codegen pipeline
// (amd_support P0-2, 2026-12-29).
//
// QD_AMDGPU_MCPU=<gfx target> (e.g. "gfx942") lets compile-only surfaces
// resolve the mcpu string without constructing AMDGPUContext, whose
// constructor requires a visible HIP device (driver init + device_get +
// primary ctx retain). Scope is deliberately narrow: the codegen-side call
// sites (jit_amdgpu target-machine creation + hsaco key, llvm_context
// amdgpu module preparation). Runtime loading paths keep the
// device-attached singleton untouched — on a real device the resolver
// returns exactly the singleton value, so keys and behavior are identical.
//
// Companion envs for a fully headless hsaco build:
//   QD_LIB_DIR=<dir containing runtime_rocm70/>  (device bitcode libraries)
//   ROCM_PATH=<dir containing llvm/bin/ld.lld>   (hsaco link step)
//   QD_TMP_DIR=<persistent dir>                  (keep intermediate .o/.hsaco)
#pragma once

#include <string>

namespace quadrants {
namespace lang {

// Env override first (QD_AMDGPU_MCPU), else the device-attached singleton.
std::string resolve_amdgpu_mcpu();

// True when QD_AMDGPU_MCPU is set: codegen may run without a device and
// must never construct AMDGPUContext (neither queries nor its lock).
bool amdgpu_headless_compile();

}  // namespace lang
}  // namespace quadrants

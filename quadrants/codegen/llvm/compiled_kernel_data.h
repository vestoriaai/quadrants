#pragma once

#include "quadrants/codegen/compiled_kernel_data.h"
#include "quadrants/codegen/llvm/llvm_compiled_data.h"
#include "quadrants/program/callable.h"

#include "llvm/IR/LLVMContext.h"

namespace quadrants::lang {

namespace LLVM {

class CompiledKernelData : public lang::CompiledKernelData {
 public:
  struct InternalData {
    std::vector<std::pair<int, Callable::Parameter>> args;
    std::vector<Callable::Ret> rets;
    LLVMCompiledKernel compiled_data;

    // W43B P0-1b: manager key of this artifact (serialized at END of the
    // field list; old caches without it fail strict parse -> miss -> recompile,
    // self-healing). transient_cubin is process-only (never serialized).
    std::string kernel_key;
    std::string transient_cubin;

    const StructType *ret_type = nullptr;
    size_t ret_size{0};

    const StructType *args_type = nullptr;
    size_t args_size{0};

    QD_IO_DEF(args, rets, compiled_data, ret_type, ret_size, args_type, args_size, kernel_key);

    InternalData() = default;

    InternalData(const InternalData &o)
        : args(o.args),
          rets(o.rets),
          compiled_data(o.compiled_data.clone()),
          ret_type(o.ret_type),
          ret_size(o.ret_size),
          args_type(o.args_type),
          args_size(o.args_size) {
    }

    InternalData(InternalData &&o) = default;
  };

  CompiledKernelData() = default;
  CompiledKernelData(Arch arch, InternalData data);

  Arch arch() const override;
  size_t num_tasks() const override {
    return data_.compiled_data.tasks.size();
  }

  // W43B P0-1b accessors
  void set_kernel_key(const std::string &key) override {
    data_.kernel_key = key;
  }
  const std::string &kernel_key() const {
    return data_.kernel_key;
  }
  void set_transient_cubin(std::string cubin) override {
    data_.transient_cubin = std::move(cubin);
  }
  const std::string &transient_cubin() const {
    return data_.transient_cubin;
  }
  std::unique_ptr<lang::CompiledKernelData> clone() const override;

  Err check() const override;

  const InternalData &get_internal_data() const {
    return data_;
  }

  std::string debug_dump_to_string() const override;  // for debug/dev/testing only

 protected:
  Err load_impl(const CompiledKernelDataFile &file, bool with_module = true) override;
  Err dump_impl(CompiledKernelDataFile &file) const override;

 private:
  llvm::LLVMContext llvm_ctx_;
  Arch arch_;
  InternalData data_;
};

}  // namespace LLVM

}  // namespace quadrants::lang

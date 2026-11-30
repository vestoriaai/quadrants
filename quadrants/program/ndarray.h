#pragma once

#include <cstdint>
#include <vector>

#include "quadrants/inc/constants.h"
#include "quadrants/ir/ir.h"
#include "quadrants/ir/type_utils.h"
#include "quadrants/rhi/device.h"

namespace quadrants::lang {

class Program;
class NdarrayRwAccessorsBank;

class QD_DLL_EXPORT Ndarray {
 public:
  /* Constructs a Ndarray managed by Program.
   * Memory allocation and deallocation is handled by Program.
   * TODO: Ideally Ndarray shouldn't worry about memory alloc/dealloc at all.
   */
  explicit Ndarray(Program *prog,
                   const DataType type,
                   const std::vector<int> &shape,
                   ExternalArrayLayout layout = ExternalArrayLayout::kNull,
                   const DebugInfo &dbg_info = DebugInfo(),
                   bool host_visible = false);

  /* Constructs a Ndarray from an existing DeviceAllocation.
   * It doesn't handle the allocation and deallocation.
   * You can see a Ndarray as a view or interpretation of DeviceAllocation
   * with specified dtype & layout.
   */
  explicit Ndarray(DeviceAllocation &devalloc,
                   const DataType type,
                   const std::vector<int> &shape,
                   ExternalArrayLayout layout = ExternalArrayLayout::kNull,
                   const DebugInfo &dbg_info = DebugInfo());

  /* Constructs a Ndarray from an existing DeviceAllocation.
   * This is an overloaded constructor for constructing Ndarray with TensorType
   * elements "type" is expected to be PrimitiveType
   */
  explicit Ndarray(DeviceAllocation &devalloc,
                   const DataType type,
                   const std::vector<int> &shape,
                   const std::vector<int> &element_shape,
                   ExternalArrayLayout layout = ExternalArrayLayout::kNull,
                   const DebugInfo &dbg_info = DebugInfo());

  DeviceAllocation ndarray_alloc_{kDeviceNullAllocation};
  DataType dtype;
  // Invariant: Since ndarray indices are flattened for vector/matrix, this is
  // always true:
  //   num_active_indices = shape.size()
  std::vector<int> shape;
  ExternalArrayLayout layout{ExternalArrayLayout::kNull};
  DebugInfo dbg_info;
  // CPU-10 补充 30: cached D2H staging for `read()`. `read_int` sits on the
  // solver's per-iteration convergence path; the per-call staging allocation
  // is MANAGED (host_read param) and allocate_memory() sync-memsets it — a
  // memset on a GPU-resident managed page costs ~100µs of driver work per
  // read (CUPTI "Memset (Managed)" on humanoid). Element size is constant
  // per array, so one cached staging serves every read; released with the
  // Ndarray (DeviceAllocationGuard frees at program teardown order).
  mutable DeviceAllocationUnique read_staging_;

  std::vector<int> get_element_shape() const;
  DataType get_element_data_type() const;
  intptr_t get_data_ptr_as_int() const;
  intptr_t get_device_allocation_ptr_as_int() const;
  DeviceAllocation get_device_allocation() const;
  std::size_t get_element_size() const;
  std::size_t get_nelement() const;
  TypedConstant read(const std::vector<int> &I) const;
  void write(const std::vector<int> &I, TypedConstant val) const;
  int64 read_int(const std::vector<int> &i);
  // [R5b] Stale-tolerant fast read for convergence polling (QD_PLAN loop).
  // Host-visible ndarrays (Metal: MTLStorageModeShared) are read in place -- NO
  // flush/wait_idle/staging. May return a stale value while the compute stream is
  // still executing; callers must tolerate staleness (bounded-overshoot loops).
  // Non-host-visible arrays fall back to the sync path read_int(). CPU: storage is
  // host memory and launches are inline -- no race.
  int64 read_int_nosync(const std::vector<int> &i);
  uint64 read_uint(const std::vector<int> &i);
  float64 read_float(const std::vector<int> &i);
  void write_int(const std::vector<int> &i, int64 val);
  void write_float(const std::vector<int> &i, float64 val);

  const std::vector<int> &total_physical_shape() const {
    return total_physical_shape_;
  }
  /* R5: true iff this ndarray's backing memory was allocated host-accessible
   * (`host_read` set; Metal maps that to MTLStorageModeShared). Such buffers
   * can be read/written directly from the host after a stream drain, skipping
   * the bridge-kernel copies. See Program::ndarray_copy_to_host. */
  bool is_host_visible() const {
    return host_visible_;
  }
  ~Ndarray();

 private:
  std::size_t nelement_{1};
  std::size_t element_size_{1};
  std::vector<int> total_physical_shape_;
  bool host_visible_{false};

  Program *prog_{nullptr};
};

}  // namespace quadrants::lang

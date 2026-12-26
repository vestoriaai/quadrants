#pragma once

#include <vector>

#include <nanobind/nanobind.h>

#include "quadrants/ir/snode.h"

namespace quadrants::lang {
class Program;
class Ndarray;

// T3-P8(2026-12-23): ndarray 对物理连续 memcpy D2D(引擎当前流, capture-aware)。
// seg 合批核在 vivo 仅 ~6-80GB/s(寻址形态瓶颈), memcpy 走 DMA 引擎 — 位级精确
// 且 dtype 无关。非 CUDA arch 抛错 → python 侧回退 kernel 路径。
void ndarray_memcpy_d2d(Program *program, Ndarray *dst, Ndarray *src);

nanobind::capsule ndarray_to_dlpack(Program *program,
                                    nanobind::object owner,
                                    Ndarray *ndarray,
                                    const std::vector<int> &layout = {},
                                    bool versioned = false);
nanobind::capsule field_to_dlpack(Program *program,
                                  SNode *snode,
                                  int element_ndim,
                                  int n,
                                  int m,
                                  bool versioned = false);
}  // namespace quadrants::lang

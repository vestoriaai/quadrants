# gpu-primitives 受益核清单(P1 vec 归约)

> 依据: `docs/gpu_primitives_development_spec.md` §2-P1 + mujoqo worklog §21.55-§21.56
> + ledger §四十六/四十七/四十八。mujoqo 仓只读 — 本清单**只报告受益点, 不实施**;
> 改造属 mujoqo 线。
> P1 落地形态: `qd.simt.subgroup.reduce_add / reduce_all_add` 接受 kernel 作用域
> vecN(≤任意 1D 长度, vec2/3/4 已探针钉死), trace 期逐分量展开为标量 shuffle 树
> (quadrants-primitivewt @ 971182e, 零 C++)。

## 0. 语义/成本基线(判读下表的前提)

- **逐位一致**: vecN reduce 的每分量 shuffle 树与手写标量展开完全同构
  (`_probe/p1_vec_reduce_accept.py` uint32 全等验证) → 受益核改造不引入数值回归。
- **shuffle 数不变**: vec3 reduce_add = 15 shfl.sync = 3×标量形态(PTX 审计 parity,
  同探针)。归约合并的收益**不在** GPU 指令数, 在 (a) kernel 源 9→3 调用位、
  (b) host trace 期 9 次 @func inline → 3 次(编译期)、(c) 表达能力
  (此前是引擎硬拒绝)。
- ledger §四十八结论仍然成立: shuffle 归约已是 HW 最快路径, 手工 shared 树无净赢;
  本原语不改变该成本模型, 只是移除「合并形态被 codegen 拒绝」的阻塞。

## 1. mujoqo 受益核(逐位)

| # | 核 / 位置 | 现形态 | P1 后形态 | 预期收益 | 数值风险 |
|---|---|---|---|---|---|
| B1 | `_linesearch_rowpar` 行求值段 `solver.py:2287-2289` | `part` 为 `qd.math.vec3` 局部量, 逐分量 3×标量 `reduce_add(part[c])` | `rows = reduce_add(part)` 1 次 | 源 3→1; trace 3→1 | 零(逐位) |
| B2 | 同核 α 求值段 `solver.py:2450-2458` | `p_lo/p_hi/p_mid` 各 vec3, 9×标量 reduce(= ledger §四十六 每迭代 9 归约、45 shfl/lane 的来源) | 3×vec3 reduce = 9→3 调用位(§46 规格终于可实施) | 源 9→3; trace 9→3 | 零(逐位; 每分量树序不变) |
| B3 | 同核 jv 段 `solver.py:2375-2377` | `acc0-2` 3×标量 | 1×vec3(若 2375 段的三个累加可组织为 vec3 局部量) | 源 3→1 | 零 |
| B4 | 同核 gauss 段 `solver.py:2306-2307` | `g0_p/g1_p` 2 个独立标量 | 可打包 vec2(需把两个标量累加改 vec2 形态) | 源 2→1 | 零 |
| B5 | `_m0_kin_rev_lvl` 家族 `smooth.py`(com/cvel 上树累加, ~1820-2050 一带) | shared staging(`com_sh[wl,lane*3+{0,1,2}]`)+ 多级 `subgroup.sync` + block.sync | 上树阶段归约点可用 `reduce_add(vec3)` 表达(替代手写 staged 树的候选) | **候选, 需 mujoqo 侧重写分析** — 现形态是跨 lane 树形累加, 非纯 reduce; 是否净赢以 e2e 为准(参照寄存器块文档 §7.5.1 教训: 探针赢≠e2e 赢) | 需逐位验证 |
| B6 | `contact_jac_block`(F5, 0.095ms) | Jqvel 行标量 `reduce_add` | 摩擦行 vec5(`contact_friction vec5`)可打包 | 低优先; F5 已达标 | 零 |
| B7 | `_m0_qpos0_reduce_cuda` `smooth.py:1161` | 标量(已是 block 两级归约) | 不动 | — | — |

### 1.1 LS rowpar 量化口径(给 mujoqo 线的预期管理)

- §四十六规格「归约合并 9→3」落地后: **GPU shfl 数不变**(45→45, 3×15),
  收益 = 源码/编译期; LS 0.065 vs mjwarp 0.025 的差距**不会**由此闭合 —
  §四十八已把差距归入 CUPTI 级深挖(occupancy/行映射/迭代数), 本原语只是解除
  「合并形态无法表达」的特性阻塞。
- 期望管理: B1-B4 属「表达 + 编译期 + 源简洁」收益; e2e 变化预期在噪声带内,
  以 mujoqo 侧门(包络 + forward/solver + probe)实测为准。

## 2. 引擎侧后续(quadrants 本仓, 均为候选非承诺)

- `qd.simt.block.reduce_*`(block.py, 经 `_reduce_tiled` 组合): 同一
  `_expand_tensor_reduce` 机制可推广到 block 级 vecN 归约(需另立判决)。
- `subgroup.reduce_{min,max,*}` 家族与 `inclusive/exclusive/segmented` 扫描:
  `_expand_tensor_reduce` 是 op 无关的, 接线各为 3 行 wrapper; 按需立项
  (本线按任务书只交付 add 家族)。
- `subgroup.shuffle(vecN, lane)`: 见 P2 判决报告
  (`docs/gpu_primitives_p2p3_judgment.md`) — 不做(无在世受益核)。

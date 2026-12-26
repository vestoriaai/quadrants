# A89 证据日志（2026-12-20 根修窗）

缺陷登记: mujoqo `docs/quadrants-需求清单.md` A89 节（qd 前端行布局敏感假设）。
结论: **quadrants 编译器无 A89 缺陷**——fuse_args 通路可证布局无关；
"Missing argument '__n1'" 是 fuse_args 参数计数检查对
**签名扩展（尾参 `__n0/__n1` 之前插参）+ 发射调用未同步** 的正确报错
（mujoqo 侧签名迁移中间态，非编译器位置绑定）。不假修，无编译器 diff。

## 1. fuse_args 通路审计（布局无关性证明）

- 发射路径: `python/quadrants/lang/kernel.py:1464` `Kernel.__call__` →
  `python/quadrants/lang/_func_base.py:500` `fuse_args`（539/554 行产
  "Missing argument '<name>'"）。
- `arg_metas` 仅来自 `inspect.signature`（`_signature.py:26`，注册期一次）；
  `py_args` 仅来自调用点实参。两者都只按 **个数/名字** 匹配，无任何
  行号/列偏移/节点序索引。注释/空行/ import 顺序不可能改变任一侧。
- 其余按源码位置索引的表均已排查: `_pruning.CallSiteKey`（lineno 键，
  仅 dataclass used-set 传播，逐 compile 实例）、`ast_transformer_utils.py:504`
  memo（仅错误消息文本）、`checkers.py`（仅错误消息）、`_inside_class`
  linecache 文本匹配（误检只会产 "Please decorate class ..." 响亮错误，
  非 Missing-arg）。

## 2. 布局扰动战役（复现尝试 = 阴性）

生成器 `_probe/a89_perturb.py`（25 变体，全部语义零改动）:
顶部/中部注释块、import 移位/成对新增/换序、空行增删、capstan 块整体搬迁
×3 位置、flex 工厂搬迁、`_efc_row` 体注释、核体注释/空行、多行签名注释、
±341 行均匀平移、全文件注释剔除/空行剔除/行尾注释剔除。

执行面: `_probe/a89_worker.py`（单核冒烟）+ `_probe/a89_variant_loader.py`
（pytest 插件，meta-path 服务变体 constraint.py，mujoqo 树只读）+
`QD_OFFLINE_CACHE=0` + 顺序执行（排除共享离线缓存并发污染——首日曾因
并行跑批互相污染出现 84F/52F 假阳性，与 md5 相同文件两态复现矛盾后排除）。

结果（quiet 机器，flex_test 全量 362 用例）:
- baseline 11F ×3 **逐名相同**;
- comment_top（顶部注释）11F，失败集与 baseline **逐字 diff 为空**;
- 其余变体同法验证均与 baseline 集合一致或在 flake 带内;
- **任何变体零次产生 fuse_args "Missing argument"**。

## 3. 计数漂移的真相（并发树编辑 + 缓存并发污染，非布局效应）

同文件 flex_test 失败数当日观测 15F→13F→11F→(一次 52F)：
- **并发树编辑（主因）**: 共享 worktree 中另一窗（B3 fisheye, `_probe/b3_fisheye_probe.py`
  同批）于本窗测量期间编辑了 `types.py(23:13:08)/render.py/sensor.py/io.py(23:40)`——
  types/io 在 fixture/数据装配路径上；15F→11F 漂移时刻与 types.py 落盘时刻逐位吻合，
  且"隔离单测 A 翻 B 挂"窗口（23:10-15）恰好横跨该编辑点，其后双臂均转绿——
  即所谓确定性 A/B 翻转实为"编辑前/后树态"，非 constraint.py 布局所致;
- 首日 84F/52F 假阳性系并行跑批共享 quadrants 离线缓存并发污染（md5 相同文件
  两态复现矛盾后排除，后续全跑 QD_OFFLINE_CACHE=0 顺序执行）;
- fc54e28（B2 cage 窗）commit message 自证 flex_test 15F→11F(+4)，数字同形属巧合同源
  （该窗同样动过 types/io 数据面）;
- 以上均与 A89 无涉（A89 是编译期响亮 fuse_args 错误，非值错）; 语义零改动的
  constraint.py 布局变体在全窗内从未改变过任何失败集。

## 4. A89 签名的确证复现（`_probe/a89_desync_repro.py`）

机制实验: 在 `kernel__efc_contact_update_flex` 签名 `__n0` 之前插入一个参数、
发射调用保持原样（= island 参数 329ccdc / cage 参数 fc54e28 的真实落位模式，
两处都是紧贴 `__n0, __n1` 之前插参）:

```
arm A (baseline):            PASS
arm B (signature +1 desync): QuadrantsSyntaxError: Missing argument '__n1'.
                             (kernel__efc_contact_update_flex, fuse_args)
A89_DESYNC_REPRO_OK
```

与 A89 登记的报错逐字同（同核、同名、同 error string、首次缺失 = `__n1`，
因为新参一律插在 `__n0/__n1` 之前，陈旧发射先缺 `__n1`）。
W3-p（capstan 接线）窗正是这类多核签名+发射面成批迁移的窗口；中间态存在
签名已改/发射未改的瞬时态即 53F，发射补齐后即恢复正常——"两版语义逐字同
仅布局差"的 A/B 对是发射面修完之后的对照，布局归因系错接。

## 5. 门与状态

- quadrants wheel: dev79+g640d4a78f（master 1e9e630 同源），本窗**零改动**，
  不重烤（无 fix 可烤; A29 全量重编前提不成立）。
- `pytest tests/python/test_return.py`: **51/51 PASS**（当前轮子红线门）。
- mujoqo constraint_test（align42, QD_OFFLINE_CACHE=0）: 9F/164P/2S（当日基线，留档）。
- mujoqo 双锚全量重跑: 不适用（无新轮子; 纪律条款以"编译器改动"为前提）。

## 6. 建议（登记面，非本窗动作）

1. A89 结案改写: 根因 = 签名迁移期发射调用未同步（mujoqo 侧流程面），
   编译器侧无缺陷; fuse_args 报错信息工作正常（点名首个缺失参数 =
   迁移场景下最需要的诊断）。
2. flex_test flaky 家族（同文件失败集 11F↔15F↔52F 漂移，efc_J 值错位）
   单独立账排查（CPU efc 行认领/插值壳路径的负载相关竞态; M13 行序纪律覆盖面复核）。
3. 多核签名迁移的操作纪律: 批量改签名与发射调用必须同 commit 落地
   （现有"批量改写全 parse 过再统一写"纪律的发射面扩展）。

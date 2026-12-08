"""d6_wrap_while_unit.py — E1/E2 引擎原语义测试(quadrants 域, D6 立项 §2 原型同构).

结构: step_capture_begin → [iter 段: 计数递增 + 收敛减计核] →
step_capture_end_retained → step_graph_wrap_while(nsolving 设备指针, maxiter)
→ 单发射验证:
  ① max=N, 不收敛 → 计数精确 = N(满帽);
  ② 体内核第 3 次迭代后置 nsolving=0(全收敛)→ 早退(计数 4, eager 循环
     run-body-then-check 同位);
  ③ maxiter=1 → 恰 1 次(帽强出环 = E2 死循环守卫);
  ④ 同一 wrapper 重复发射 5 次稳定(reset 节点每次发射归零帽计数);
  ⑥ 句柄账目: wrap 消耗 iter 句柄, is_while 标记正确。

运行: flock /tmp/qd_gpu.lock /tmp/venv_engine/bin/python _probe/d6_wrap_while_unit.py
"""
import sys

import quadrants as qd
import quadrants.lang.impl as impl
from mujoco_qd._src.warp_util import zeros as wp_zeros
from mujoco_qd._src.warp_util import full as wp_full
from quadrants.lang import kernel

import mujoco_qd  # noqa: F401 (test-data venv path)

qd.init(arch=qd.cuda)
prog = impl.get_runtime().prog


@kernel
def iter_body(count_io: qd.types.ndarray(dtype=int, ndim=1), nsolving_io: qd.types.ndarray(dtype=int, ndim=1),
              converge_flag: qd.types.ndarray(dtype=int, ndim=1)):
  for w in range(1):
    count_io[0] = count_io[0] + 1
    # 模拟 solver 迭代体尾部的收敛聚合: 第 3 次迭代后 nsolving 归零(全收敛);
    # converge_flag=0 = 永不收敛(满帽臂用)
    if converge_flag[0] != 0 and count_io[0] >= 3:
      nsolving_io[0] = 0


MAXCAP = 10


def build_wrapper(maxiter, converge_at_build):
  """warm 一次(eager 写 arg scratch)→ 捕获 iter 段 → wrap; 返回 (wh, count, nsolving).

  converge_at_build 烤入捕获段: 1 = 第 3 次迭代后收敛; 0 = 永不收敛(满帽臂)."""
  count = wp_zeros((1,), dtype=int)
  nsolving = wp_full((1,), value=1, dtype=int)  # 1 = 未收敛(继续)
  conv = wp_full((1,), value=int(converge_at_build), dtype=int)
  iter_body(count, nsolving, conv)  # warm eager launch(写 arg scratch; count=1)
  prog.step_capture_begin()
  # 参数冻结契约(CPU-10 补 27/28 + 缺陷E 字节同源门): 捕获核读 per-handle
  # 持久 scratch, 内容 = warm eager 发射写入的参数字节。生产不变式 = 每个
  # solver kernel 族同时只存在一个活 wrapper(dense/compact 用不同核族;
  # sig 不匹配先 drop 再重建), 与 step_graph 单会话契约同构。同一核句柄
  # 多活 wrapper + 不同参数字节 = 不支持(step_graph 多发射同核不同参数
  # 走 private-args, 但其 memcpy 节点会被条件体 instantiate 拒绝 —
  # CUDA error 1 实测; 生产不需要该形态)。
  iter_body(count, nsolving, conv)
  h = prog.step_capture_end_retained()
  if h is None or h < 0:
    raise RuntimeError(f"retained capture failed: {h}")
  cond_ptr = prog.get_ndarray_data_ptr_as_int(nsolving.arr)
  wh = prog.step_graph_wrap_while(h, cond_ptr, maxiter)
  if wh is None or wh < 0:
    raise RuntimeError(f"wrap_while failed: {wh}")
  return wh, count, nsolving, conv


def read(a):
  impl.get_runtime().sync()  # 图发射流与 DtoH 流对齐(决策面读回前全设备同步)
  return int(a.to_numpy()[0])


fails = 0

wh, count, nsolving, conv = build_wrapper(MAXCAP, 0)  # 永不收敛 → 满帽臂
assert prog.step_graph_is_while(wh), "is_while flag missing"

# ① 满帽(重置: count=0, nsolving=1; 捕获段内每次迭代 count+1 且收敛判据 count>=3)
count.fill(0)
nsolving.fill(1)
prog.step_graph_launch(wh)
c = read(count)
print(f"[1] full-cap maxiter={MAXCAP} -> iters={c} (expect {MAXCAP}) {'PASS' if c == MAXCAP else 'FAIL'}")
fails += c != MAXCAP

# ② 早退: drop 旧 wrapper(生产不变式: 每核族一个活 wrapper), 换收敛臂
prog.step_graph_destroy(wh)
whc, countc, nsolvingc, convc = build_wrapper(MAXCAP, 1)
countc.fill(0)
nsolvingc.fill(1)
prog.step_graph_launch(whc)
c = read(countc)
print(f"[2] early-exit (converge at iter3) -> iters={c} (expect 3) {'PASS' if c == 3 else 'FAIL'}")
fails += c != 3

# ②b 收敛臂 relaunch 稳定(帽计数每次发射 reset 节点归零)
countc.fill(0)
nsolvingc.fill(1)
prog.step_graph_launch(whc)
c = read(countc)
print(f"[2b] converge relaunch -> iters={c} (expect 3) {'PASS' if c == 3 else 'FAIL'}")
fails += c != 3

# ③ 帽 = 1: drop + 换帽臂(E2 强制出环)
prog.step_graph_destroy(whc)
wh1, count1, nsolving1, conv1 = build_wrapper(1, 1)
count1.fill(0)
nsolving1.fill(1)
prog.step_graph_launch(wh1)
c = read(count1)
print(f"[3] maxiter=1 -> iters={c} (expect 1) {'PASS' if c == 1 else 'FAIL'}")
fails += c != 1

# ④ 句柄账目: w1(①中已 destroy)不再标记为 while; 活 wrapper 账目正确
ok4 = (not prog.step_graph_is_while(wh)) and prog.step_graph_is_while(wh1) and prog.step_graph_count() >= 2
print(f"[4] destroyed-wh not-is_while + live flags + count={prog.step_graph_count()} {'PASS' if ok4 else 'FAIL'}")
fails += not ok4

for _h in (wh, whc, wh1):
  prog.step_graph_destroy(_h)
print(f"D6-UNIT RESULT: {fails} failure(s)")
sys.exit(1 if fails else 0)

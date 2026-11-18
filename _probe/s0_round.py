# T1 验收探针(= /tmp/bptt_multi_probe.py 去 monkey-patch 版).
# 唯一差异: make_fixture 内不再 monkey-patch mark_grad_data —— 走被测源树
# (/Users/mini0/Code/mujoqo @ fix/mark-grad-data-restore)的原生路径, 验证源码修复.
# 原探针 docstring: BPTT 多世界扩展探针(基于 _probe/autodiff_research/chained_arm.py 的 S3 契约模式).
"""BPTT 多世界扩展探针(基于 _probe/autodiff_research/chained_arm.py 的 S3 契约模式).

数学: 每步独立 Tape + 上游梯度线性化种子, dL/dqvel_in(t) = dot(g_{t+1}, qvel_out_t);
ctrl.grad 跨步求和. 多世界: worlds 初始状态由 put_data 从同一 mjd 复制(逐位相同),
动力学无交互, 故 batched grad[w] 应与单世界 grad 一致(链式对 world 线性).

用法:
  python /tmp/bptt_multi_probe.py --xml pendula --T 3 --nworld 1 --reps 3 --fd
  python /tmp/bptt_multi_probe.py --xml pendula --T 3 --nworld 8 --check-batched
输出: JSON 单行(前缀 RESULT: ) + 人类可读行.
"""
import os, sys, time, json, argparse, resource, hashlib

sys.path.insert(0, "/Users/mini0/Code/mujoqo")
os.environ["QD_WS_REUSE"] = "1"
# S0 flush-wt repro arm: arch 由驱动 env 指定(metal=损坏复现臂, cpu=对照臂)
PROBE_ARCH = os.environ.get("QD_PROBE_ARCH", "metal")

parser = argparse.ArgumentParser()
parser.add_argument("--xml", default="pendula", choices=["pendula", "humanoid"])
parser.add_argument("--T", type=int, default=3)
parser.add_argument("--nworld", type=int, default=1)
parser.add_argument("--reps", type=int, default=3)
parser.add_argument("--fd", action="store_true", help="轨迹级 FD 对照(仅 nworld=1)")
parser.add_argument("--check-batched", action="store_true",
                    help="batched grad[w] vs 单世界参照 rel(同进程跑 nworld=1 参照)")
parser.add_argument("--arm", default="0.02")
parser.add_argument("--fwd-steps", type=int, default=30, help="纯前向计时步数")
parser.add_argument("--mqd", default="head", choices=["iftwt", "head"],
                    help="mujoco_qd 源树: iftwt=/tmp/iftwt2(881197f, 验收基线) / head=/Users/mini0/Code/mujoqo(HEAD, 需 monkey-patch)")
parser.add_argument("--limit", action="store_true", help="保留 joint limit(默认禁 limit = 文档验收协议)")
parser.add_argument("--perturb-worlds", action="store_true",
                    help="fixture 后给各世界写入互异状态(ctrl/qvel 按 worldid 缩放), 做真实独立世界验证")
args = parser.parse_args()

MQD_ROOT = "/tmp/iftwt2" if args.mqd == "iftwt" else "/Users/mini0/Code/mujoqo"
if MQD_ROOT not in sys.path:
  sys.path.insert(0, MQD_ROOT)
os.environ["QD_WS_REUSE"] = "1"

import numpy as np
import quadrants as qd
import mujoco_qd as mjw
from mujoco_qd import test_data
from mujoco_qd._src import warp_util

qd.init(arch=qd.metal if PROBE_ARCH == "metal" else qd.cpu,
       cfg_optimization=False, advanced_optimization=False, opt_level=0,
       ad_stack_experimental_enabled=True, ad_stack_size=256, num_compile_threads=1)

XML = {
  "pendula": f"{MQD_ROOT}/mujoco_qd/test_data/pendula.xml",
  "humanoid": f"{MQD_ROOT}/mujoco_qd/test_data/humanoid/humanoid.xml",
}[args.xml]
xml_src = open(XML).read().replace('armature="0.02"', f'armature="{args.arm}"')
NW = args.nworld   # batched kernel 编译期捕获(世界循环上界)
NW1 = 1            # 单世界参照 kernel 编译期捕获
T = args.T
FLAGS = "contact | warmstart | sensor" + ("" if args.limit else " | limit")


def log(msg):
  print(msg, flush=True)


def rss_gb():
  return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9  # macOS: bytes


def make_fixture(nworld):
  with warp_util.ad_alloc():
    mjm, mjd, m, d = test_data.fixture(xml=xml_src, qvel_noise=0.01, ctrl_noise=0.1,
                                       overrides=[f"opt.disableflags = {FLAGS}",
                                                  "opt.iterations = 100"],
                                       nworld=nworld)
  return mjm, mjd, m, d


t0 = time.time()
mjm, mjd, m, d = make_fixture(NW)
nv, nu, nq, na = m.nv, m.nu, m.nq, m.na
log(f"[setup] nworld={NW} nv={nv} nu={nu} nq={nq} na={na} fixture={time.time()-t0:.1f}s rss={rss_gb():.2f}GB")

L = qd.field(dtype=qd.f32, shape=(), needs_grad=True)
gseed = qd.ndarray(dtype=qd.f32, shape=(NW, nv))
tgtd = qd.ndarray(dtype=qd.f32, shape=(NW, nv))   # 逐世界目标: (qvel_0^w + 0.05)


@qd.kernel
def loss_terminal(qvel: qd.types.ndarray(dtype=qd.f32, ndim=2), t: qd.types.ndarray(dtype=qd.f32, ndim=2),
                  L: qd.types.template()):
  for w in range(NW):
    for i in range(nv):
      diff = qvel[w, i] - t[w, i]
      L[None] += 0.5 * diff * diff


@qd.kernel
def loss_seed(qvel: qd.types.ndarray(dtype=qd.f32, ndim=2), g: qd.types.ndarray(dtype=qd.f32, ndim=2),
              qpos: qd.types.ndarray(dtype=qd.f32, ndim=2), gp: qd.types.ndarray(dtype=qd.f32, ndim=2),
              L: qd.types.template()):
  for w in range(NW):
    for i in range(nv):
      L[None] += qvel[w, i] * g[w, i]
    for i in range(nq):
      L[None] += qpos[w, i] * gp[w, i]


# ---- 单世界参照 kernels(NW1=1; 与 batched kernel 数学逐位一致, 仅 world 上界不同) ----
L1 = qd.field(dtype=qd.f32, shape=(), needs_grad=True)
gseed1 = qd.ndarray(dtype=qd.f32, shape=(1, nv))
tgtd1_g = qd.ndarray(dtype=qd.f32, shape=(1, nv))


@qd.kernel
def loss_terminal1(qvel: qd.types.ndarray(dtype=qd.f32, ndim=2), t: qd.types.ndarray(dtype=qd.f32, ndim=2),
                   L: qd.types.template()):
  for w in range(NW1):
    for i in range(nv):
      diff = qvel[w, i] - t[w, i]
      L[None] += 0.5 * diff * diff


@qd.kernel
def loss_seed1(qvel: qd.types.ndarray(dtype=qd.f32, ndim=2), g: qd.types.ndarray(dtype=qd.f32, ndim=2),
               qpos: qd.types.ndarray(dtype=qd.f32, ndim=2), gp: qd.types.ndarray(dtype=qd.f32, ndim=2),
               L: qd.types.template()):
  for w in range(NW1):
    for i in range(nv):
      L[None] += qvel[w, i] * g[w, i]
    for i in range(nq):
      L[None] += qpos[w, i] * gp[w, i]


def state_of(d):
  """(nworld, ·) 快照"""
  return {"qpos": d.qpos.to_numpy().copy(), "qvel": d.qvel.to_numpy().copy(),
          "ctrl": d.ctrl.to_numpy().copy()}


def reset(d, s):
  d.qpos.from_numpy(s["qpos"])
  d.qvel.from_numpy(s["qvel"])
  d.ctrl.from_numpy(s["ctrl"])


def rollout_with_snapshots(m, d, T):
  """前向 T 步, 返回快照列表(含末态)与耗时(含快照 host 拷贝)."""
  snaps = []
  t0 = time.perf_counter()
  for _ in range(T):
    snaps.append(state_of(d))
    mjw.step(m, d)
  snaps.append(state_of(d))
  qd.sync()
  return snaps, time.perf_counter() - t0


def chained_bptt(m, d, snaps, T, kernel_term, kernel_seed, Lf, gs_arr, tgt_arr, nv_, nq_):
  """S3 契约模式 chained BPTT. 返回 (total_ctrl (nworld,nu), adj_total_s, per_step_ms list)."""
  qvel_T = d.qvel.to_numpy().astype(np.float64)
  g_upstream = (qvel_T - (snaps[0]["qvel"] + 0.05)).astype(np.float32)
  g_pos_seed = np.zeros((d.qpos.to_numpy().shape[0], nq_), dtype=np.float32)
  nworld = d.qpos.to_numpy().shape[0]
  total_ctrl = np.zeros((nworld, nu))
  per_step_ms = []
  adj_total = 0.0
  for t in range(T - 1, -1, -1):
    d.qpos.from_numpy(snaps[t]["qpos"])
    d.qvel.from_numpy(snaps[t]["qvel"])
    d.ctrl.from_numpy(snaps[t]["ctrl"])
    qd.ad.clear_all_gradients()
    gs_arr.from_numpy(g_upstream.astype(np.float32))
    gp_arr = qd.ndarray(dtype=qd.f32, shape=(nworld, nq_), needs_grad=True)
    gp_arr.from_numpy(g_pos_seed)
    Lf.fill(0.0)
    tc = time.perf_counter()
    with qd.ad.Tape(loss=Lf):
      mjw.step(m, d)
      if t == T - 1:
        kernel_term(d.qvel, tgt_arr, Lf)
      else:
        kernel_seed(d.qvel, gs_arr, d.qpos, gp_arr, Lf)
    qd.sync()
    dt = time.perf_counter() - tc
    per_step_ms.append(dt * 1e3)
    adj_total += dt
    g_upstream = d.qvel.grad.to_numpy().astype(np.float64)
    g_pos_seed = d.qpos.grad.to_numpy().astype(np.float32)
    total_ctrl += d.ctrl.grad.to_numpy().astype(np.float64)
  return total_ctrl, adj_total, per_step_ms


def pure_fwd_ms(m, d, nsteps):
  """纯 mjw.step 计时(warmup 10 步 + sync), 返回 ms/step."""
  for _ in range(10):
    mjw.step(m, d)
  qd.sync()
  t0 = time.perf_counter()
  for _ in range(nsteps):
    mjw.step(m, d)
  qd.sync()
  return (time.perf_counter() - t0) / nsteps * 1e3


# ---- 首步(触发编译) ----
tc0 = time.perf_counter()
mjw.step(m, d)
qd.sync()
log(f"[setup] first-step compile(incl.) = {time.perf_counter()-tc0:.1f}s")

S0 = state_of(d)
if NW > 1:
  identical = all(np.allclose(S0[k][0], S0[k][w], rtol=0, atol=1e-6) for k in S0 for w in range(NW))
  log(f"[setup] worlds identical init = {identical}")
  if args.perturb_worlds:
    # 各世界互异状态: ctrl[w] = ctrl[0]*(1+0.1w), qvel[w] = qvel[0]*(1+0.05w)
    qv, ct, qp = S0["qvel"].copy(), S0["ctrl"].copy(), S0["qpos"].copy()
    for w in range(NW):
      ct[w] = ct[0] * (1.0 + 0.1 * w)
      qv[w] = qv[0] * (1.0 + 0.05 * w)
    d.qpos.from_numpy(qp); d.qvel.from_numpy(qv); d.ctrl.from_numpy(ct)
    S0 = state_of(d)
    identical = all(np.allclose(S0[k][0], S0[k][w], rtol=0, atol=1e-6) for k in S0 for w in range(NW))
    log(f"[setup] perturb-worlds applied; identical(now, expect False) = {identical}")

# ---- 纯前向计时(reps 均值) ----
fwd_reps = [pure_fwd_ms(m, d, args.fwd_steps) for _ in range(args.reps)]
fwd_ms = float(np.mean(fwd_reps))
log(f"[fwd] ms/step reps={[f'{x:.3f}' for x in fwd_reps]} mean={fwd_ms:.3f}")

# ---- chained BPTT(reps 次, 取 adj 均值) ----
reset(d, S0)
SNAPS, roll_dt = rollout_with_snapshots(m, d, T)
tgtd.from_numpy((S0["qvel"] + 0.05).astype(np.float32))
adj_ms_reps, grad_last = [], None
grad_per_rep = []   # S0: 逐 rep 梯度锚(=确定性不变量; 败轮梯度变值检测)
for r in range(args.reps):
  reset(d, S0)
  SNAPS, _ = rollout_with_snapshots(m, d, T)
  total_ctrl, adj_total, per_ms = chained_bptt(m, d, SNAPS, T, loss_terminal, loss_seed, L, gseed, tgtd, nv, nq)
  adj_ms_reps.append(adj_total / T * 1e3)
  grad_last = total_ctrl
  grad_per_rep.append(grad_last.tolist())
  log(f"[bptt rep{r}] adj_total={adj_total*1e3:.1f}ms per-step-ms={[f'{x:.1f}' for x in per_ms]}")
adj_ms = float(np.mean(adj_ms_reps))
adj_ms_steady = float(np.mean(adj_ms_reps[1:])) if len(adj_ms_reps) > 1 else adj_ms
log(f"[bptt] adj ms/step mean={adj_ms:.3f} steady(excl rep0 compile)={adj_ms_steady:.3f} (T={T}) "
    f"ratio adj/fwd steady={adj_ms_steady/fwd_ms:.2f}")
log(f"[rollout] fwd+snapshots {roll_dt/T*1e3:.3f} ms/step")
log(f"[rss] maxrss={rss_gb():.2f}GB")

result = {"xml": args.xml, "T": T, "nworld": NW, "nv": nv, "nu": nu, "na": na,
          "mqd": args.mqd, "flags": FLAGS, "arm": args.arm, "probe_arch": PROBE_ARCH,
          "fwd_ms": fwd_ms, "adj_ms": adj_ms, "adj_ms_steady": adj_ms_steady,
          "ratio_steady": adj_ms_steady / fwd_ms,
          "roll_snap_ms": roll_dt / T * 1e3,
          "grad_last": grad_last.tolist(),
          "grad_reps_equal": all(np.array_equal(np.asarray(grad_per_rep[0]), np.asarray(g)) for g in grad_per_rep[1:]),
          "grad_rep0_sha": hashlib.sha256(np.asarray(grad_per_rep[0], dtype=np.float32).tobytes()).hexdigest()[:16]}

# S0 败轮判定: reps>1 时 grad 逐 rep 比较。calibration(flush=0 安全模型): 原子浮点噪声带
# normed ~5e-7..1e-6; 判坏门 = normed > 1e-4(GRAD_BAD) 远超噪声带才算损坏。
import numpy as _np
grad_bad = False
if args.reps > 1:
  arrs = [_np.asarray(g, dtype=_np.float64) for g in grad_per_rep]
  denom = max(float(_np.max(_np.abs(arrs[0]))), 1e-30)
  for r in range(1, len(arrs)):
    d = float(_np.max(_np.abs(arrs[r] - arrs[0])))
    nm = d / denom
    print(f"GRADDIFF rep{r} vs rep0: maxabs={d:.3e} maxnormed={nm:.3e}", flush=True)
    if nm > 1e-4:
      grad_bad = True
if grad_bad:
  print("VERDICT: GRAD_BAD across reps (normed>1e-4)", flush=True)
else:
  print("VERDICT: OK", flush=True)

# ---- FD 对照(nworld=1, T<=3) ----
if args.fd and NW == 1 and T <= 3:
  def rollout_L(ctrl_v):
    reset(d, S0)
    d.ctrl.from_numpy(ctrl_v[None, :].astype(np.float32))
    for _ in range(T):
      mjw.step(m, d)
    qe = d.qvel.to_numpy()[0].astype(np.float64)
    return 0.5 * np.sum((qe - (S0["qvel"] + 0.05)) ** 2)

  c0 = S0["ctrl"][0].astype(np.float64)
  g_ref = np.zeros(nu)
  tfd0 = time.perf_counter()
  for i in range(nu):
    cp = c0.copy(); cp[i] += 1e-3
    cm = c0.copy(); cm[i] -= 1e-3
    g_ref[i] = (rollout_L(cp) - rollout_L(cm)) / 2e-3
  fd_dt = time.perf_counter() - tfd0
  ad_grad = grad_last[0]
  rel = float(np.max(np.abs(ad_grad - g_ref)) / max(np.max(np.abs(g_ref)), 1e-30))
  log(f"[fd] rel={rel:.3e} fd_time={fd_dt:.1f}s grad[:4]={np.array2string(ad_grad[:4], precision=4)} "
      f"g_ref[:4]={np.array2string(g_ref[:4], precision=4)}")
  result["fd_rel"] = rel
  result["fd_pass"] = bool(rel < 1e-2)

# ---- batched vs 单世界参照 ----
if args.check_batched:
  t0 = time.time()
  mjm1, mjd1, m1, d1 = make_fixture(1)
  assert (m1.nv, m1.nu, m1.nq) == (nv, nu, nq), "single-world fixture dims mismatch"
  mjw.step(m1, d1); qd.sync()
  S0_1 = state_of(d1)
  batched = np.asarray(grad_last)            # (NW, nu)
  if args.perturb_worlds:
    # 真实独立世界: 参照 = 逐世界单世界 BPTT(世界 w 的初始态)
    S0_b = S0  # batched 各世界入口态(注意: BPTT 用 SNAPS[t], 其入口态即 S0 的演化;
               # 这里以各世界 SNAPS[0] 为参照入口)
    per_world_rel = []
    for w in range(NW):
      Sw = {"qpos": SNAPS[0]["qpos"][w:w+1].copy(), "qvel": SNAPS[0]["qvel"][w:w+1].copy(),
            "ctrl": SNAPS[0]["ctrl"][w:w+1].copy()}
      reset(d1, Sw)
      SNAPS1, _ = rollout_with_snapshots(m1, d1, T)
      tgtd1_g.from_numpy((Sw["qvel"] + 0.05).astype(np.float32))
      single_w, _, _ = chained_bptt(m1, d1, SNAPS1, T, loss_terminal1, loss_seed1, L1, gseed1, tgtd1_g, nv, nq)
      rw = float(np.max(np.abs(batched[w] - single_w[0])) / max(float(np.max(np.abs(single_w[0]))), 1e-30))
      per_world_rel.append(rw)
      log(f"[check-batched] world{w}: rel={rw:.3e} grad[:3]={np.array2string(batched[w][:3], precision=4)} "
          f"single[:3]={np.array2string(single_w[0][:3], precision=4)}")
    rel = max(per_world_rel)
  else:
    same = all(np.array_equal(S0_1[k][0], S0[k][0]) for k in S0)
    log(f"[check] single-world fixture state == batched world0: {same}")
    reset(d1, S0_1)
    SNAPS1, _ = rollout_with_snapshots(m1, d1, T)
    tgtd1_g.from_numpy((S0_1["qvel"] + 0.05).astype(np.float32))
    single, _, _ = chained_bptt(m1, d1, SNAPS1, T, loss_terminal1, loss_seed1, L1, gseed1, tgtd1_g, nv, nq)
    single = single[0]
    denom = max(float(np.max(np.abs(single))), 1e-30)
    rel = float(np.max(np.abs(batched - single[None, :])) / denom)
    per_world_rel = [float(np.max(np.abs(batched[w] - single)) / denom) for w in range(NW)]
  log(f"[check-batched] rel(max over {NW} worlds)={rel:.3e} "
      f"max_world_rel={max(per_world_rel):.3e} time={time.time()-t0:.1f}s")
  result["batched_rel"] = rel
  result["batched_pass"] = bool(rel < 1e-2)
  result["batched_max_world_rel"] = max(per_world_rel)

log(f"[rss] maxrss={rss_gb():.2f}GB")
print("RESULT: " + json.dumps(result), flush=True)

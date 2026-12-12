#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""§165d rod 线性能三方对比: MuJoCo C 4.1.0 / upstream mujoco_warp 4.1.0-25 / qd(feat/flex-rod).

隔离模型: 每个 (arm, scene, nworld) 组合在独立 subprocess 中运行 (worker 模式),
任一臂 segfault/超时不连累其他臂; worker stdout 打 RESULT_JSON 行, stderr 全量
落盘 _probe/rod_perf_logs/ 供失败归因。每 worker 独立进程同时规避了 mjwarp/qd
同进程重复 put_model 的内存累积问题。

用法:
  # 单臂 (调试):
  python bench_rod_perf.py worker --arm qd_cpu --scene rod --nworld 1
  # 全量:
  python bench_rod_perf.py driver            # CPU 先, GPU 后
  python bench_rod_perf.py driver --cpu-only
  python bench_rod_perf.py driver --gpu-only

臂定义:
  c            MuJoCo C 4.1.0 (mj_step), 单世界; 64w 档为 C_1w x64 参考线(非实测)
  mjwarp_cpu   upstream mujoco_warp 4.1.0-25, warp arch=cpu (WARP_CPU_THREADS=全核)
  qd_cpu       mujoco_qd (quadrants arch=cpu)
  qd_cuda      mujoco_qd (quadrants arch=cuda), GPU 锁 flock 包裹, 20 分钟编译上限
  mjwarp_cuda  upstream mujoco_warp, warp arch=cuda, GPU 锁 flock 包裹
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/tmp/mjqd_cudafix")
PROBE = REPO / "_probe"
ROD_SCENES_DIR = PROBE / "rod_scenes"
UPSTREAM_MJWARP = "/home/qwe/src/test_mj/repos/mujoqo/_ref/mujoco_warp"
LOGDIR = PROBE / "rod_perf_logs"
RESULT_JSON = PROBE / "rod_perf_results.json"
GPU_LOCK = "/tmp/qd_gpu.lock"

WARMUP = 200
NSTEPS = 1000
REPEAT = 3

# 超时: qd CUDA 按 20 分钟编译上限硬截 (§165d 协议)
TIMEOUT_S = {
  "c": 180,
  "mjwarp_cpu": 600,
  "qd_cpu": 900,
  "qd_cuda": 1200,
  "mjwarp_cuda": 1200,
}

SCENE_NAMES = ["rod", "rod_articulated", "rod_curved", "rod_twist", "box_contact_dense"]
GPU_SCENE_NAMES = ["rod", "box_contact_dense"]

# box_contact_dense: box 杆 x plane/sphere/capsule/box 接触场景。内联自 upstream
# mujoco_warp flex_test.test_rod_box_collision_and_lever_arm_parity 场景
# (DISCRETE + Newton; 两条 box 截面 DER 杆 + 一条圆截面 cable, 静态四原语几何)。
BOX_CONTACT_DENSE_XML = """
<mujoco>
  <option integrator="discrete" solver="Newton"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1"/>
    <geom name="sph" size="0.025" pos="0.075 0.032 0.06"/>
    <geom name="cap" type="capsule" size="0.015 0.04" pos="0.175 -0.028 0.06" euler="25 10 0"/>
    <geom name="blk" type="box" size="0.02 0.02 0.02" pos="0.275 0.031 0.06" euler="10 20 15"/>

    <flexcomp name="strip" type="grid" count="6 1 1" spacing="0.07 0.07 0.07" pos="0 0 0.016"
              radius="0.005" dim="1" mass="0.12">
      <pin id="0"/>
      <edge equality="true" solref="0.005 1"/>
      <contact selfcollide="none"/>
      <elasticity young="2e6" damping="0.02" section="box" sectionsize="0.018 0.008"/>
    </flexcomp>

    <flexcomp name="strip2" type="grid" count="4 1 1" spacing="0.06 0.06 0.06" pos="0.14 -0.08 0.03"
              euler="0 0 90" radius="0.005" dim="1" mass="0.08">
      <pin id="0"/>
      <edge equality="true" solref="0.005 1"/>
      <contact selfcollide="none"/>
      <elasticity young="2e6" damping="0.02" section="box" sectionsize="0.015 0.008"/>
    </flexcomp>

    <flexcomp name="cable" type="grid" count="4 1 1" spacing="0.06 0.06 0.06" pos="0.22 -0.08 0.026"
              euler="0 0 90" radius="0.012" dim="1" mass="0.06">
      <pin id="0"/>
      <edge equality="true" solref="0.005 1"/>
      <contact selfcollide="none"/>
      <elasticity young="1e6" damping="0.01"/>
    </flexcomp>
  </worldbody>
</mujoco>
"""


def load_scenes() -> dict[str, str]:
  sys.path.insert(0, str(ROD_SCENES_DIR))
  import rod  # noqa: PLC0415  (rod_scenes/rod.py, SCENES 4 个 rod 场景)

  scenes = dict(rod.SCENES)
  scenes["box_contact_dense"] = BOX_CONTACT_DENSE_XML
  return scenes


# ---------------------------------------------------------------------------
# worker: 单 (arm, scene, nworld) 进程内计时
# ---------------------------------------------------------------------------

def _timed_loop(step_fn, sync_fn, warmup: int, steps: int, repeat: int) -> tuple[list[float], float]:
  """返回 (每次 timed 段耗时[s], warmup+JIT/setup 耗时[s])。"""
  t0 = time.perf_counter()
  for _ in range(warmup):
    step_fn()
  sync_fn()
  setup_s = time.perf_counter() - t0

  runs = []
  for _ in range(repeat):
    sync_fn()
    t0 = time.perf_counter()
    for _ in range(steps):
      step_fn()
    sync_fn()
    runs.append(time.perf_counter() - t0)
  return runs, setup_s


def bench_c(xml: str, nworld: int, warmup: int, steps: int, repeat: int) -> dict:
  if nworld != 1:
    raise SystemExit("C 臂为单世界引擎: 只测 nworld=1 (64w 档用 C_1w x64 参考线, 非实测)")
  import mujoco

  mjm = mujoco.MjModel.from_xml_string(xml)
  mjd = mujoco.MjData(mjm)
  runs, setup_s = _timed_loop(
    lambda: mujoco.mj_step(mjm, mjd), lambda: None, warmup, steps, repeat
  )
  return {
    "runs_s": runs, "setup_s": setup_s,
    "sanity": {"nv": mjm.nv, "ncon_last_step": int(mjd.ncon), "nflex": mjm.nflex},
  }


def bench_mjwarp(xml: str, nworld: int, warmup: int, steps: int, repeat: int, device: str) -> dict:
  # 注意: 需在 import warp 之前设置线程环境; upstream mujoco_warp 走只读源码树导入
  if str(UPSTREAM_MJWARP) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_MJWARP))
  import mujoco
  import warp as wp

  wp.set_device(device)
  dev = wp.get_device()
  if device == "cpu" and not dev.is_cpu:
    raise SystemExit(f"warp 当前设备非 CPU: {dev}")
  if device == "cuda" and not dev.is_cuda:
    raise SystemExit(f"warp CUDA 设备不可用: 当前={dev}, cuda 可见性={wp.is_cuda_available()}")
  import mujoco_warp as mjwarp

  mjm = mujoco.MjModel.from_xml_string(xml)
  mw = mjwarp.put_model(mjm)
  d = mjwarp.make_data(mjm, nworld=nworld)
  nacon = None
  try:
    nacon = int(d.nacon.numpy())
  except Exception:
    pass
  runs, setup_s = _timed_loop(
    lambda: mjwarp.step(mw, d), wp.synchronize, warmup, steps, repeat
  )
  return {
    "runs_s": runs, "setup_s": setup_s,
    "sanity": {"nv": mjm.nv, "nflex": mjm.nflex, "nacon_after_warmup": nacon,
               "warp_device": str(dev)},
  }


def bench_qd(xml: str, nworld: int, warmup: int, steps: int, repeat: int, arch: str) -> dict:
  import quadrants as qd

  qd.init(arch=qd.cuda if arch == "cuda" else qd.cpu)
  sys.path.insert(0, str(REPO))
  import mujoco
  import mujoco_qd as mjw

  mjm = mujoco.MjModel.from_xml_string(xml)
  mjd = mujoco.MjData(mjm)
  m = mjw.put_model(mjm)
  d = mjw.put_data(mjm, mjd, nworld=nworld)
  nacon = None
  try:
    nacon = int(d.nacon.numpy())
  except Exception:
    pass
  runs, setup_s = _timed_loop(lambda: mjw.step(m, d), qd.sync, warmup, steps, repeat)
  return {
    "runs_s": runs, "setup_s": setup_s,
    "sanity": {"nv": mjm.nv, "nflex": mjm.nflex, "nacon_after_warmup": nacon},
  }


def run_worker(args) -> int:
  t_start = time.perf_counter()
  arm = args.arm
  # warp CPU 线程环境: 全核 (i9-14900K = 32 逻辑核); 必须在 import warp 前设置
  if arm in ("mjwarp_cpu",):
    os.environ["WARP_CPU_THREADS"] = str(os.cpu_count())

  scenes = load_scenes()
  xml = scenes[args.scene]
  nworld = args.nworld

  if arm == "c":
    res = bench_c(xml, nworld, args.warmup, args.steps, args.repeat)
    engine = f"mujoco-C {__import__('mujoco').__version__}"
  elif arm == "mjwarp_cpu":
    res = bench_mjwarp(xml, nworld, args.warmup, args.steps, args.repeat, device="cpu")
    import mujoco_warp
    engine = f"mujoco_warp {mujoco_warp.__version__} (warp-cpu)"
  elif arm == "mjwarp_cuda":
    res = bench_mjwarp(xml, nworld, args.warmup, args.steps, args.repeat, device="cuda")
    import mujoco_warp
    engine = f"mujoco_warp {mujoco_warp.__version__} (warp-cuda)"
  elif arm == "qd_cpu":
    res = bench_qd(xml, nworld, args.warmup, args.steps, args.repeat, arch="cpu")
    import quadrants
    engine = f"mujoco_qd feat/flex-rod (quadrants {quadrants.__version__} cpu)"
  elif arm == "qd_cuda":
    res = bench_qd(xml, nworld, args.warmup, args.steps, args.repeat, arch="cuda")
    import quadrants
    engine = f"mujoco_qd feat/flex-rod (quadrants {quadrants.__version__} cuda)"
  else:
    raise SystemExit(f"unknown arm: {arm}")

  best = min(res["runs_s"])
  steps_per_s = args.steps / best
  world_steps_per_s = nworld * args.steps / best
  record = {
    "arm": arm,
    "scene": args.scene,
    "nworld": nworld,
    "warmup": args.warmup,
    "steps": args.steps,
    "repeat": args.repeat,
    "engine": engine,
    "best_s": best,
    "median_s": sorted(res["runs_s"])[len(res["runs_s"]) // 2],
    "steps_per_s_best": steps_per_s,
    "world_steps_per_s_best": world_steps_per_s,
    "total_wall_s": time.perf_counter() - t_start,
    **res,
  }
  print("RESULT_JSON " + json.dumps(record), flush=True)
  print(
    f"[{arm}/{args.scene}/nw={nworld}] best {steps_per_s:,.0f} steps/s "
    f"({world_steps_per_s:,.0f} world-steps/s), runs="
    + "/".join(f"{r * 1000:.1f}ms" for r in res["runs_s"]),
    flush=True,
  )
  return 0


# ---------------------------------------------------------------------------
# driver: subprocess 隔离跑全矩阵
# ---------------------------------------------------------------------------

def launch_worker(arm: str, scene: str, nworld: int, args) -> dict:
  LOGDIR.mkdir(parents=True, exist_ok=True)
  cmd = [sys.executable, str(Path(__file__).resolve()), "worker",
         "--arm", arm, "--scene", scene, "--nworld", str(nworld),
         "--warmup", str(args.warmup), "--steps", str(args.steps),
         "--repeat", str(args.repeat)]
  # GPU 臂用 flock 包裹, 避免与其他 GPU 使用者互踩
  if arm in ("qd_cuda", "mjwarp_cuda"):
    cmd = ["flock", "-w", "7200", GPU_LOCK] + cmd
  tag = f"{arm}_{scene}_w{nworld}"
  log_path = LOGDIR / f"{tag}.log"
  t0 = time.perf_counter()
  print(f">>> {tag}", flush=True)
  try:
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          timeout=TIMEOUT_S[arm], cwd=str(PROBE))
  except subprocess.TimeoutExpired as e:
    tail = (e.stderr or "")[-2000:] if isinstance(e.stderr, str) else ""
    log_path.write_text(f"TIMEOUT after {TIMEOUT_S[arm]}s\n\nSTDERR:\n{tail}\n")
    print(f"    TIMEOUT ({TIMEOUT_S[arm]}s) — log: {log_path}", flush=True)
    return {"arm": arm, "scene": scene, "nworld": nworld, "status": "timeout",
            "timeout_s": TIMEOUT_S[arm], "log": str(log_path)}
  rc = proc.returncode
  # stdout 尾部也落盘 (RESULT_JSON + 进度行), 便于事后审计
  log_path.write_text(
    f"cmd: {' '.join(cmd)}\nreturncode: {rc}\nwall: {time.perf_counter() - t0:.1f}s\n"
    f"\n--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}"
  )
  record = None
  for line in proc.stdout.splitlines():
    if line.startswith("RESULT_JSON "):
      record = json.loads(line[len("RESULT_JSON "):])
      break
  if rc == 0 and record is not None:
    print(f"    OK {record['steps_per_s_best']:,.0f} steps/s "
          f"({record['world_steps_per_s_best']:,.0f} world-steps/s) "
          f"[setup {record['setup_s']:.1f}s]", flush=True)
    return {"arm": arm, "scene": scene, "nworld": nworld, "status": "ok",
            "record": record, "log": str(log_path)}
  err_tail = proc.stderr.strip().splitlines()[-6:] if proc.stderr.strip() else ["<no stderr>"]
  print(f"    FAILED rc={rc} — log: {log_path}\n      " + "\n      ".join(err_tail), flush=True)
  return {"arm": arm, "scene": scene, "nworld": nworld, "status": f"failed(rc={rc})",
          "stderr_tail": "\n".join(err_tail), "log": str(log_path)}


def run_driver(args) -> int:
  results: list[dict] = []
  t0 = time.perf_counter()

  # 预算控制: qd CPU 每步 ~60-70ms, repeat=3 会把 CPU phase 推到 1 小时级。
  # 协议要求 200 warmup + 1000 timed, 未规定 repeat 数; qd 臂 repeat=1,
  # rod 稳定性由独立复跑 worker (rod_rerun) 佐证; C/mjwarp 便宜, repeat=3。
  arm_repeat = {"c": 3, "mjwarp_cpu": 3, "qd_cpu": 1, "qd_cuda": 1, "mjwarp_cuda": 1}

  def launch(arm, scene, nw, rep=None):
    args.repeat = arm_repeat[arm] if rep is None else rep
    r = launch_worker(arm, scene, nw, args)
    results.append(r)
    return r

  cpu_scenes = SCENE_NAMES if not args.scene else [args.scene]
  gpu_scenes = GPU_SCENE_NAMES if not args.scene else [args.scene]

  if not args.gpu_only:
    print("=== CPU phase ===", flush=True)
    # C 臂: 5 场景 x 2 遍 (交叉校验 <5%)
    for _rep in range(2):
      for scene in cpu_scenes:
        launch("c", scene, 1)
    # mjwarp_cpu / qd_cpu: 5 场景 x nw{1,64}; rod 场景额外独立复跑一遍
    for arm in ("mjwarp_cpu", "qd_cpu"):
      for scene in cpu_scenes:
        for nw in (1, 64):
          launch(arm, scene, nw)
      if not args.scene:
        for nw in (1, 64):
          launch(arm, "rod", nw)

  if not args.cpu_only:
    print("=== GPU phase (flock /tmp/qd_gpu.lock) ===", flush=True)
    for arm in ("mjwarp_cuda", "qd_cuda"):  # mjwarp CUDA 先行 (最快可得 GPU 数据点)
      rod_ok = True
      for scene in gpu_scenes:
        if not rod_ok:
          print(f"    [skip] {arm}/{scene}: {arm} rod 首点未成功, 同 kernel 集不再重试 (记录后跳过)",
                flush=True)
          continue
        for nw in (1, 64):
          r = launch(arm, scene, nw)
          if scene == "rod" and nw == 1 and r["status"] != "ok":
            rod_ok = False

  RESULT_JSON.write_text(json.dumps(
    {"meta": {"warmup": args.warmup, "steps": args.steps, "repeat": args.repeat,
              "wall_s": time.perf_counter() - t0,
              "python": sys.executable,
              "host": "RTX 3090 + i9-14900K (32 logical cores)"},
     "results": results}, indent=1))
  ok = sum(1 for r in results if r["status"] == "ok")
  print(f"\ndone: {ok}/{len(results)} workers OK, json -> {RESULT_JSON} "
        f"(total {time.perf_counter() - t0:.0f}s)", flush=True)
  return 0


def main() -> int:
  p = argparse.ArgumentParser()
  sub = p.add_subparsers(dest="mode", required=True)
  pw = sub.add_parser("worker")
  pw.add_argument("--arm", required=True,
                  choices=["c", "mjwarp_cpu", "qd_cpu", "qd_cuda", "mjwarp_cuda"])
  pw.add_argument("--scene", required=True)
  pw.add_argument("--nworld", type=int, default=1)
  pw.add_argument("--warmup", type=int, default=WARMUP)
  pw.add_argument("--steps", type=int, default=NSTEPS)
  pw.add_argument("--repeat", type=int, default=REPEAT)
  pd = sub.add_parser("driver")
  pd.add_argument("--cpu-only", action="store_true")
  pd.add_argument("--gpu-only", action="store_true")
  pd.add_argument("--scene", default=None, help="只跑单个场景 (调试)")
  pd.add_argument("--warmup", type=int, default=WARMUP)
  pd.add_argument("--steps", type=int, default=NSTEPS)
  pd.add_argument("--repeat", type=int, default=REPEAT)
  args = p.parse_args()
  if args.mode == "worker":
    return run_worker(args)
  return run_driver(args)


if __name__ == "__main__":
  raise SystemExit(main())

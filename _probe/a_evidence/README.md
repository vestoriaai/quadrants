# §165d rod CUDA ILLEGAL_ADDRESS 证据件 (fix/cuda-segsort-rod)

复现链(全部在私有 venv + flock + XDG_CACHE_HOME=/tmp/qd_cudafix_cache 下验证):

1. `cuda_rod_min_step.py` — mujoqo 层最小步进复现(rod, CUDA_LAUNCH_BLOCKING=1
   钉真凶 = scatter kernel launch; 修前 step 2 崩, 修后 3 步全通)。
2. `cuda_qsort_scatter_branch.py` — 触发条件聚焦: 同一 @qd.func(_seg_scatter)
   出现在 kernel 顶层运行时 if/else 两臂 → CUDA 乱序(V2/V3/V4 FAIL),
   无分支单调用 PASS(V1); 修后 V2/V3/V4 被 offloader guard 响亮拒绝。
3. `cuda_qsort_bisect.py` — 相位级二分(twiddle/rank 构建/hist/scan/scatter
   逐相 numpy 对照; 注意 f32 twiddle 是 CUB F2I 全位反转变换)。
4. `rank_build_check.py` — rank 构建相位(零/mark/select/rank_fixup)多段输出
   正确 → 锁定 rank 数字通配相位 = 根因②。
5. `cuda_qsort_mjqd2.py` — mujoqo 拆分路径端到端形状矩阵
   (1,11)/(5,11)/(1,320)/(5,64)/(8,33) × per-segment numpy 逐位对照
   (修前 (5,11)/(5,64) 全局排序 FAIL; 双修后全绿)。
6. `rod_cuda_parity.py` + `run_perf_qdfix.sh` — rod/box_contact CPU/CUDA
   100 步 qpos 对照(maxdiff 7.45e-08, f32 带内)与 perf worker 队列。
7. `logs/` — 关键运行日志(launch-blocking/sanitizer/矩阵)。

ir_dump(编译中间 IR)不入库(体积), 结论已写进 commit message。

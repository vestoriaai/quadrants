#!/bin/bash
# §165d perf worker 队列: qd_cuda rod/box x nworld 1/64 + qd_cpu rod w1 抽查
set -u
V=/tmp/venv_cudafix/bin/python
B=/tmp/qd_cudafix/_probe/a_evidence/bench_rod_perf_qdfix.py
L=/tmp/qd_cudafix/_probe/a_evidence/perf_logs
mkdir -p "$L"
run() {
  local arm=$1 scene=$2 nw=$3
  echo "=== $arm/$scene/nw=$nw start $(date +%T) ==="
  if [ "$arm" = "qd_cuda" ]; then
    flock -w 7200 /tmp/qd_gpu.lock timeout 1500 \
      env XDG_CACHE_HOME=/tmp/qd_cudafix_cache PYTHONDONTWRITEBYTECODE=1 \
      $V "$B" worker --arm qd_cuda --scene "$scene" --nworld "$nw" --warmup 200 --steps 1000 --repeat 1 \
      > "$L/${arm}_${scene}_w${nw}.log" 2>&1
  else
    timeout 1800 \
      env XDG_CACHE_HOME=/tmp/qd_cudafix_cache PYTHONDONTWRITEBYTECODE=1 \
      $V "$B" worker --arm qd_cpu --scene "$scene" --nworld "$nw" --warmup 200 --steps 1000 --repeat 1 \
      > "$L/${arm}_${scene}_w${nw}.log" 2>&1
  fi
  echo "rc=$? $(date +%T)"
}
run qd_cuda rod 1
run qd_cuda rod 64
run qd_cuda box_contact_dense 1
run qd_cuda box_contact_dense 64
run qd_cpu rod 1
grep -h RESULT_JSON "$L"/*.log

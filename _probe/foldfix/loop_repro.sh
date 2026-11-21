#!/bin/zsh
# flaky crash reproduction loop: QD_LOGIC_FOLD=1 contact_release test
cd /Users/mini0/Code/mujoqo
N=${1:-20}
for i in $(seq 1 $N); do
  echo "=== RUN $i $(date +%H:%M:%S) ==="
  QD_LOGIC_FOLD=1 _port.venv-vecsel/bin/python -m pytest mujoco_qd/_src/plan_ad_reverse_test.py -q -x -k "contact_release_zero_nefc" > /tmp/foldfix_run_$i.log 2>&1
  rc=$?
  tail -1 /tmp/foldfix_run_$i.log
  if [ $rc -ne 0 ]; then
    echo "!!!! RUN $i EXIT=$rc !!!!"
    echo "RUN $i rc=$rc $(date +%H:%M:%S)" >> /tmp/foldfix_crashes.txt
    cp /tmp/foldfix_run_$i.log /tmp/foldfix_crash_run_$i.log
  fi
done
echo "LOOP DONE $(date +%H:%M:%S) crashes: $(cat /tmp/foldfix_crashes.txt 2>/dev/null | wc -l)"

#!/bin/zsh
# adfix wall A/B driver (§一百二十二, gate d): 16rep x 2 arms, fast alternation (on,off,on,off...)
# to cancel machine drift. Each arm is a fresh process (env gates are static-once per process).
# Usage: cd /Users/mini0/Code/mujoqo && ADFIX_NCYC=20 /Users/mini0/Code/quadrants/_probe/adfix/wall_ab.sh
cd /Users/mini0/Code/mujoqo
PROBE="$(dirname "$0")/wall_one.py"
OUT=/tmp/adfix_wall_$$.txt
N=${ADFIX_REPS:-16}
for rep in $(seq 1 $N); do
  for arm in on off; do
    ADFIX_ARM=$arm _port.venv-vecsel/bin/python $PROBE 2>/dev/null | grep WALL_RESULT >> $OUT
  done
done
echo "=== raw (alternating on,off) ==="
cat $OUT
_port.venv-vecsel/bin/python - "$OUT" <<'EOF'
import sys, statistics as st
rows = {}
for line in open(sys.argv[1]):
    if "WALL_RESULT" not in line:
        continue
    arm = line.split("arm=")[1].split()[0]
    v = float(line.split("cyc_s=")[1].split()[0])
    rows.setdefault(arm, []).append(v)
for arm, vs in rows.items():
    print(f"arm={arm} n={len(vs)} median={st.median(vs):.4f}s mean={st.mean(vs):.4f} min={min(vs):.4f}")
if "on" in rows and "off" in rows and len(rows["on"]) == len(rows["off"]):
    diffs = [o - f for o, f in zip(rows["on"], rows["off"])]
    base = st.median(rows["off"])
    print(f"paired diff (on-off): median={st.median(diffs):+.4f}s  mean={st.mean(diffs):+.4f}s  "
          f"overhead_vs_off_median={st.median(diffs) / base * 100:+.2f}%")
EOF
rm -f $OUT

#!/usr/bin/env python
"""A90 perf harness helper: normalize one RESULT_JSON line into the jsonl log.

stdin: RESULT_JSON payload (bench_std worker). argv: side tag.
stdout: one jsonl line (appended by caller). stderr: human-readable progress.
"""
import json
import sys

r = json.load(sys.stdin)
r["side"] = sys.argv[1]
r["tag"] = sys.argv[2]
print(json.dumps(r))
m = r["world_steps_per_s"] if r["nworld"] > 1 else r["steps_per_s"]
ck = r["sanity"]["qpos_sha1_w0"]
print(f"  [{sys.argv[1]} r{r['round']}] {m:,.1f} w-s/s cksum={ck}", file=sys.stderr)

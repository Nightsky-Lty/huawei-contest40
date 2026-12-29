#!/usr/bin/env python3
import glob
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JUDGE = os.path.join(ROOT, "build", "judge")
BASE = os.path.join(ROOT, "build", "baseline")
SOL = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build", "Solution")

tests = [os.path.join(ROOT, "tests", "example.in")] + sorted(glob.glob(os.path.join(ROOT, "tests", "bench", "*.in")))

scores = []
max_cpu = 0.0
failed = 0

for t in tests:
    try:
        proc = subprocess.run([JUDGE, t, SOL, BASE], capture_output=True, text=True, timeout=15)
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT | {t}", flush=True)
        failed += 1
        continue
    out = proc.stdout.strip()
    print(out, flush=True)
    if proc.returncode != 0:
        failed += 1
        if proc.stderr.strip():
            print("  STDERR:", proc.stderr.strip())
    else:
        m = re.search(r"score=([0-9.]+)", out)
        if m:
            scores.append(float(m.group(1)))
        mc = re.search(r"cpu=\s*([0-9.]+)ms", out)
        if mc:
            max_cpu = max(max_cpu, float(mc.group(1)))

print("-" * 100)
if scores:
    print(f"SUMMARY: passed={len(scores)}/{len(tests)} failed={failed} | "
          f"total_score={sum(scores):.4f}/{2*len(scores):.1f} | "
          f"avg_score={sum(scores)/len(scores):.5f} | "
          f"min_score={min(scores):.5f} | max_cpu={max_cpu:.1f}ms")
else:
    print(f"SUMMARY: failed={failed}/{len(tests)}")
sys.exit(1 if failed else 0)

#!/usr/bin/env python3
"""Adversarial edge-case stress tests for Solution.cpp."""
import os
import random
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JUDGE = os.path.join(ROOT, "build", "judge")
BASE = os.path.join(ROOT, "build", "baseline")
SOL = os.path.join(ROOT, "build", "Solution")
EDGE_DIR = os.path.join(ROOT, "tests", "edge")
os.makedirs(EDGE_DIR, exist_ok=True)


def run_case(name, content):
    p = os.path.join(EDGE_DIR, f"{name}.in")
    with open(p, "w") as f:
        f.write(content)
    proc = subprocess.run([JUDGE, p, SOL, BASE], capture_output=True, text=True, timeout=20)
    print(proc.stdout.strip())
    if proc.returncode != 0:
        print("FAILED EDGE CASE:", name, proc.stderr)
        sys.exit(1)


def main():
    # 1. N=1, K=1, B=1, single node, zero edges
    run_case("e01_trivial_1node", "1 1 1\n1\n0 1\n1 1 0\n5\n")

    # 2. All single-node tasks, N=50, K=4, B=2, M=1
    lines = ["50 4 2", "1 1 1 1", "0 50"]
    for i in range(1, 51):
        lines.append(f"{i} 1 0")
        lines.append(str(i * 3))
    run_case("e02_all_1node_50", "\n".join(lines) + "\n")

    # 3. Extreme GPU heterogeneity: M_1 = 50000, M_2..M_8 = 10, exact fit s_total == M_1
    lines = ["6 8 4", "50000 10 10 10 10 10 10 10", "0 6"]
    for i in range(1, 7):
        # chain of 6 nodes, 5 edges of size 10000 -> s_total = 50000 == M_1!
        lines.append(f"{i} 6 5")
        lines.append("20 20 20 20 20 20")
        for u in range(1, 6):
            lines.append(f"{u} {u+1} 10000")
    run_case("e03_exact_M1_tiny_others", "\n".join(lines) + "\n")

    # 4. Parallel edges between same (u, v) + K=1, B=1, exact memory
    lines = ["5 1 1", "3000", "0 5"]
    for i in range(1, 6):
        lines.append(f"{i} 3 4")
        lines.append("5 10 5")
        lines.append("1 2 750")
        lines.append("1 2 750")
        lines.append("2 3 750")
        lines.append("2 3 750")
    run_case("e04_parallel_edges_K1B1", "\n".join(lines) + "\n")

    # 5. Late spike: 100 tasks at t=0, 1 task at t=50000
    rng = random.Random(77)
    lines = ["101 4 4", "20000 10000 5000 2000", "0 100"]
    for i in range(1, 101):
        n = rng.randint(5, 15)
        lines.append(f"{i} {n} {n-1}")
        lines.append(" ".join(str(rng.randint(1, 50)) for _ in range(n)))
        for v in range(2, n + 1):
            p = rng.randint(1, v - 1)
            lines.append(f"{p} {v} {rng.randint(100, 1000)}")
    lines.append("50000 1")
    lines.append("101 5 4")
    lines.append("100 100 100 100 100")
    lines.append("1 2 5000\n2 3 5000\n3 4 5000\n4 5 5000")
    run_case("e05_late_arrival_50k", "\n".join(lines) + "\n")

    # 6. Max tensor size 10000, max tau 10000, M_1 = 2000000
    lines = ["20 4 4", "2000000 1000000 500000 100000", "0 20"]
    for i in range(1, 21):
        lines.append(f"{i} 20 35")
        lines.append(" ".join("10000" for _ in range(20)))
        es = []
        for v in range(2, 21):
            es.append((v - 1, v, 10000))
        for k in range(16):
            u = k + 1
            v = min(20, u + 2)
            es.append((u, v, 10000))
        for u, v, s in es:
            lines.append(f"{u} {v} {s}")
    run_case("e06_max_values_overflow", "\n".join(lines) + "\n")

    # 7. Exact star graph where root has huge out_mem == M_1, forcing sequential 1-by-1
    lines = ["12 2 8", "10000 5000", "0 12"]
    for i in range(1, 13):
        lines.append(f"{i} 11 10")
        lines.append(" ".join(str(rng.randint(10, 100)) for _ in range(11)))
        for v in range(2, 12):
            lines.append(f"1 {v} 1000")
    run_case("e07_star_exact_M1", "\n".join(lines) + "\n")

    # 8. K=64, B=128 max concurrency & max GPU count
    lines = ["100 64 128", " ".join(str(20000 - k * 250) for k in range(64)), "0 100"]
    for i in range(1, 101):
        n = 15
        lines.append(f"{i} {n} {n-1}")
        lines.append(" ".join(str(rng.randint(5, 80)) for _ in range(n)))
        for v in range(2, n + 1):
            lines.append(f"{rng.randint(1, v-1)} {v} {rng.randint(200, 1000)}")
    run_case("e08_K64_B128_max", "\n".join(lines) + "\n")

    print("ALL 8 ADVERSARIAL EDGE CASES PASSED!")


if __name__ == "__main__":
    main()

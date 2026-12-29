#!/usr/bin/env python3
"""
Generate a diverse benchmark suite covering all competition subtasks and stress scenarios:
- Subtask A: Offline (all tasks arrive at t = 0)
- Subtask B: Trees (all task graphs are trees)
- Online arrivals: Poisson/bursty/uniform/late-spike
- Graph topologies: chains, trees, wide fork-join, diamond/transformer layers, random dense DAGs, mixed
- Resource regimes: memory-tight, concurrency-tight (small B), heterogeneous GPUs (M_1 >> M_K),
  single GPU, many GPUs (K=64), large scale (N=2000, sum_n=32000, A_max=500000)
"""

import os
import random

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests", "bench")


def make_dag(rng, n, topo, max_e_limit=1000, s_lo=1, s_hi=1000, tau_lo=1, tau_hi=100):
    taus = [rng.randint(tau_lo, tau_hi) for _ in range(n)]
    edges = []
    edge_set = set()

    def add_edge(u, v, s=None):
        if u < v and (u, v) not in edge_set and len(edges) < max_e_limit:
            edge_set.add((u, v))
            edges.append((u, v, s if s is not None else rng.randint(s_lo, s_hi)))

    if n == 1:
        return taus, edges

    if topo == "chain":
        for i in range(1, n):
            add_edge(i, i + 1)
    elif topo == "tree":
        # Spanning tree rooted at 1: every node v>=2 has exactly 1 parent < v
        for v in range(2, n + 1):
            p = rng.randint(1, v - 1)
            add_edge(p, v)
    elif topo == "wide_tree":
        for v in range(2, n + 1):
            p = 1 if rng.random() < 0.5 else rng.randint(max(1, v - 5), v - 1)
            add_edge(p, v)
    elif topo == "fork_join":
        # 1 -> parallel branches -> n
        for v in range(2, n):
            add_edge(1, v)
            add_edge(v, n)
        if n == 2:
            add_edge(1, 2)
    elif topo == "layers":
        # Transformer-like layered DAG with residual skips
        width = max(2, min(8, n // 4))
        layers = [[1]]
        cur = 2
        while cur <= n:
            w = min(width, n - cur + 1)
            layers.append(list(range(cur, cur + w)))
            cur += w
        for li in range(1, len(layers)):
            prev = layers[li - 1]
            curr = layers[li]
            for v in curr:
                p = rng.choice(prev)
                add_edge(p, v)
                if len(prev) > 1 and rng.random() < 0.5:
                    add_edge(rng.choice(prev), v)
                if li >= 2 and rng.random() < 0.25:
                    add_edge(rng.choice(layers[li - 2]), v)
    else:  # general_dag
        for v in range(2, n + 1):
            # Ensure every node v >= 2 has at least 1 predecessor so 1 is the unique input kernel
            p = rng.randint(max(1, v - 8), v - 1)
            add_edge(p, v)
            extra = rng.randint(0, min(2, v - 2))
            for _ in range(extra):
                p2 = rng.randint(1, v - 1)
                add_edge(p2, v)

    return taus, edges


def write_case(name, N, K, B, M, tasks):
    # Ensure M sorted non-increasingly and M[0] >= max(sum_s of any task)
    max_task_mem = max((sum(s for _, _, s in edges) for _, _, edges in tasks), default=1)
    M = sorted(M, reverse=True)
    if M[0] < max_task_mem:
        scale = max_task_mem / max(1, M[0])
        M = [min(2000000, max(1, int(m * scale) + 1)) for m in M]
        M[0] = min(2000000, max(M[0], max_task_mem))
        # If any task still exceeds M[0], scale its edges down
        new_tasks = []
        for arr, taus, edges in tasks:
            tot = sum(s for _, _, s in edges)
            if tot > M[0]:
                f = (M[0] - len(edges)) / tot
                edges = [(u, v, max(1, int(s * f))) for u, v, s in edges]
            new_tasks.append((arr, taus, edges))
        tasks = new_tasks

    # Sort tasks by arrival time and assign 1..N ids
    tasks.sort(key=lambda x: x[0])
    by_t = {}
    for idx, (arr, taus, edges) in enumerate(tasks, 1):
        by_t.setdefault(arr, []).append((idx, taus, edges))

    path = os.path.join(OUT_DIR, f"{name}.in")
    with open(path, "w") as f:
        f.write(f"{N} {K} {B}\n")
        f.write(" ".join(str(m) for m in M) + "\n")
        for t in sorted(by_t.keys()):
            lst = by_t[t]
            f.write(f"{t} {len(lst)}\n")
            for idx, taus, edges in lst:
                f.write(f"{idx} {len(taus)} {len(edges)}\n")
                f.write(" ".join(str(x) for x in taus) + "\n")
                for u, v, s in edges:
                    f.write(f"{u} {v} {s}\n")
    tot_n = sum(len(t[1]) for t in tasks)
    print(f"Generated {name}.in: N={N} K={K} B={B} M=[{M[0]}..{M[-1]}] tot_kernels={tot_n} max_A={max(t[0] for t in tasks)}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = random.Random(20261229)

    # 1. Offline t=0 small/medium general DAGs, memory-tight
    def gen_suite(name, N, K, B, M_gen, arr_fn, n_range, topos, s_range, tau_range):
        tasks = []
        for i in range(N):
            n = rng.randint(*n_range)
            topo = rng.choice(topos)
            taus, edges = make_dag(rng, n, topo, s_lo=s_range[0], s_hi=s_range[1],
                                   tau_lo=tau_range[0], tau_hi=tau_range[1])
            arr = arr_fn(i, N)
            tasks.append((arr, taus, edges))
        M = M_gen(tasks)
        write_case(name, N, K, B, M, tasks)

    # 01: Offline t=0, tight memory, single GPU
    gen_suite("01_off_1gpu_memtight", 40, 1, 8,
              lambda ts: [int(max(sum(s for _,_,s in e) for _,_,e in ts) * 1.15)],
              lambda i, N: 0, (10, 35), ["layers", "general_dag", "chain"], (50, 400), (5, 80))

    # 02: Offline t=0, multi-GPU heterogeneous, general DAG
    gen_suite("02_off_het8_dag", 120, 8, 8,
              lambda ts: [int(max(sum(s for _,_,s in e) for _,_,e in ts) * (1.2 if k < 2 else 0.6 if k < 5 else 0.3)) for k in range(8)],
              lambda i, N: 0, (12, 40), ["layers", "general_dag", "fork_join"], (30, 500), (10, 150))

    # 03: Offline t=0, concurrency-tight (B=2, K=4)
    gen_suite("03_off_conc_tight", 80, 4, 2,
              lambda ts: [500000] * 4,
              lambda i, N: 0, (15, 35), ["layers", "fork_join", "general_dag"], (10, 200), (10, 200))

    # 04: Offline t=0, huge variance in task size (SJF heaven!)
    def gen_04():
        tasks = []
        for i in range(150):
            if i % 5 == 0:
                taus, edges = make_dag(rng, rng.randint(40, 80), "layers", s_lo=100, s_hi=600, tau_lo=100, tau_hi=500)
            else:
                taus, edges = make_dag(rng, rng.randint(4, 12), "general_dag", s_lo=20, s_hi=150, tau_lo=2, tau_hi=25)
            tasks.append((0, taus, edges))
        mx = max(sum(s for _,_,s in e) for _,_,e in tasks)
        write_case("04_off_heavy_tail", 150, 4, 6, [int(mx*1.2), int(mx*1.0), int(mx*0.6), int(mx*0.4)], tasks)
    gen_04()

    # 05: Offline t=0, trees subtask
    gen_suite("05_off_trees_tight", 100, 4, 4,
              lambda ts: [int(max(sum(s for _,_,s in e) for _,_,e in ts) * (1.1 if k == 0 else 0.6)) for k in range(4)],
              lambda i, N: 0, (15, 60), ["tree", "wide_tree"], (50, 800), (5, 100))

    # 06: Online trees subtask, heterogeneous GPUs
    gen_suite("06_on_trees_het", 150, 8, 6,
              lambda ts: [int(max(sum(s for _,_,s in e) for _,_,e in ts) * (1.1 if k < 2 else 0.55 if k < 5 else 0.25)) for k in range(8)],
              lambda i, N: rng.randint(0, 4000), (15, 50), ["tree", "wide_tree"], (50, 600), (10, 120))

    # 07: Online steady load, 4 GPUs, tight memory
    gen_suite("07_on_steady_memtight", 120, 4, 8,
              lambda ts: [int(max(sum(s for _,_,s in e) for _,_,e in ts) * (1.15 if k == 0 else 0.7)) for k in range(4)],
              lambda i, N: i * 30 + rng.randint(0, 20), (15, 45), ["layers", "general_dag", "chain"], (40, 500), (5, 90))

    # 08: Online bursty arrivals (waves of requests!)
    gen_suite("08_on_bursty", 200, 8, 8,
              lambda ts: [int(max(sum(s for _,_,s in e) for _,_,e in ts) * (1.2 if k < 2 else 0.7)) for k in range(8)],
              lambda i, N: (i // 25) * 600 + rng.randint(0, 30), (10, 35), ["layers", "general_dag", "fork_join"], (30, 400), (5, 120))

    # 09: Online heavy-tail tasks (big slow tasks vs fast small tasks)
    def gen_09():
        tasks = []
        for i in range(200):
            arr = rng.randint(0, 3000)
            if rng.random() < 0.15:
                taus, edges = make_dag(rng, rng.randint(50, 100), "layers", s_lo=200, s_hi=1000, tau_lo=100, tau_hi=400)
            else:
                taus, edges = make_dag(rng, rng.randint(5, 15), "general_dag", s_lo=10, s_hi=200, tau_lo=2, tau_hi=30)
            tasks.append((arr, taus, edges))
        mx = max(sum(s for _,_,s in e) for _,_,e in tasks)
        write_case("09_on_heavy_tail", 200, 6, 8, [int(mx*1.1), int(mx*0.8), int(mx*0.6), int(mx*0.4), int(mx*0.25), int(mx*0.15)], tasks)
    gen_09()

    # 10: Online extreme memory pressure (tasks almost fill M_1, baseline serializes!)
    gen_suite("10_on_extreme_mem", 80, 4, 16,
              lambda ts: [int(max(sum(s for _,_,s in e) for _,_,e in ts) * (1.02 if k == 0 else 0.55 if k == 1 else 0.35)) for k in range(4)],
              lambda i, N: rng.randint(0, 2000), (30, 80), ["chain", "layers"], (100, 1000), (5, 50))

    # 11: Wide fork-join (parallelism > B on single GPU -> cross-GPU splitting wins!)
    gen_suite("11_on_wide_split", 60, 8, 2,
              lambda ts: [int(max(sum(s for _,_,s in e) for _,_,e in ts) * 1.5)] * 8,
              lambda i, N: rng.randint(0, 1500), (12, 30), ["fork_join", "wide_tree"], (20, 200), (20, 150))

    # 12: Small N=15, where max_C and max_F are huge fraction of V!
    gen_suite("12_small_N_maxF", 15, 2, 4,
              lambda ts: [int(max(sum(s for _,_,s in e) for _,_,e in ts) * 1.05), int(max(sum(s for _,_,s in e) for _,_,e in ts) * 0.5)],
              lambda i, N: rng.randint(0, 200), (25, 60), ["layers", "general_dag"], (100, 800), (20, 200))

    # 13: High K=64 GPUs, diverse capacities, large N=600
    gen_suite("13_many_gpus_64", 600, 64, 8,
              lambda ts: [int(max(sum(s for _,_,s in e) for _,_,e in ts) * (1.2 - 0.95 * k / 64.0)) for k in range(64)],
              lambda i, N: rng.randint(0, 5000), (10, 40), ["layers", "general_dag", "tree", "fork_join"], (30, 500), (5, 150))

    # 14: High B=128, memory-dominated
    gen_suite("14_high_B_memdom", 200, 4, 128,
              lambda ts: [int(max(sum(s for _,_,s in e) for _,_,e in ts) * (1.05 if k == 0 else 0.5)) for k in range(4)],
              lambda i, N: rng.randint(0, 1000), (20, 60), ["layers", "chain", "general_dag"], (100, 1000), (10, 100))

    # 15: Max-scale offline stress test: N=2000, sum_n <= 32000, K=32, B=32
    gen_suite("15_max_offline_32k", 2000, 32, 32,
              lambda ts: [int(max(sum(s for _,_,s in e) for _,_,e in ts) * (1.3 - 0.9 * k / 32.0)) for k in range(32)],
              lambda i, N: 0, (12, 18), ["layers", "general_dag", "tree"], (50, 800), (10, 500))

    # 16: Max-scale online stress test: N=2000, sum_n <= 32000, A_max = 500000 (tests 500k interactive steps < 1s!)
    gen_suite("16_max_online_500k", 2000, 16, 16,
              lambda ts: [int(max(sum(s for _,_,s in e) for _,_,e in ts) * (1.3 - 0.9 * k / 16.0)) for k in range(16)],
              lambda i, N: int(i * 500000 / max(1, N - 1)), (12, 18), ["layers", "general_dag", "tree"], (50, 800), (50, 2000))

    # 17: Large single-task graphs (n=500, e=1000), N=60
    gen_suite("17_large_graphs_500", 60, 8, 16,
              lambda ts: [int(max(sum(s for _,_,s in e) for _,_,e in ts) * (1.05 if k < 2 else 0.4)) for k in range(8)],
              lambda i, N: rng.randint(0, 3000), (350, 500), ["layers", "general_dag", "tree"], (10, 500), (5, 100))

    # 18: Single-node tasks + tiny tasks + huge tasks mix
    def gen_18():
        tasks = []
        for i in range(200):
            arr = rng.randint(0, 500)
            r = rng.random()
            if r < 0.2:
                taus, edges = [rng.randint(1, 50)], []
            elif r < 0.8:
                taus, edges = make_dag(rng, rng.randint(2, 10), "tree", s_lo=1, s_hi=100, tau_lo=1, tau_hi=30)
            else:
                taus, edges = make_dag(rng, rng.randint(50, 120), "general_dag", s_lo=100, s_hi=1000, tau_lo=20, tau_hi=200)
            tasks.append((arr, taus, edges))
        mx = max(sum(s for _,_,s in e) for _,_,e in tasks)
        write_case("18_mixed_edge_cases", 200, 4, 4, [int(mx*1.05), int(mx*0.5), int(mx*0.2), int(mx*0.05)], tasks)
    gen_18()

    # 19: B=1 serial per GPU, K=4 GPUs
    gen_suite("19_b1_serial_gpu", 100, 4, 1,
              lambda ts: [int(max(sum(s for _,_,s in e) for _,_,e in ts) * 1.1)] * 4,
              lambda i, N: rng.randint(0, 2000), (10, 30), ["layers", "fork_join", "tree"], (50, 500), (10, 100))

    # 20: Offline deep pipelines/chains where peak live mem << s_total!
    gen_suite("20_off_deep_chains", 120, 4, 8,
              lambda ts: [int(max(sum(s for _,_,s in e) for _,_,e in ts) * (1.02 if k == 0 else 0.45 if k == 1 else 0.25)) for k in range(4)],
              lambda i, N: 0, (40, 100), ["chain", "layers"], (100, 800), (5, 80))

    # 21: Online anti-starvation test (large tasks early, flood of tiny tasks later)
    def gen_21():
        tasks = []
        for i in range(250):
            if i < 20:
                arr = rng.randint(0, 50)
                taus, edges = make_dag(rng, rng.randint(60, 100), "layers", s_lo=150, s_hi=800, tau_lo=80, tau_hi=300)
            else:
                arr = rng.randint(50, 2500)
                taus, edges = make_dag(rng, rng.randint(3, 8), "tree", s_lo=10, s_hi=100, tau_lo=2, tau_hi=20)
            tasks.append((arr, taus, edges))
        mx = max(sum(s for _,_,s in e) for _,_,e in tasks)
        write_case("21_on_starve_test", 250, 4, 6, [int(mx*1.05), int(mx*0.7), int(mx*0.4), int(mx*0.2)], tasks)
    gen_21()

    # 22: Offline large trees (Subtask 1 + Subtask 2 combined)
    gen_suite("22_off_trees_large", 400, 16, 8,
              lambda ts: [int(max(sum(s for _,_,s in e) for _,_,e in ts) * (1.15 - 0.85 * k / 16.0)) for k in range(16)],
              lambda i, N: 0, (15, 45), ["tree", "wide_tree"], (50, 700), (5, 120))


if __name__ == "__main__":
    main()

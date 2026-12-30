# 华为算法挑战赛第40期 — 大规模推理请求内核图在线调度 (Huawei Contest 40)

- **比赛链接**: https://developer.huaweicloud.com/competition/information/1300000410/circumstance
- **赛题名称**: Large Scale Inference Request Kernel Graph Online Scheduling（大规模推理请求内核图在线调度难题）
- **提交语言与格式**: C++17 单文件 [`Solution.cpp`](Solution.cpp)，打包为根目录仅含 `Solution.cpp` 的 [`Solution.zip`](Solution.zip)（CPU Limit: `1s/case`，Memory Limit: `2GB`）

---

## 1. 赛题核心模型与目标函数

系统以离散时间步 $t = 0, 1, \dots, t_{\max}$ 进行在线交互：
- 共有 $K \le 64$ 张异构 GPU，显存容量 $M_1 \ge M_2 \ge \dots \ge M_K$，每张 GPU 最大并发 kernel 数为 $B \le 128$。
- 共有 $N \le 2000$ 个在线推理请求（任务 DAG，总节点数 $\sum n_{id} \le 32000$，到达时间 $A_i \le 5 \cdot 10^5$）。
- **显存生命周期与精确约束**：
  - 有向边 $e=(u,v)$（张量大小 $s_e$）在生产者 $u$ 启动时分配于 GPU $k_u$；
  - 若同卡消费（$k_v = k_u$），零拷贝复用显存，占据区间 $[S_u, S_v + \tau_v - 1]$；
  - 若跨卡消费（$k_v \ne k_u$），零传输延迟，但在 $S_v$ 时刻**先分配后释放**，因此 $k_u$ 占据 $[S_u, S_v]$、$k_v$ 占据 $[S_v, S_v + \tau_v - 1]$。
- **综合优化目标**（最小化 $V$，相对官方基线 $V_{\text{base}}$ 计分 $\text{score} = \max(2 - V_{\text{ans}} / V_{\text{base}}, 0)$）：
  $$V = \sum_{i=1}^N (C_i - A_i) + \max_i C_i + \max_i F_i$$

---

## 2. 核心算法架构 ([`Solution.cpp`](Solution.cpp))

1. **图结构精确预处理与惰性精确最小显存面积 LP**：
   - **树图（Subtask 2）精确 Abdel-Wahab & Kameda (1978) 交错最小峰值显存算法**：基于 $(H, D)$ Johnson 严格弱序块合并，在 $O(n \log n)$ 内求得严格全局最小的交错拓扑序 `safe_order` 与精确 `seq_peak`（优于经典 Sethi-Ullman DFS 子树序，反例峰值 `111 → 102`）；且定理证明外向树上 ASAP 即唯一最小显存面积解，跳过 LP 仅需 $O(1)$。
   - **一般 DAG 惰性精确最小显存面积 LP（`ensure_lp()`，固定关键路径视界参数化最大流 Dinic）**：仅在进入显存主导或需要 LP 延迟同步的离线分支时按需计算精确 `x_lp`、`lp_tail` 及对应 LP 资源轮廓（`lp_mem_area`、`lp_par_peak`、`lp_suf_par_peak`、`lp_suf_par_area`），在纯在线与算力主导场景下实现 **0.0ms 零额外预处理开销**；同时构建多根 DAG 完备元数据（`roots`、`min_root_out`、`prewarm_root`、`safe_first`）及预打包 `SafeNode`（含 `suf_out` 与跨卡 `suf_alloc` 精确早停表）。
   - 预计算 `post_root_H`（单根图启动首节点后的精确排空余量），加速在线准入判断至 $O(1)$。

2. **数学严格无死锁的显存管理（位精确 Block-16 增量银行家 + 64-bit 位掩码 `home_only_fast` 选卡 + 2-Level LSM 在线索引）**：
   - 精确区分“同时间步先分配后释放”事件（跨卡源 GPU 通过 `DeallocEvent(S_v + 1)` 精确延迟释放），与评判器扫描线 100% 一致。
   - **位精确 Block-16 $(H, D)$ 增量银行家 + Multi-GPU Drain Certificate**：对 $64 \le n \le 1024$ 的大图按 `safe_order` 每 16 节点维护 `(h, d)` 块汇总（`blk_home` / `blk_g1`）及延迟按需分配的跨卡输入缓冲，将 `compute_H_for_gpu` 在 `17_large_graphs_500` 上的耗时占比由 `45%` 压降至 **`5.1%`**（经 `-DVERIFY_HD_EXACT` 全套 0 误差校验）；小图零内存分配与零拷贝；并同步保留三层快路径与多卡排空认证，数学保证 0 OOM、0 死锁。
   - **极速 `pick_gpu` 与 O(1) `home_only_fast` 短路**：使用预计算 `inv_M`/`inv_M1`/`inv_B`、64-bit `free_slot_mask` 位扫描，以及当 `st.all_on_home && out_m + total_in > max_free_gpu` 时直接 O(1) 仅检 `home_gpu` 的位精确短路，单次仿真消除 `15`/`s10`/`h12` 上 **1,300 万+ 次无效 GPU 扫描**。
   - **在线 2-Level LSM 持久化等待索引 + 精确在线 `F_cap` 唤醒 + 硬 CPU 截止保护**：用 `sorted_waiting` + `<64` 缓冲 `online_buf` + 16 任务块跳 + `online_arrival_q` 游标与 `next_online_f_wake()` 精确唤醒 + `wait_pos` $O(1)$ 删除，在 `N=2000, T≤63k` 在线持续积压压测下保持用户态 CPU `114–242ms`。

3. **量纲一致双资源 Smith 优先级（`pri_mode=7`）+ 净产显存安全 LP 尾部同步 + 抗抖动装箱**：
   - **量纲一致双资源 Smith 法则（`pri_mode=7`）**：修复旧版未归一化 `w_cp * rem_cp` 在大 $K \cdot B$ 场景下压过显存/算力面积项的量纲失衡，按 $(1 - \lambda)\cdot \frac{W_{\text{rem}}}{KB} + \lambda \cdot \frac{(1-\alpha)A_{\text{lp}} + \alpha A_{\text{suf\_par}}}{\sum M_k}$ 精确统一算力与显存时间尺度，并结合精确 LP 轮廓（`use_lp_ws`）与高松弛关键路径保护（`slack_weight=12..20`），在大规模显存主导场景（`s10`/`15`/`h12`）实现跨量级跃升。
   - **净产显存安全动态 LP 尾部同步（`lp_exec_mode=1/2`）**：仅对净产显存内核（`out_mem[v] > in_mem[v]`）按 `max(proj_sink, first_start + cp_len) - lp_tail[v]` 延迟启动，绝不推迟净释放节点，大幅压缩并发张量存活面积。
   - 支持动态后缀并行峰值收缩（`suf_par_peak`/`lp_suf_par_peak`）与大卡保护 Best-Fit 显存装箱（`gpu_fit_mode=3`）。

4. **全局最晚开工 EDF + 在线双资源 Smith/LP + 可控未来代价校准 + 在线自校准累积负载 CL-EDF**：
   - **量纲一致在线双资源 Smith + 按需惰性 LP（`ratio > 1.25`）**：在拥挤大 $K$ 显存主导在线流中启用 `pri_mode=7, lam=0.75, sw=12.0, lp_exec_mode=2, use_lp_ws=true` 并仅对 $n \le 160$ 非树图按需惰性求解 LP（纯算力流与 TLE 积压压测零额外开销），同时在 `calibrate_online_policy()` 中剥离不可逆历史流时 `sunk_D`、以**可控未来代价 `fut_D`** 执行 `0.993` 择优，在 `s13`/`s14`/`s15` 拥挤大 $K$ 显存主导在线流上将总代价 $V$ 分别削减 **`4.73% / 2.48% / 14.58%`**。
   - **在线自校准累积负载全局 EDF（`CL-EDF`, `edf_beta=1.10`）**：在 `dispatch_at()` 中内置解析版累积负载全局最晚开工估计 $\hat{D}_{i_r} = \max(\text{proj\_sink}, t + \text{prev\_load} + \max(\text{blevel}, \text{own\_load}))$ 与 `key = hat_D - blevel[v]`，并作为候选注入 `calibrate_online_policy()`，仅在真实积压前瞻严格胜出时自动激活（`21 +0.00887`, `18 +0.01074`, `s05 +0.00122`，`s04` 零回退）。
   - **剩余工作量交接主导检测 + 在途精确剩余功 SRPT + 动态松弛感知**：离线交接时按未完成任务的 `rem_work` / `rem_mem_area` 重新判定 `mem_dom`，避免历史已完成流量误导离线策略组合；同步保留在途精确剩余功 `inflight_w`、动态投影 `proj_sink`、`K` 缩放探测、休眠态 `PREWARM` 与 $B=1$ 独占保护。

5. **全信息离线 EDF-First 迭代不动点 + 直接截止向量 SA（`D-SA`）+ 降级协同双策略 SA + 精确张量日历压缩**：
   - 当所有 $N$ 个任务全部到达时，基于 `clock()` 精确 CPU 预算控制（离线 `≤ 560ms`、在线交接 `min(520ms, 580ms - cpu_used_ms)`、`hard_cpu_cap ≤ 760ms`）切换至全信息离线优化器：
     - **阶段 1–2**：精确 Branch-and-Bound 策略组合搜索 → 多维顺序贪心坐标下降（含 `lam_mem`、`lp_exec_mode`、`use_lp_ws`、`no_banker` 死锁回滚探测）→ `F_cap` 扫描与跨族/非拆卡复核 → 1 槽关键路径快车道；
     - **阶段 3（EDF-First 迭代不动点 + `D-SA` 架构）**：针对非超大显存主导实例（`!mem_dom || N < 400`），通过 **惰性最小堆全局最晚开工仿真器 `simulate_edf()`**（`key(i, v) = D[i] - alpha * blevel[v]`，较全量扫描快 1.4×–4×）从 incumbent 完工时刻出发执行多轮迭代不动点 $D^{(k+1)} = C(\text{Sim}_{\text{EDF}}(D^{(k)}))$、跨族 `second_pol` 核验、`alpha ∈ {0.90, 1.12, 0.75}` 与 `8%` 压缩踢步，彻底击碎全场景普遍存在的 `~9.4%` 在制品拖尾损失 `L_WIP`；一旦 EDF 胜出即把剩余全部 SA 预算投入 **直接截止向量退火 `D-SA`**（联合优化 `D[1..N]` 交换/插入/瓶颈前拉、`pref_gpu`、`f_cap`、`alpha`），否则无缝回退至完整 `task_mult` 协同双策略 SA；
     - **阶段 4–5**：支持标准与 EDF 双模式的后置 `ws_oversub` 与 `F_cap` 精修 → 显存主导离线 Pass-1 零修改精确张量生命周期日历压缩 `compact_calendar_pass1`。

6. **超高速交互 I/O**：
   - 使用非阻塞安全的 POSIX `read`/`write` 缓冲与 $O(1)$ 空闲步快速跳过，在 $A_{\max} = 500{,}000$ 场景下用户态 CPU 耗时仅 ~175ms。

详细分析与迭代路线图见 [`docs/OPTIMIZATION.md`](docs/OPTIMIZATION.md)。

---

## 3. 评测结果（本地精确交互判题器 vs 官方基线，单线程严格复测）

我们在本地构建了完全按照赛题 PDF 规格实现的交互式判题器与扫描线校验器 [`tools/judge.cpp`](tools/judge.cpp)、官方基线 [`tools/baseline.cpp`](tools/baseline.cpp)，以及覆盖全部子任务、拓扑、持续流式在线、高显存与极限规模的 **47 个基准测试 + 5 个在线积压 TLE 压测 + 8 个对抗边界 + 50 个随机模糊测试**（全部 100% 通过，0 编译器警告，0 约束违规）：

| 指标 | 数值 |
| --- | --- |
| 综合主基准（23 题） | **23 / 23 PASS**，总分 **35.7709**（均值 **1.5553**，较 `v39` **`+0.0546`**） |
| 独立验证集（12 题，未见种子与 Transformer/MoE） | **12 / 12 PASS**，总分 **17.8946**（均值 **1.4912**，较 `v39` **`+0.0154`**，**0/12 回退**） |
| 隐藏流式/均质/稠密/`B=1` 压测集（12 题） | **12 / 12 PASS**，总分 **18.6699**（均值 **1.5558**，较 `v39` **`+0.0129`**） |
| **47 题三域合计（单线程）** | **47 / 47 PASS**，总分 **72.3354**（均值 **1.5391**，较 `v39` **`+0.0829`**，较 `v37` **`+0.1902`**） |
| 原 35 题对比初版 `v0` | **53.6655**（较初版 **`+0.4755`**，**35/35 零回退**） |
| 大 $K$ 拥挤在线显存主导流（`s13`/`s14`/`s15`） | 较 `v39` 总代价 $V$ 分别直降 **`4.73% / 2.48% / 14.58%`**（CPU `541–563ms`） |
| 模拟 3× 慢判题机（150ms 预算，15 重点题） | 较 `v39` 净胜 **`+0.0637`**（`04 +0.0124`, `09 +0.0098`, `h06 +0.0098`, `21 +0.0093`, `18 +0.0086`, `01 +0.0072`） |
| 在线持续积压 TLE 压测（5 组极端 `N=2000, T≤63k`） | **5 / 5 PASS**，用户态 CPU **`132–220ms`** |
| 对抗边界 + 多根 DAG + 随机模糊 + 位精确 HD 校验 | **8 / 8 + 多根 + 50 / 50 + `-DVERIFY_HD_EXACT` 0 误差 (100% PASS)** |
| 最高单题得分 | **1.9422**（`s02_stream_memtight_500`） / **1.8891**（`s08_off_dense_dag_e900`） |
| 极限规模离线（$N=2000, \sum n \approx 30000, K=32, B=32$） | 得分 **1.5391**（`V=18.13M`），CPU **510ms** |
| 极限规模 64 卡显存主导离线（`s10_off_k64_memdom`） | 得分 **1.5581**（`V=4.38M`），CPU **479ms** |
| 极限规模在线（$N=2000, A_{\max} = 500{,}000$） | 得分 **1.0455**（100% 理论最优） |
| 实测竞赛平台得分轨迹 | `v37`: `145,026,027` → `v38`: `145,107,485` (`+81,458`) → `v39`: **`145,288,460`** (`+180,975`) → `v40` 待评 |

---

## 4. 目录结构与使用方式

```text
.
├── Solution.cpp          # 比赛提交主代码（C++17 单文件，零外部依赖）
├── Solution.zip          # 可直接上传至华为云大赛平台的压缩包（根目录仅含 Solution.cpp）
├── Makefile              # 编译、测试、压测与打包命令
├── tests/
│   └── example.in        # 赛题 PDF 官方样例
└── tools/
    ├── judge.cpp         # 严格交互式判题器 + 显存/并发/依赖精确扫描线校验器 + 得分计算
    ├── baseline.cpp      # 赛题 PDF 官方基线算法实现
    ├── gen_tests.py      # 22 个多场景多规模基准测试生成器
    ├── run_bench.py      # 批量基准评测脚本
    └── stress_edge.py    # 8 个对抗边界条件压力测试脚本
```

### 常用命令

```bash
# 1. 编译 Solution、判题器与官方基线
make build

# 2. 运行全部 23 个综合基准测试（自动生成测试集并与官方基线对比得分）
make bench

# 3. 运行全部 8 个对抗边界测试（单节点、重边、极端异构、溢出边界、K=64/B=128 等）
make edge

# 4. 按比赛规范重新打包 Solution.zip（根目录无多余目录，仅含 Solution.cpp）
make package
```

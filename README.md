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

1. **图结构精确预处理**：
   - **树图（Subtask 2）精确 Abdel-Wahab & Kameda (1978) 交错最小峰值显存算法**：基于 $(H, D)$ Johnson 严格弱序块合并，在 $O(n \log n)$ 内求得严格全局最小的交错拓扑序 `safe_order` 与精确 `seq_peak`（优于经典 Sethi-Ullman DFS 子树序，反例峰值 `111 → 102`）。
   - **一般 DAG 8 路启发式最小峰值序**：综合净释放、最小输出、大输入先释放、深度优先（最小 `blevel`）、最大 `est`、前瞻解锁释放等多路拓扑序择优，同时计算精确并行峰值显存 `par_peak`、精确显存-时间面积 `mem_area`、动态后缀并行峰值曲线 `suf_par_peak[v]`、精确准入面积积分 `suf_par_area`、静态松弛 `static_slack[v]`、异构 GPU 资格稀缺比 `elig_frac`，以及预打包 `SafeNode` + `suf_out` 精确早停表。
   - 预计算 `post_root_H`（启动 root 后的精确排空余量），加速在线准入判断至 $O(1)$。

2. **数学严格无死锁的显存管理（多卡排空银行家 + 零堆分配扁平状态机 + 2-Level LSM 在线索引）**：
   - 精确区分“同时间步先分配后释放”事件（跨卡源 GPU 通过 `DeallocEvent(S_v + 1)` 精确延迟释放），与评判器扫描线 100% 一致。
   - **三层银行家快路径 + Multi-GPU Drain Certificate**：基于严格上界定理 $H(id, g) \le \text{rem\_s\_total}$ 实现零图遍历 $O(1)$ 放行、惰性 `H_gpu1` 与 Per-GPU 局部快速路径，并在 `{home_gpu, GPU 1}` 受阻时扩展为多卡排空认证（同步支持 Phase 2 全空闲多卡兜底），数学保证 0 OOM、0 死锁。
   - **在线 2-Level LSM 持久化等待索引 + 硬 CPU 截止保护**：用 `sorted_waiting` + `<64` 缓冲 `online_buf` + 16 任务块跳 + 到达序 `online_arrival_q` $O(1)$ 游标 + `wait_pos` $O(1)$ 删除替代每步全扫描，彻底消除在线持续积压 $O(E \cdot N \log N)$ TLE 漏洞（压测用户态 CPU 由 `1.13–2.11s` 压降至 **`116–147ms`**，最高 **14.6× 提速**），同时为仿真与在线校准内置 `clock()` 硬截止与安全预算退化。
   - **零堆分配扁平化仿真引擎**：`SafeNode` + `first_unsched_rank` + `suf_out` 精确早停、`pick_gpu` 惰性最优选卡、两级 `MinHeap<KCand>` 惰性内核展开与 $O(1)$ 精确下界 Branch-and-Bound 早停，将大图离线仿真提速至 2×–4×。

3. **抗抖动工作集准入控制与 Best-Fit 显存装箱**：
   - 支持动态后缀并行峰值收缩（`suf_par_peak`）与大卡保护 Best-Fit 显存装箱（`gpu_fit_mode=3`），既避免显存抖动又显著降低多卡碎片率；支持按 `suf_par_area` 精确准入资源面积执行 Smith 法则排序（`pri_mode=4`）。

4. **动态关键路径投影 + 在途精确剩余功 + 松弛感知全局内核调度 + 在线自校准微型前瞻**：
   - **在途精确剩余功 SRPT（`inflight_w`）**：通过增量维护 `inflight_fin_sum` 在 $O(1)$ 内精确计入正在运行内核的剩余工时 $\text{inflight\_fin\_sum} - \text{running\_cnt} \cdot t$，全面覆盖在线算力流（`pri_mode=6, w_cp=0.35, sw=2.5, inflight_w=1.0`）、显存主导流（`pri_mode=4, ab=0.40, ws=1.35, inflight_w=0.5`）、单槽串行流（`B=1, ab=1.00, sw=1.2, inflight_w=0.5`）与离线坐标下降搜索。
   - **动态松弛感知全局内核优先级（Dynamic Slack-Aware Global Kernel Priority）**：实时维护每任务的动态投影完工时刻 `proj_sink`（$\max_{u} (S_u + \text{blevel}[u])$），按精确动态松弛比 $P_i \cdot (1 + \gamma \cdot \text{dyn\_slack\_ratio}(v))$ 跨任务优先推进零松弛关键路径内核，避免宽图非关键分支阻塞其他任务。
   - **尺度不变关键路径重叠 SRPT（`pri_mode=6`）、异构资格稀缺度（`elig_frac` / `elig_K`）、`K` 缩放等待探测与根保护装箱（`gpu_fit_mode=4`）**：消除 $K=32/64$ 启动阶段 GPU 饥饿并优化异构碎片。
   - **在线自校准微型前瞻（Online Self-Calibrating Mini-Lookahead）**：突破 `t < 30000` 死区，在严格 CPU 截止保护下按真实积压自动择优（并将显存主导 `pri_mode=2` 候选前置防超时截断）。
   - **休眠态防抢占 `PREWARM`、精确 `F_cap` 唤醒与 $B=1$ 独占保护**：预热态任务不提前晋升为 `ACTIVE`，在离线仿真循环中于 `arrival + f_cap` 精确唤醒，并在 $B=1, N>40$ 串行单槽在线场景关闭预热以防独占整卡。

5. **全信息离线多策略早停组合 + 顺序贪心坐标下降 + 联合协同双策略 SA + 精确张量日历单调压缩**：
   - 当所有 $N$ 个任务全部到达时，基于 `clock()` 精确 CPU 预算控制切换至事件驱动全信息离线优化器：
     - **阶段 1–2**：精确 Branch-and-Bound 策略组合搜索 → 多维顺序贪心坐标下降 → `F_cap` 扫描 → 1 槽关键路径快车道；
     - **阶段 3–4**：物理尺度不变初温联合协同双策略早停 SA（`SA1` / `SA2` 剩余预算按 `65% / 35%` 公平切分，均使用 `multi_elig_ids` 消除无效 `pref_gpu` 变异）→ 后置 `ws_oversub` 与 `F_cap` 精修；
     - **阶段 5（Pass-1 零修改精确张量生命周期日历压缩 `compact_calendar_pass1`）**：对显存主导离线调度构建精确逐卡 `(mem, slots)` 分段日历，通过零修改冲突跳跃检查 + 局部切片拼接对单/多卡任务执行单调不退化的左移与跨卡重映射，最终单次 flush 输出。

6. **超高速交互 I/O**：
   - 使用非阻塞安全的 POSIX `read`/`write` 缓冲与 $O(1)$ 空闲步快速跳过，在 $A_{\max} = 500{,}000$ 场景下用户态 CPU 耗时仅 ~175ms。

详细分析与迭代路线图见 [`docs/OPTIMIZATION.md`](docs/OPTIMIZATION.md)。

---

## 3. 评测结果（本地精确交互判题器 vs 官方基线，单线程严格复测）

我们在本地构建了完全按照赛题 PDF 规格实现的交互式判题器与扫描线校验器 [`tools/judge.cpp`](tools/judge.cpp)、官方基线 [`tools/baseline.cpp`](tools/baseline.cpp)，以及覆盖全部子任务、拓扑、持续流式在线、高显存与极限规模的 **47 个基准测试 + 5 个在线积压 TLE 压测 + 8 个对抗边界 + 50 个随机模糊测试**（全部 100% 通过，0 编译器警告，0 约束违规）：

| 指标 | 数值 |
| --- | --- |
| 综合主基准（23 题） | **23 / 23 PASS**，总分 **35.6996**（均值 **1.5522**，较 `v37` `+0.0214`） |
| 独立验证集（12 题，未见种子与 Transformer/MoE） | **12 / 12 PASS**，总分 **17.8699**（均值 **1.4892**，较 `v37` `+0.0029`） |
| 隐藏流式/均质/稠密/`B=1` 压测集（12 题） | **12 / 12 PASS**，总分 **18.6345**（均值 **1.5529**，较 `v37` `+0.0346`） |
| **47 题三域合计（单线程）** | **47 / 47 PASS**，总分 **72.2040**（均值 **1.5363**，较 `v37` **`+0.0588`**） |
| 原 35 题对比初版 `v0` | **53.5694**（较初版 **`+0.3794`**，**35/35 零回退**） |
| 在线持续积压 TLE 压测（5 组极端 `N=2000, T≤63k`） | **5 / 5 PASS**，用户态 CPU **`116–147ms`**（较 `v37` 的 `1.13–2.11s` 提速 **3.4×–14.6×**） |
| 对抗边界 + 随机模糊测试 | **8 / 8 + 50 / 50 (100% PASS)** |
| 最高单题得分 | **1.9422**（`s02_stream_memtight_500`） / **1.8738**（`10_on_extreme_mem`） |
| 极限规模离线（$N=2000, \sum n \approx 30000, K=32, B=32$） | 得分 **1.5242**（`V=18.71M`），CPU **410ms** |
| 极限规模在线（$N=2000, A_{\max} = 500{,}000$） | 得分 **1.0455**（100% 理论最优） |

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

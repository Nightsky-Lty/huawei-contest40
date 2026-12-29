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
   - **树图（Subtask 2）精确 Sethi-Ullman 最小峰值显存 DP**：按子树额外显存增量 $P(c) - w_c$ 升序排列，在 $O(n \log n)$ 内求得严格全局最小的串行峰值显存 `seq_peak` 与最优拓扑序 `safe_order`。
   - **一般 DAG 8 路启发式最小峰值序**：综合净释放、最小输出、大输入先释放、深度优先（最小 `blevel`）、最大 `est`、前瞻解锁释放等多路拓扑序择优，同时计算精确并行峰值显存 `par_peak`、精确显存-时间面积 `mem_area`、动态后缀并行峰值曲线 `suf_par_peak[v]`、精确准入面积积分 `suf_par_area`、静态松弛 `static_slack[v]` 与异构 GPU 资格稀缺比 `elig_frac`。
   - 预计算 `post_root_H`（启动 root 后的精确排空余量），加速在线准入判断至 $O(1)$。

2. **数学严格无死锁的显存管理（三层 O(1) 快速路径银行家算法 + 零堆分配扁平状态机）**：
   - 精确区分“同时间步先分配后释放”事件（跨卡源 GPU 通过 `DeallocEvent(S_v + 1)` 精确延迟释放），与评判器扫描线 100% 一致。
   - **三层银行家快路径**：基于严格上界定理 $H(id, g) \le \text{rem\_s\_total}$ 实现零图遍历 O(1) 局部/GPU-1 放行、惰性 `H_gpu1` 与 Per-GPU 局部快速路径，辅以全局 GPU 1 排空与空闲兜底机制，数学保证 0 OOM、0 死锁。
   - **零堆分配扁平化仿真引擎 + O(1) 惰性派发与精确剪枝**：`rem_in_deg` / `sched_gpu` / `ready` / `live_on_gpu` 全扁平连续数组 + 复用 `MinHeap` + 16 任务块最小显存跳过（`block_min_root`/`block_min_ws`）+ 基于下界 $k_{\text{pri}} \ge P_i$ 的 100% 精确惰性最小堆内核派发（`MinHeap<KCand>`）+ 单调不增 `ws_hold` 收缩 + O(1) 精确下界 Branch-and-Bound 早停（`cur_sum_D + rem_unfinished_cnt * t - sum_unfinished_A + sum_waiting_cp + max(cur_max_C, t) + cur_max_F`），将离线仿真吞吐提升 2×–3×，支持更多轮坐标下降与 SA 迭代。

3. **抗抖动工作集准入控制与 Best-Fit 显存装箱**：
   - 支持动态后缀并行峰值收缩（`suf_par_peak`）与大卡保护 Best-Fit 显存装箱（`gpu_fit_mode=3`），既避免显存抖动又显著降低多卡碎片率；支持按 `suf_par_area` 精确准入资源面积执行 Smith 法则排序（`pri_mode=4`）。

4. **动态关键路径投影 + 在途精确剩余功 + 松弛感知全局内核调度 + 在线自校准微型前瞻**：
   - **在途精确剩余功 SRPT（`inflight_w`）**：通过增量维护 `inflight_fin_sum` 在 $O(1)$ 内精确计入正在运行内核的剩余工时 $\text{inflight\_fin\_sum} - \text{running\_cnt} \cdot t$，避免内核一启动即提前扣减 `rem_work` 导致的优先级失真，并在阶段 2A 坐标下降中自适应择优 $\{0.0, 0.5, 1.0\}$。
   - **动态松弛感知全局内核优先级（Dynamic Slack-Aware Global Kernel Priority）**：实时维护每任务的动态投影完工时刻 `proj_sink`（$\max_{u} (S_u + \text{blevel}[u])$），按精确动态松弛比 $P_i \cdot (1 + \gamma \cdot \text{dyn\_slack\_ratio}(v))$ 跨任务优先推进零松弛关键路径内核，避免宽图非关键分支阻塞其他任务。
   - **尺度不变关键路径重叠 SRPT（`pri_mode=6`: $\text{rem\_work} \cdot (\text{rem\_work}/\text{rem\_cp})^{w_{\text{cp}}}$）、异构资格稀缺度（`elig_frac` / `elig_K`）与根保护装箱（`gpu_fit_mode=4`）**：在不破坏串行链相对 SRPT 序的前提下平滑拉开窄深 DAG 与宽图的优先级，同时支持仅对新任务根保护大卡容量、子内核自由均衡派发（`gpu_fit_mode=4`）。
   - **在线自校准微型前瞻（Online Self-Calibrating Mini-Lookahead）**：在线阶段遇到真实积压时在 `<= 28ms` 预算内对当前真实负载试跑多策略，以 0.7% 迟滞阈值按长周期 `sum_D` 自动选优。
   - **休眠态防抢占 `PREWARM`、精确 `F_cap` 唤醒与 $B=1$ 独占保护**：预热态任务不提前晋升为 `ACTIVE`，在离线仿真循环中于 `arrival + f_cap` 精确唤醒，并在 $B=1, N>40$ 串行单槽在线场景关闭预热以防独占整卡。

5. **全信息离线多策略早停组合 + 顺序贪心坐标下降 + 联合协同双策略 SA + 后置工作集/预热精修**：
   - 当所有 $N$ 个任务全部到达时，基于 `clock()` 精确 CPU 预算控制切换至事件驱动全信息离线优化器：
     - **阶段 1（精确 Branch-and-Bound 策略组合搜索）**：遍历算力/显存/混合/尺度不变关键路径重叠（`pri_mode=6`）/精确准入面积（`pri_mode=4`）+ 高松弛权重等多家族策略，基于精确下界剪枝（同时保留 4.5% 容差内 Top-2 异质优胜策略）大幅压缩大图组合搜索耗时；
     - **阶段 2（顺序贪心坐标下降 + `F_cap` 扫描 + 单槽关键路径快车道）**：基于最新优胜策略执行多维顺序坐标下降（涵盖 `ws_oversub`、`elig_pow`、`pri_mode`、`w_cp`、`kernel_mode`、`slack_weight` 至 `20.0`、`active_bonus` 至 `1.00`、`proj_cp_mode`、`inflight_w`、`gpu_fit_mode` 0–4 / `aggressive_pin` / `allow_split`、`dyn_par_ws` / `use_par_peak` 与二次 `ws_oversub` 精修），随后扫描 `F_cap`（含早停剪枝精修）并对 $\max C_i$ 瓶颈任务启用 1 槽关键路径快车道与定向提权；
     - **阶段 3–4（联合协同双策略早停 SA + 后置 `ws_oversub` & `F_cap` 精修）**：
       - 采用物理尺度不变初温 $T_0 = V \cdot \text{clamp}(0.05 / N_{\text{rem}}, 0.0005, 0.004)$、精确 Metropolis 阈值早停剪枝、实时时间冷却与双策略停滞回跳（Stagnation Reset），并在单次仿真耗时 $>15\text{ms}$ 的大图跳过冗余探针；
       - 联合协同优化 `(task_mult, pref_gpu, f_cap)`：结合动态排序刷新、近/中/长距优先级交换、局部/中距单任务插入（`SA1` & `SA2` 同步支持）、可行显存卡集 `elig_K` 采样与重任务/瓶颈偏向 GPU 偏好扰动、单卡 $K=1$ 近邻微调重定向，以及 `f_cap` 联合退火变异；
       - 通过仿真耗时感知的 `sa2_end` 预留后置精修窗口，在 SA 最优任务序列上依次执行 **Phase 4A 后置 `ws_oversub` 精修（`0.92× / 1.08×`）** 与 **Phase 4 后置 `F_cap` 精修**，最终单次 flush 输出。

6. **超高速交互 I/O**：
   - 使用非阻塞安全的 POSIX `read`/`write` 缓冲与 $O(1)$ 空闲步快速跳过，在 $A_{\max} = 500{,}000$ 场景下用户态 CPU 耗时仅 ~175ms。

---

## 3. 评测结果（本地精确交互判题器 vs 官方基线）

我们在本地构建了完全按照赛题 PDF 规格实现的交互式判题器与扫描线校验器 [`tools/judge.cpp`](tools/judge.cpp)、官方基线 [`tools/baseline.cpp`](tools/baseline.cpp)，以及覆盖全部子任务、拓扑、资源瓶颈与极限规模的 **23 个综合基准测试 + 8 个对抗边界测试**（全部 31/31 通过，0 约束违规）：

| 指标 | 数值 |
| --- | --- |
| 综合基准通过率 | **23 / 23 (100%)** |
| 对抗边界 + 随机模糊压测通过率 | **8 / 8 + 50 / 50 (100%)** |
| 23 题总得分（满分上限 < 46.0） | **35.6764**（较初版 `+0.2544`，23/23 零回退） |
| 平均单题相对得分（基线 = 1.000） | **1.5511** |
| 最低单题得分（轻载测试已达 100.0% 理论最优） | **1.0455**（`ub = 1.0455`） |
| 最高单题得分 | **1.8735**（`10_on_extreme_mem`，`ub = 1.8739`） |
| 极限规模离线（$N=2000, \sum n \approx 30000, K=32, B=32$） | 得分 **1.5240**（`V=18.72M`），CPU **432ms** |
| 极限规模在线（$N=2000, A_{\max} = 500{,}000$） | 得分 **1.0455**（100% 理论最优） |
| 12 题独立验证集（未见种子与 Transformer/MoE 拓扑） | **12 / 12 (100%)**，总分 **17.8666**（较初版 `+0.0986`，0 回退） |
| 35 题合计总得分（23 基准 + 12 独立验证） | **53.5430**（较初版 `+0.3530`，35/35 零回退） |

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

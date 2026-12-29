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
   - **一般 DAG 多启发式最小峰值序**：综合净释放优先、最小输出优先、大输入先释放等拓扑序择优，同时通过最早启动时间 `est[v]` 扫描计算精确并行峰值显存 `par_peak` 与精确显存-时间面积 `mem_area`（准确捕捉 Transformer 残差跨层长生命周期张量）。
   - 预计算 `post_root_H`（启动 root 后的精确排空余量），加速在线准入判断至 $O(1)$。

2. **数学严格无死锁的显存管理（Per-GPU 局部快速路径银行家算法）**：
   - 精确区分“同时间步先分配后释放”事件（跨卡源 GPU 通过 `DeallocEvent(S_v + 1)` 精确延迟释放），与评判器扫描线 100% 一致。
   - **Per-GPU Local Banker's Fast-Path**：单卡发射时仅检查该卡的 3–6 个活跃任务即可 $O(1)$ 判定安全，必要时再回退全局 GPU 1 排空判定；辅以空闲兜底推进机制，数学保证 0 OOM、0 死锁。

3. **抗抖动工作集准入控制（Working-Set Admission Control）**：
   - 解决大规模高并发场景下的“显存抖动（Thrashing）”难题：相比官方基线保守预留整图总张量 `s_total`，本方案按动态收缩的工作集峰值（`seq_peak` / `par_peak`）配合过订阅系数 `ws_oversub` 准入，既实现数倍于基线的并发度，又避免过多半成品任务挤占显存导致吞吐崩塌。

4. **物理量纲自适应调度与多目标权衡**：
   - **在线物理瓶颈自适应**：实时计算集群计算负载时间 $T_{\text{comp}} = \sum W / (K B)$ 与显存面积时间 $T_{\text{mem}} = \sum \text{Area} / \sum M_k$ 之比，自动在计算瓶颈（纯 SRPT）、显存瓶颈（Smith 显存面积优先 + 显存释放速率优先内核序 $(m_{\text{in}} - 0.5 m_{\text{out}})/\tau$）与混合态间切换。
   - **异构 GPU 最佳适配与跨卡并行**：兼顾张量局部性零拷贝复用、大卡保护（Best-Fit）与空闲溢出均衡，在低并发宽图下跨卡拆分并行加速。
   - **状态分离的 `PREWARM` 防饥饿机制**：将仅提前发射 root 以压低 $\max F_i$ 的任务标记为 `PREWARMED`（不享受 `ACTIVE` 优先加成、不占满工作集配额），精确优化 $O(m^2)$ 延迟代价与 $\max F_i$ 收益的平衡点。

5. **全信息离线多策略组合 + 瓶颈驱动模拟退火优化**：
   - 利用交互协议允许提前调度未来时刻 $S > t$ 的特性，当所有 $N$ 个任务全部到达时（对 Subtask 1 在 $t=0$ 立即触发；对在线场景在 $t=A_N$ 触发），立即切换至事件驱动全信息离线优化器：
     - **阶段 1（策略组合搜索）**：基于预排序等待队列在毫秒级遍历多种调度策略（compute SRPT、mem-area Smith's rule、瓶颈 `max`、聚焦活跃上限、树最优序、零跨卡固定、并行峰值零膨胀模式等）；
     - **阶段 2（参数精细扫描）**：围绕最优策略微调 `ws_oversub`、执行 $O(m^2)$ 感知的 `F_cap` 扫描压制 $\max F_i$、并对 $\max C_i$ 瓶颈任务进行定向提权；
     - **阶段 3（瓶颈驱动模拟退火 SA）**：在剩余 CPU 预算内执行近邻优先级交换、makespan 瓶颈提权与异构 GPU 偏好扰动，单次 flush 输出剩余全部决策并结束交互。

6. **超高速交互 I/O**：
   - 使用非阻塞安全的 POSIX `read`/`write` 缓冲与 $O(1)$ 空闲步快速跳过，在 $A_{\max} = 500{,}000$ 场景下用户态 CPU 耗时仅 ~175ms。

---

## 3. 评测结果（本地精确交互判题器 vs 官方基线）

我们在本地构建了完全按照赛题 PDF 规格实现的交互式判题器与扫描线校验器 [`tools/judge.cpp`](tools/judge.cpp)、官方基线 [`tools/baseline.cpp`](tools/baseline.cpp)，以及覆盖全部子任务、拓扑、资源瓶颈与极限规模的 **23 个综合基准测试 + 8 个对抗边界测试**（全部 31/31 通过，0 约束违规）：

| 指标 | 数值 |
| --- | --- |
| 综合基准通过率 | **23 / 23 (100%)** |
| 对抗边界通过率 | **8 / 8 (100%)** |
| 23 题总得分（满分上限 < 46.0） | **35.4381** |
| 平均单题相对得分（基线 = 1.000） | **1.5408** |
| 最低单题得分（轻载测试已达 100.0% 理论最优） | **1.0455**（`ub = 1.0455`） |
| 最高单题得分 | **1.8725**（`10_on_extreme_mem`，`ub = 1.8739`） |
| 极限规模离线（$N=2000, \sum n \approx 30000, K=32, B=32$） | 得分 **1.5015**，CPU **379ms** |
| 极限规模在线（$N=2000, A_{\max} = 500{,}000$） | 得分 **1.0455**（100% 理论最优），User CPU **174ms** |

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

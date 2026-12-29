#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <queue>
#include <string>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#define USE_POSIX_IO 1
#else
#define USE_POSIX_IO 0
#endif

using namespace std;

// ============================================================================
// Fast Interactive I/O (non-blocking pipe safe, minimal syscalls)
// ============================================================================
struct FastIO {
    static constexpr size_t IN_BUF_SZ = 1 << 16;
    char in_buf[IN_BUF_SZ];
    size_t in_pos = 0, in_len = 0;
    string out_buf;

    FastIO() { out_buf.reserve(1 << 16); }

    inline int next_char() {
#if USE_POSIX_IO
        if (in_pos >= in_len) {
            ssize_t r = ::read(STDIN_FILENO, in_buf, IN_BUF_SZ);
            if (r <= 0) return -1;
            in_len = (size_t)r;
            in_pos = 0;
        }
        return (unsigned char)in_buf[in_pos++];
#else
        int c = getchar();
        return (c == EOF) ? -1 : c;
#endif
    }

    template <typename T>
    inline bool read_int(T& x) {
        int c = next_char();
        while (c != -1 && (c <= ' ')) c = next_char();
        if (c == -1) return false;
        bool neg = false;
        if (c == '-') {
            neg = true;
            c = next_char();
        }
        T val = 0;
        while (c >= '0' && c <= '9') {
            val = val * 10 + (c - '0');
            c = next_char();
        }
        x = neg ? -val : val;
        return true;
    }

    inline void write_zero_flush() {
#if USE_POSIX_IO
        ssize_t ignored = ::write(STDOUT_FILENO, "0\n", 2);
        (void)ignored;
#else
        fwrite("0\n", 1, 2, stdout);
        fflush(stdout);
#endif
    }

    inline void append_int(long long v) {
        char tmp[24];
        int n = 0;
        if (v == 0) {
            out_buf.push_back('0');
            return;
        }
        if (v < 0) {
            out_buf.push_back('-');
            v = -v;
        }
        while (v > 0) {
            tmp[n++] = (char)('0' + (v % 10));
            v /= 10;
        }
        while (n > 0) out_buf.push_back(tmp[--n]);
    }

    inline void flush_out() {
        if (out_buf.empty()) return;
#if USE_POSIX_IO
        const char* p = out_buf.data();
        size_t rem = out_buf.size();
        while (rem > 0) {
            ssize_t w = ::write(STDOUT_FILENO, p, rem);
            if (w <= 0) break;
            p += w;
            rem -= (size_t)w;
        }
#else
        fwrite(out_buf.data(), 1, out_buf.size(), stdout);
        fflush(stdout);
#endif
        out_buf.clear();
    }
};

// ============================================================================
// Problem Data Structures & Exact Graph Analysis
// ============================================================================
struct Edge {
    int u, v;
    int s;
};

struct TaskGraph {
    int id = 0;
    long long arrival = 0;
    int n = 0, e = 0;
    int root = 1;
    bool is_tree = false;

    vector<int> tau;            // 1..n
    vector<Edge> edges;         // 0..e-1
    vector<vector<int>> out_e;  // 1..n -> edge indices
    vector<vector<int>> in_e;   // 1..n -> edge indices
    vector<int> in_deg0;        // 1..n initial in-degree
    vector<long long> in_mem;   // 1..n sum of incoming tensor sizes
    vector<long long> out_mem;  // 1..n sum of outgoing tensor sizes
    vector<long long> blevel;   // 1..n longest path (inclusive of tau[v]) to sink
    vector<long long> est;      // 1..n earliest start time (infinite resources)
    vector<long long> node_mem_area; // 1..n portion of true_mem_area credited when v launches
    vector<int> safe_order;     // 0..n-1 valid topological order minimizing sequential peak mem
    vector<int> safe_rank;      // 1..n position in safe_order

    long long total_work = 0;
    long long cp_len = 0;
    long long s_total = 0;
    long long seq_peak = 0;
    long long par_peak = 0;     // exact peak memory under full-parallel earliest-start execution
    long long post_root_H = 0;  // exact drain headroom on same GPU immediately after root is scheduled
    long long mem_area = 0;     // exact earliest-start memory * time area (captures residual skips!)

    void preprocess() {
        out_e.assign(n + 1, {});
        in_e.assign(n + 1, {});
        in_deg0.assign(n + 1, 0);
        in_mem.assign(n + 1, 0);
        out_mem.assign(n + 1, 0);
        s_total = 0;
        for (int i = 0; i < e; ++i) {
            int u = edges[i].u, v = edges[i].v, s = edges[i].s;
            out_e[u].push_back(i);
            in_e[v].push_back(i);
            in_deg0[v]++;
            out_mem[u] += s;
            in_mem[v] += s;
            s_total += s;
        }

        total_work = 0;
        root = 1;
        bool all_in_le1 = true;
        for (int v = 1; v <= n; ++v) {
            total_work += tau[v];
            if (in_deg0[v] == 0) root = v;
            if (in_deg0[v] > 1) all_in_le1 = false;
        }
        is_tree = all_in_le1 && (e == n - 1);

        // Earliest start times & exact critical path bottom-level (1 <= u < v <= n guaranteed)
        est.assign(n + 1, 0);
        for (int u = 1; u <= n; ++u) {
            long long fin_u = est[u] + tau[u];
            for (int ei : out_e[u]) {
                int w = edges[ei].v;
                if (fin_u > est[w]) est[w] = fin_u;
            }
        }
        blevel.assign(n + 1, 0);
        cp_len = 0;
        for (int v = n; v >= 1; --v) {
            long long mx = 0;
            for (int ei : out_e[v]) {
                int w = edges[ei].v;
                if (blevel[w] > mx) mx = blevel[w];
            }
            blevel[v] = tau[v] + mx;
            if (blevel[v] > cp_len) cp_len = blevel[v];
        }

        // Exact earliest-start memory-time area & full-parallel peak memory `par_peak`:
        // Edge (u, v) of size s resides in GPU memory for [est[u], est[v] + tau[v])
        mem_area = 0;
        node_mem_area.assign(n + 1, 0);
        vector<pair<long long, long long>> pevs;
        pevs.reserve(e * 2);
        for (int i = 0; i < e; ++i) {
            int u = edges[i].u, v = edges[i].v;
            long long t_start = est[u];
            long long t_end = est[v] + tau[v];
            long long area = (long long)edges[i].s * (t_end - t_start);
            mem_area += area;
            long long half = area / 2;
            node_mem_area[u] += half;
            node_mem_area[v] += (area - half);
            pevs.push_back({t_start, +edges[i].s});
            pevs.push_back({t_end, -edges[i].s});
        }
        sort(pevs.begin(), pevs.end());
        long long pcur = 0;
        par_peak = 0;
        for (size_t i = 0; i < pevs.size(); ) {
            long long tt = pevs[i].first;
            while (i < pevs.size() && pevs[i].first == tt) {
                pcur += pevs[i].second;
                ++i;
            }
            if (pcur > par_peak) par_peak = pcur;
        }

        compute_safe_order();
        if (par_peak < seq_peak) par_peak = seq_peak;
    }

    long long eval_order_peak(const vector<int>& ord) const {
        long long cur = 0, peak = 0;
        for (int v : ord) {
            long long p = cur + out_mem[v];
            if (p > peak) peak = p;
            cur = p - in_mem[v];
        }
        return peak;
    }

    void compute_safe_order() {
        safe_order.clear();
        safe_order.reserve(n);

        if (is_tree) {
            // Exact Sethi-Ullman / minimum-peak-memory tree pebbling DP
            vector<long long> P(n + 1, 0);
            vector<long long> par_w(n + 1, 0);
            vector<vector<pair<int, long long>>> ch(n + 1);
            for (int i = 0; i < e; ++i) {
                ch[edges[i].u].push_back({edges[i].v, edges[i].s});
                par_w[edges[i].v] = edges[i].s;
            }
            for (int u = n; u >= 1; --u) {
                auto& c = ch[u];
                sort(c.begin(), c.end(), [&](const auto& a, const auto& b) {
                    long long da = P[a.first] - a.second;
                    long long db = P[b.first] - b.second;
                    if (da != db) return da < db;
                    return a.second > b.second;
                });
                long long sum_w = 0;
                for (auto& pr : c) sum_w += pr.second;
                long long best = par_w[u] + sum_w;
                long long rem_w = sum_w;
                for (auto& pr : c) {
                    rem_w -= pr.second;
                    long long cand = P[pr.first] + rem_w;
                    if (cand > best) best = cand;
                }
                P[u] = best;
            }
            vector<int> st;
            st.reserve(n);
            st.push_back(root);
            while (!st.empty()) {
                int u = st.back();
                st.pop_back();
                safe_order.push_back(u);
                const auto& c = ch[u];
                for (int i = (int)c.size() - 1; i >= 0; --i) {
                    st.push_back(c[i].first);
                }
            }
            seq_peak = eval_order_peak(safe_order);
        } else {
            vector<int> best_ord(n);
            iota(best_ord.begin(), best_ord.end(), 1);
            long long best_peak = eval_order_peak(best_ord);

            for (int mode = 0; mode < 3; ++mode) {
                vector<int> deg = in_deg0;
                auto cmp = [&](int a, int b) {
                    if (mode == 0) {
                        long long da = out_mem[a] - in_mem[a];
                        long long db = out_mem[b] - in_mem[b];
                        if (da != db) return da > db;
                        return out_mem[a] > out_mem[b];
                    } else if (mode == 1) {
                        if (out_mem[a] != out_mem[b]) return out_mem[a] > out_mem[b];
                        return in_mem[a] < in_mem[b];
                    } else {
                        bool ra = (out_mem[a] <= in_mem[a]);
                        bool rb = (out_mem[b] <= in_mem[b]);
                        if (ra != rb) return ra < rb;
                        if (in_mem[a] != in_mem[b]) return in_mem[a] < in_mem[b];
                        return out_mem[a] > out_mem[b];
                    }
                };
                priority_queue<int, vector<int>, decltype(cmp)> pq(cmp);
                for (int v = 1; v <= n; ++v) {
                    if (deg[v] == 0) pq.push(v);
                }
                vector<int> ord;
                ord.reserve(n);
                while (!pq.empty()) {
                    int u = pq.top();
                    pq.pop();
                    ord.push_back(u);
                    for (int ei : out_e[u]) {
                        int w = edges[ei].v;
                        if (--deg[w] == 0) pq.push(w);
                    }
                }
                if ((int)ord.size() == n) {
                    long long pk = eval_order_peak(ord);
                    if (pk < best_peak) {
                        best_peak = pk;
                        best_ord.swap(ord);
                    }
                }
            }
            safe_order.swap(best_ord);
            seq_peak = best_peak;
        }

        safe_rank.assign(n + 1, 0);
        for (int i = 0; i < n; ++i) safe_rank[safe_order[i]] = i;

        long long cur = out_mem[root];
        long long peak = cur;
        for (int v : safe_order) {
            if (v == root) continue;
            cur += out_mem[v];
            if (cur > peak) peak = cur;
            cur -= in_mem[v];
        }
        post_root_H = peak - out_mem[root];
    }
};

// ============================================================================
// Scheduling Output Entry & Policy Configuration
// ============================================================================
struct Decision {
    int id;
    int v;
    long long start_t;
    int gpu;
};

struct Policy {
    // Priority scoring mode:
    // 0: linear Smith's rule: w_comp*(rem_work/KB) + w_mem*(rem_mem_area/sum_M) + w_cp*rem_cp + w_peak_cp*(seq_peak/avg_M)*rem_cp
    // 1: pure compute SRPT: rem_work + w_cp * rem_cp
    // 2: bottleneck Smith's rule: max(w_comp * t_comp, w_mem * t_mem) + w_cp * rem_cp
    int pri_mode = 0;
    double w_comp = 1.0;
    double w_mem = 1.0;
    double w_cp = 0.08;
    double w_peak_cp = 0.10;
    double active_bonus = 0.25;
    double ws_oversub = 1.25;
    int max_active = 0;
    bool holdback_slow = false;
    double holdback_ratio = 2.2;
    long long f_cap = 0;
    double f_mem_cap = 0.55;
    int gpu_fit_mode = 0;       // 0: best-fit+ws, 1: least-loaded, 2: largest-free
    int kernel_mode = 0;        // 0: blevel, 1: mem-aware blevel, 2: safe_order, 3: shortest-tau
    double mem_tight_thr = 0.70;
    bool allow_split = true;
    bool aggressive_pin = false;
    bool use_par_peak = false;  // reserve par_peak instead of seq_peak for zero-stall parallel execution!
};

// ============================================================================
// Global Problem Instance
// ============================================================================
struct Instance {
    int N = 0, K = 0, B = 0;
    vector<long long> M; // 1..K
    long long sum_M = 0;
    double inv_KB = 1.0;
    double inv_sum_M = 1.0;
    double inv_avg_M = 1.0;
    vector<TaskGraph> tasks; // 1..N
    int arrived_tasks = 0;
    long long total_kernels_arrived = 0;
    long long sum_work_arrived = 0;
    double sum_mem_area_arrived = 0.0;
    long long sum_cp_arrived = 0;
    long long sum_peak_arrived = 0;
    bool all_trees = true;
};

// ============================================================================
// Exact Runtime / Simulation State
// ============================================================================
struct FinEvent {
    long long t_done; // S + tau
    int id;
    int v;
    int gpu;
    bool operator>(const FinEvent& o) const { return t_done > o.t_done; }
};

struct DeallocEvent {
    long long t_free; // S_v + 1
    int gpu;
    long long bytes;
    bool operator>(const DeallocEvent& o) const { return t_free > o.t_free; }
};

// Task states:
// 0 = WAITING, 1 = PREWARMED (root only), 2 = ACTIVE, 3 = DONE
struct TaskRunState {
    uint8_t state = 0;
    int home_gpu = 1;
    int unscheduled_cnt = 0;
    int running_cnt = 0;
    long long rem_work = 0;
    long long rem_mem_area = 0;
    long long rem_s_total = 0;
    long long ws_hold = 0;
    long long first_start = -1;
    long long max_end = 0;
    long long total_live = 0;
    long long soonest_fin = numeric_limits<long long>::max();
    vector<int> rem_in_deg;
    vector<int8_t> sched_gpu;
    vector<int> ready_kernels;
    vector<long long> live_on_gpu;
    long long H_home = 0;
    long long H_gpu1 = 0;
    bool H_dirty = false;
    bool all_on_home = true;
};

struct SchedulerState {
    const Instance* inst = nullptr;
    int K = 0, B = 0;
    long long scheduled_total = 0;
    long long cur_max_F = 0;
    long long cur_max_C = 0;
    long long cur_sum_D = 0;
    int argmax_C = -1;
    int argmax_F = -1;

    vector<long long> mem_used;    // 1..K
    vector<long long> peak_mem;    // 1..K
    vector<int> running;           // 1..K
    vector<long long> cur_L_gpu;   // 1..K
    vector<long long> ws_reserved; // 1..K
    vector<int> active_on_gpu;     // 1..K
    vector<vector<int>> live_on_home; // 1..K: live tasks whose home_gpu == k (for O(1) local Banker's!)

    vector<TaskRunState> ts;       // 1..N
    vector<int> waiting_tasks;     // state == 0
    vector<int> live_tasks;        // state == 1 or 2
    int active_count = 0;

    priority_queue<FinEvent, vector<FinEvent>, greater<FinEvent>> fin_pq;
    priority_queue<DeallocEvent, vector<DeallocEvent>, greater<DeallocEvent>> dealloc_pq;

    // Offline fast sorted waiting list
    bool offline_sorted_mode = false;
    vector<pair<double, int>> sorted_waiting;
    size_t wait_cursor = 0;

    void init(const Instance* instance) {
        inst = instance;
        K = inst->K;
        B = inst->B;
        scheduled_total = 0;
        cur_max_F = 0;
        cur_max_C = 0;
        cur_sum_D = 0;
        argmax_C = -1;
        argmax_F = -1;
        mem_used.assign(K + 1, 0);
        peak_mem.assign(K + 1, 0);
        running.assign(K + 1, 0);
        cur_L_gpu.assign(K + 1, 0);
        ws_reserved.assign(K + 1, 0);
        active_on_gpu.assign(K + 1, 0);
        live_on_home.assign(K + 1, {});
        ts.resize(inst->N + 1);
        waiting_tasks.clear();
        live_tasks.clear();
        active_count = 0;
        offline_sorted_mode = false;
        sorted_waiting.clear();
        wait_cursor = 0;
    }

    void add_arrived_task(int id) {
        const TaskGraph& g = inst->tasks[id];
        TaskRunState& st = ts[id];
        st.state = 0;
        st.home_gpu = 1;
        st.unscheduled_cnt = g.n;
        st.running_cnt = 0;
        st.rem_work = g.total_work;
        st.rem_mem_area = g.mem_area;
        st.rem_s_total = g.s_total;
        st.ws_hold = 0;
        st.first_start = -1;
        st.max_end = 0;
        st.total_live = 0;
        st.soonest_fin = numeric_limits<long long>::max();
        st.rem_in_deg = g.in_deg0;
        st.sched_gpu.assign(g.n + 1, 0);
        st.ready_kernels.clear();
        st.ready_kernels.push_back(g.root);
        st.live_on_gpu.assign(K + 1, 0);
        st.H_home = g.seq_peak;
        st.H_gpu1 = g.seq_peak;
        st.H_dirty = false;
        st.all_on_home = true;
        waiting_tasks.push_back(id);
    }

    inline void update_ws_hold(int id, long long new_hold) {
        TaskRunState& st = ts[id];
        if (st.ws_hold != new_hold) {
            ws_reserved[st.home_gpu] += (new_hold - st.ws_hold);
            st.ws_hold = new_hold;
        }
    }

    long long compute_H_for_gpu(int id, int g_target, int cand_v = -1, int cand_gpu = -1) const {
        const TaskGraph& tg = inst->tasks[id];
        const TaskRunState& st = ts[id];

        if (st.state == 0 && cand_v == tg.root) {
            return (cand_gpu == g_target) ? tg.post_root_H : tg.seq_peak;
        }

        long long L_on_g = st.live_on_gpu[g_target];
        if (cand_v != -1) {
            for (int ei : tg.in_e[cand_v]) {
                const Edge& e = tg.edges[ei];
                if (st.sched_gpu[e.u] == g_target) L_on_g -= e.s;
            }
            if (cand_gpu == g_target) L_on_g += tg.out_mem[cand_v];
        }

        long long cur = L_on_g;
        long long peak = cur;
        bool check_cross = !(st.all_on_home && st.home_gpu == g_target && (cand_v == -1 || cand_gpu == g_target));

        if (!check_cross) {
            for (int v : tg.safe_order) {
                if (st.sched_gpu[v] != 0 || v == cand_v) continue;
                cur += tg.out_mem[v];
                if (cur > peak) peak = cur;
                cur -= tg.in_mem[v];
            }
        } else {
            for (int v : tg.safe_order) {
                if (st.sched_gpu[v] != 0 || v == cand_v) continue;
                long long alloc = tg.out_mem[v];
                for (int ei : tg.in_e[v]) {
                    const Edge& e = tg.edges[ei];
                    int u_gpu = (e.u == cand_v) ? cand_gpu : (int)st.sched_gpu[e.u];
                    if (u_gpu != 0 && u_gpu != g_target) alloc += e.s;
                }
                cur += alloc;
                if (cur > peak) peak = cur;
                cur -= tg.in_mem[v];
            }
        }
        return peak - L_on_g;
    }

    inline void ensure_H(int id) {
        TaskRunState& st = ts[id];
        if (!st.H_dirty) return;
        st.H_home = compute_H_for_gpu(id, st.home_gpu);
        if (st.home_gpu == 1) {
            st.H_gpu1 = st.H_home;
        } else {
            st.H_gpu1 = compute_H_for_gpu(id, 1);
        }
        st.H_dirty = false;
        // Dynamically tighten ws_hold to exact remaining peak memory on home_gpu!
        if (st.state == 2) {
            long long exact_peak = st.live_on_gpu[st.home_gpu] + st.H_home;
            if (exact_peak < st.ws_hold) {
                update_ws_hold(id, exact_peak);
            }
        }
    }

    // Ultra-fast, 100% mathematically exact Banker's Algorithm deadlock-freedom check!
    // Uses Per-GPU Local Drain Fast-Path (O(tasks_on_gpu) ~ 3..6 ops!) before global fallback!
    bool is_banker_safe(int cand_id, int cand_v, int cand_gpu) {
        const TaskGraph& ctg = inst->tasks[cand_id];
        const TaskRunState& cst = ts[cand_id];

        if (cst.unscheduled_cnt == 1) return true;

        int touched_gpus[65];
        long long touched_delta[65];
        int n_touched = 0;

        auto add_touch = [&](int g, long long d) {
            if (d == 0) return;
            for (int i = 0; i < n_touched; ++i) {
                if (touched_gpus[i] == g) {
                    touched_delta[i] += d;
                    return;
                }
            }
            touched_gpus[n_touched] = g;
            touched_delta[n_touched] = d;
            n_touched++;
        };
        add_touch(cand_gpu, ctg.out_mem[cand_v]);
        for (int ei : ctg.in_e[cand_v]) {
            const Edge& e = ctg.edges[ei];
            add_touch(cst.sched_gpu[e.u], -e.s);
        }

        // Quick feasibility check on touched GPUs
        for (int i = 0; i < n_touched; ++i) {
            int g = touched_gpus[i];
            if (cur_L_gpu[g] + touched_delta[i] > inst->M[g]) return false;
        }

        int c_home = (cst.state == 0) ? cand_gpu : cst.home_gpu;
        long long c_H_home = compute_H_for_gpu(cand_id, c_home, cand_v, cand_gpu);

        // PER-GPU LOCAL FAST-PATH!
        // If no GPU OTHER than `cand_gpu` had its live memory increased (i.e. all touched_delta[g] <= 0 for g != cand_gpu),
        // AND all live tasks with home == cand_gpu (plus cand_id if c_home == cand_gpu) can drain locally on cand_gpu alone:
        // Then draining them first frees ALL their memory on cand_gpu (and >=0 on all other GPUs),
        // leaving every remaining task with >= as much free memory as in the prior (already Banker-safe!) state -> 100% SAFE!
        bool only_cand_inc = (c_home == cand_gpu);
        long long delta_on_cand = 0;
        if (only_cand_inc) {
            for (int i = 0; i < n_touched; ++i) {
                if (touched_gpus[i] == cand_gpu) delta_on_cand = touched_delta[i];
                else if (touched_delta[i] > 0) { only_cand_inc = false; break; }
            }
        }
        if (only_cand_inc) {
            long long f_local = inst->M[cand_gpu] - (cur_L_gpu[cand_gpu] + delta_on_cand);
            const auto& loc = live_on_home[cand_gpu];
            // Check if cand_id + all tasks in loc drain on cand_gpu alone!
            struct LocItem { long long H; long long L; };
            static LocItem lbuf[256];
            int nl = 0;
            bool overflow = ((int)loc.size() + 2 >= 256);
            if (!overflow) {
                auto add_loc = [&](long long hh, long long ll) {
                    if (f_local >= hh) {
                        f_local += ll;
                    } else {
                        lbuf[nl++] = {hh, ll};
                    }
                };
                long long c_L = cst.live_on_gpu[cand_gpu] + delta_on_cand;
                add_loc(c_H_home, c_L);
                for (int id : loc) {
                    if (id == cand_id) continue;
                    ensure_H(id);
                    add_loc(ts[id].H_home, ts[id].live_on_gpu[cand_gpu]);
                }
                if (nl == 0) return true;
                // Sort the few remaining local items by H ascending and drain
                for (int i = 1; i < nl; ++i) {
                    LocItem x = lbuf[i];
                    int j = i - 1;
                    while (j >= 0 && lbuf[j].H > x.H) {
                        lbuf[j + 1] = lbuf[j];
                        j--;
                    }
                    lbuf[j + 1] = x;
                }
                bool local_ok = true;
                for (int i = 0; i < nl; ++i) {
                    if (f_local >= lbuf[i].H) f_local += lbuf[i].L;
                    else { local_ok = false; break; }
                }
                if (local_ok) return true;
            }
        }

        // Global exact Banker's check (fallback when cross-GPU evacuation via GPU 1 is needed!)
        long long free_mem[65];
        for (int k = 1; k <= K; ++k) {
            free_mem[k] = inst->M[k] - cur_L_gpu[k];
        }
        for (int i = 0; i < n_touched; ++i) {
            free_mem[touched_gpus[i]] -= touched_delta[i];
            if (free_mem[touched_gpus[i]] < 0) return false;
        }

        long long c_H_gpu1 = (c_home == 1) ? c_H_home : compute_H_for_gpu(cand_id, 1, cand_v, cand_gpu);
        bool cand_is_new = (cst.state == 0);
        int p = (int)live_tasks.size();
        if (p == 0 && cand_is_new) {
            return (free_mem[c_home] >= c_H_home) || (free_mem[1] >= c_H_gpu1);
        }

        struct DrainItem {
            int id;
            int home;
            long long H_home;
            long long H_gpu1;
            long long key;
            bool done;
        };
        static vector<DrainItem> items;
        items.clear();
        items.reserve(p + (cand_is_new ? 1 : 0));

        auto push_or_drain = [&](int id, int home, long long hh, long long h1) {
            if (free_mem[home] >= hh || free_mem[1] >= h1) {
                const TaskRunState& st = ts[id];
                if (id == cand_id) {
                    for (int k = 1; k <= K; ++k) free_mem[k] += st.live_on_gpu[k];
                    for (int i = 0; i < n_touched; ++i) free_mem[touched_gpus[i]] += touched_delta[i];
                } else {
                    for (int k = 1; k <= K; ++k) {
                        if (st.live_on_gpu[k] > 0) free_mem[k] += st.live_on_gpu[k];
                    }
                }
            } else {
                items.push_back({id, home, hh, h1, min(hh, h1), false});
            }
        };

        push_or_drain(cand_id, c_home, c_H_home, c_H_gpu1);
        for (int id : live_tasks) {
            if (id == cand_id) continue;
            ensure_H(id);
            const TaskRunState& st = ts[id];
            push_or_drain(id, st.home_gpu, st.H_home, st.H_gpu1);
        }

        if (items.empty()) return true;

        sort(items.begin(), items.end(), [](const DrainItem& a, const DrainItem& b) {
            return a.key < b.key;
        });

        int remaining = (int)items.size();
        bool progress = true;
        while (remaining > 0 && progress) {
            progress = false;
            for (auto& it : items) {
                if (it.done) continue;
                if (free_mem[it.home] >= it.H_home || free_mem[1] >= it.H_gpu1) {
                    it.done = true;
                    remaining--;
                    progress = true;
                    const TaskRunState& st = ts[it.id];
                    if (it.id == cand_id) {
                        for (int k = 1; k <= K; ++k) free_mem[k] += st.live_on_gpu[k];
                        for (int i = 0; i < n_touched; ++i) free_mem[touched_gpus[i]] += touched_delta[i];
                    } else {
                        for (int k = 1; k <= K; ++k) {
                            if (st.live_on_gpu[k] > 0) free_mem[k] += st.live_on_gpu[k];
                        }
                    }
                }
            }
        }
        return remaining == 0;
    }

    void advance_to(long long launch_t) {
        while (!dealloc_pq.empty() && dealloc_pq.top().t_free <= launch_t) {
            DeallocEvent ev = dealloc_pq.top();
            dealloc_pq.pop();
            mem_used[ev.gpu] -= ev.bytes;
        }
        while (!fin_pq.empty() && fin_pq.top().t_done <= launch_t) {
            FinEvent ev = fin_pq.top();
            fin_pq.pop();
            running[ev.gpu]--;
            const TaskGraph& tg = inst->tasks[ev.id];
            mem_used[ev.gpu] -= tg.in_mem[ev.v];
            TaskRunState& st = ts[ev.id];
            st.running_cnt--;
            if (st.running_cnt == 0) {
                st.soonest_fin = numeric_limits<long long>::max();
            }
            for (int ei : tg.out_e[ev.v]) {
                int w = tg.edges[ei].v;
                if (--st.rem_in_deg[w] == 0) {
                    st.ready_kernels.push_back(w);
                }
            }
        }
        for (int k = 1; k <= K; ++k) {
            peak_mem[k] = mem_used[k];
        }
    }

    void commit_launch(int id, int v, int gpu, long long launch_t, vector<Decision>& out_decs,
                       bool as_prewarm = false, bool use_par_peak = false) {
        const TaskGraph& tg = inst->tasks[id];
        TaskRunState& st = ts[id];

        long long alloc_on_gpu = tg.out_mem[v];
        for (int ei : tg.in_e[v]) {
            const Edge& e = tg.edges[ei];
            int ug = st.sched_gpu[e.u];
            if (ug != gpu) {
                alloc_on_gpu += e.s;
                dealloc_pq.push({launch_t + 1, ug, e.s});
            }
        }
        peak_mem[gpu] += alloc_on_gpu;
        mem_used[gpu] += alloc_on_gpu;

        running[gpu]++;
        long long t_done = launch_t + tg.tau[v];
        fin_pq.push({t_done, id, v, gpu});
        st.running_cnt++;
        if (t_done < st.soonest_fin) st.soonest_fin = t_done;

        for (int ei : tg.in_e[v]) {
            const Edge& e = tg.edges[ei];
            int ug = st.sched_gpu[e.u];
            st.live_on_gpu[ug] -= e.s;
            st.total_live -= e.s;
            cur_L_gpu[ug] -= e.s;
            st.rem_s_total -= e.s;
        }
        if (tg.out_mem[v] > 0) {
            st.live_on_gpu[gpu] += tg.out_mem[v];
            st.total_live += tg.out_mem[v];
            cur_L_gpu[gpu] += tg.out_mem[v];
        }
        st.rem_mem_area -= tg.node_mem_area[v];
        if (st.rem_mem_area < 0) st.rem_mem_area = 0;

        st.sched_gpu[v] = (int8_t)gpu;
        st.unscheduled_cnt--;
        st.rem_work -= tg.tau[v];
        st.H_dirty = true;

        if (st.first_start == -1) {
            st.first_start = launch_t;
            long long Fi = launch_t - tg.arrival;
            if (Fi > cur_max_F) {
                cur_max_F = Fi;
                argmax_F = id;
            }
        }
        long long end_v = t_done - 1;
        if (end_v > st.max_end) st.max_end = end_v;

        if (st.state == 0) {
            st.home_gpu = gpu;
            st.all_on_home = true;
            if (!offline_sorted_mode) {
                for (size_t i = 0; i < waiting_tasks.size(); ++i) {
                    if (waiting_tasks[i] == id) {
                        waiting_tasks[i] = waiting_tasks.back();
                        waiting_tasks.pop_back();
                        break;
                    }
                }
            }
            if (st.unscheduled_cnt > 0) {
                if (as_prewarm) {
                    st.state = 1;
                    update_ws_hold(id, tg.out_mem[v]);
                } else {
                    st.state = 2;
                    active_count++;
                    active_on_gpu[gpu]++;
                    long long base_pk = use_par_peak ? tg.par_peak : tg.seq_peak;
                    update_ws_hold(id, min(base_pk, st.rem_s_total));
                }
                live_tasks.push_back(id);
                live_on_home[gpu].push_back(id);
            } else {
                st.state = 3;
            }
        } else {
            if (gpu != st.home_gpu) st.all_on_home = false;
            if (st.state == 1 && !as_prewarm) {
                st.state = 2;
                active_count++;
                active_on_gpu[st.home_gpu]++;
            }
            if (st.unscheduled_cnt == 0) {
                if (st.state == 2) {
                    active_count--;
                    active_on_gpu[st.home_gpu]--;
                }
                update_ws_hold(id, 0);
                st.state = 3;
                for (size_t i = 0; i < live_tasks.size(); ++i) {
                    if (live_tasks[i] == id) {
                        live_tasks[i] = live_tasks.back();
                        live_tasks.pop_back();
                        break;
                    }
                }
                auto& lh = live_on_home[st.home_gpu];
                for (size_t i = 0; i < lh.size(); ++i) {
                    if (lh[i] == id) {
                        lh[i] = lh.back();
                        lh.pop_back();
                        break;
                    }
                }
            } else if (st.state == 2) {
                long long base_pk = use_par_peak ? tg.par_peak : tg.seq_peak;
                long long new_ws = max(st.live_on_gpu[st.home_gpu], min(base_pk, st.rem_s_total));
                update_ws_hold(id, new_ws);
            }
        }

        if (st.state == 3) {
            cur_sum_D += (st.max_end - tg.arrival);
            if (st.max_end > cur_max_C) {
                cur_max_C = st.max_end;
                argmax_C = id;
            }
        }

        scheduled_total++;
        out_decs.push_back({id, v, launch_t, gpu});
    }

    long long next_event_time() const {
        long long nxt = numeric_limits<long long>::max();
        if (!fin_pq.empty()) nxt = min(nxt, fin_pq.top().t_done);
        if (!dealloc_pq.empty()) nxt = min(nxt, dealloc_pq.top().t_free);
        return nxt;
    }

    double task_priority(int id, const Policy& pol, const vector<double>* mult = nullptr) const {
        const TaskGraph& tg = inst->tasks[id];
        const TaskRunState& st = ts[id];
        double rem_cp = 0.0;
        for (int v : st.ready_kernels) {
            if ((double)tg.blevel[v] > rem_cp) rem_cp = (double)tg.blevel[v];
        }
        if (rem_cp == 0.0) rem_cp = (double)tg.cp_len;

        double score = 0.0;
        if (pol.pri_mode == 1) {
            score = (double)st.rem_work + pol.w_cp * rem_cp;
        } else if (pol.pri_mode == 2) {
            double t_comp = (double)st.rem_work * inst->inv_KB;
            double t_mem = (double)st.rem_mem_area * inst->inv_sum_M;
            score = max(pol.w_comp * t_comp, pol.w_mem * t_mem) + pol.w_cp * rem_cp;
        } else {
            double t_comp = (double)st.rem_work * inst->inv_KB;
            double t_mem = (double)st.rem_mem_area * inst->inv_sum_M;
            double t_peak_cp = ((double)tg.seq_peak * inst->inv_avg_M) * rem_cp;
            score = pol.w_comp * t_comp + pol.w_mem * t_mem + pol.w_cp * rem_cp + pol.w_peak_cp * t_peak_cp;
        }
        if (score < 1e-6) score = 1e-6;

        if (st.state == 2) {
            score *= pol.active_bonus;
        }
        if (mult && !mult->empty()) {
            score *= (*mult)[id];
        }
        return score;
    }

    int pick_gpu(int id, int v, const Policy& pol, bool check_banker, int pref_gpu = 0, bool enforce_ws = true) {
        const TaskGraph& tg = inst->tasks[id];
        const TaskRunState& st = ts[id];

        long long reuse[65];
        for (int k = 1; k <= K; ++k) reuse[k] = 0;
        for (int ei : tg.in_e[v]) {
            const Edge& e = tg.edges[ei];
            reuse[st.sched_gpu[e.u]] += e.s;
        }
        long long total_in = tg.in_mem[v];
        long long out_m = tg.out_mem[v];

        bool entering_active = enforce_ws && (st.state == 0 || st.state == 1) && (pol.ws_oversub > 0.0);
        long long base_pk = pol.use_par_peak ? tg.par_peak : tg.seq_peak;
        long long needed_ws = min(base_pk, st.rem_s_total);

        int cands[65];
        double cscores[65];
        int nc = 0;

        for (int k = 1; k <= K; ++k) {
            if (running[k] >= B) continue;
            if (!pol.allow_split && st.state != 0 && k != st.home_gpu && inst->M[st.home_gpu] >= tg.seq_peak) continue;
            if (!pol.allow_split && st.state == 0 && inst->M[k] < tg.seq_peak && k != 1) continue;
            long long extra_alloc = out_m + (total_in - reuse[k]);
            if (peak_mem[k] + extra_alloc > inst->M[k]) continue;

            if (entering_active) {
                long long add_ws = (st.state == 1 && k == st.home_gpu) ? max(0LL, needed_ws - st.ws_hold) : needed_ws;
                long long cap_ws = (long long)(pol.ws_oversub * (double)inst->M[k]);
                if (active_on_gpu[k] > 0 && ws_reserved[k] + add_ws > cap_ws) continue;
                if (active_on_gpu[k] == 0 && inst->M[k] < tg.seq_peak && k != 1) continue;
            }

            bool fits_home = (st.state != 0) || (inst->M[k] >= tg.seq_peak);
            double free_after = (double)(inst->M[k] - peak_mem[k] - extra_alloc);
            double util_mem = (double)(peak_mem[k] + extra_alloc) / (double)max(1LL, inst->M[k]);
            double util_ws = (double)(ws_reserved[k] + (st.state == 0 ? needed_ws : 0)) / (double)max(1LL, inst->M[k]);
            double util_run = (double)(running[k] + 1) / (double)B;

            double sc = 0.0;
            if (total_in > 0) {
                sc += 55.0 * ((double)reuse[k] / (double)total_in);
            }
            if (st.state != 0 && k == st.home_gpu) {
                sc += (pol.aggressive_pin ? 45.0 : 14.0);
            }
            if (pref_gpu == k) {
                sc += 28.0;
            }
            if (!fits_home) {
                sc -= 80.0;
            }
            if (pol.gpu_fit_mode == 0) {
                double cap_excess = (double)max(0LL, inst->M[k] - tg.seq_peak) / (double)max(1LL, inst->M[1]);
                sc -= 24.0 * cap_excess;
                sc -= 22.0 * util_ws;
                sc -= 22.0 * util_run;
                sc -= 12.0 * util_mem;
            } else if (pol.gpu_fit_mode == 1) {
                sc -= 42.0 * util_run;
                sc -= 16.0 * util_ws;
                sc -= 10.0 * util_mem;
            } else {
                sc += 22.0 * (free_after / (double)max(1LL, inst->M[1]));
                sc -= 20.0 * util_run;
            }
            sc += 0.01 * k;

            cands[nc] = k;
            cscores[nc] = sc;
            nc++;
        }

        if (nc == 0) return -1;

        for (int i = 1; i < nc; ++i) {
            int cg = cands[i];
            double cs = cscores[i];
            int j = i - 1;
            while (j >= 0 && cscores[j] < cs) {
                cands[j + 1] = cands[j];
                cscores[j + 1] = cscores[j];
                j--;
            }
            cands[j + 1] = cg;
            cscores[j + 1] = cs;
        }

        for (int i = 0; i < nc; ++i) {
            int k = cands[i];
            if (!check_banker || is_banker_safe(id, v, k)) {
                return k;
            }
        }
        return -1;
    }

    inline bool has_waiting_tasks() const {
        if (offline_sorted_mode) return wait_cursor < sorted_waiting.size();
        return !waiting_tasks.empty();
    }

    inline void advance_wait_cursor() {
        while (wait_cursor < sorted_waiting.size() && ts[sorted_waiting[wait_cursor].second].state != 0) {
            wait_cursor++;
        }
    }

    void dispatch_at(long long launch_t, const Policy& pol, vector<Decision>& out_decs,
                     const vector<double>* task_mult = nullptr,
                     const vector<int>* pref_gpu = nullptr) {
        if (offline_sorted_mode) advance_wait_cursor();

        int total_free_slots = 0;
        long long max_free_gpu = 0;
        for (int k = 1; k <= K; ++k) {
            int fs = B - running[k];
            total_free_slots += fs;
            if (fs > 0) max_free_gpu = max(max_free_gpu, inst->M[k] - peak_mem[k]);
        }
        if (total_free_slots == 0) return;
        if (live_tasks.empty() && !has_waiting_tasks()) return;

        // Phase 0: Targeted F_cap PREWARM (runs BEFORE Phase 1 so it works even on B=1 / B=2!)
        if (pol.f_cap > 0 && has_waiting_tasks()) {
            static vector<int> urgent_roots;
            urgent_roots.clear();
            if (offline_sorted_mode) {
                for (size_t i = wait_cursor; i < sorted_waiting.size(); ++i) {
                    int id = sorted_waiting[i].second;
                    if (ts[id].state != 0) continue;
                    if ((launch_t - inst->tasks[id].arrival) >= pol.f_cap) {
                        if (inst->tasks[id].out_mem[inst->tasks[id].root] <= max_free_gpu) {
                            urgent_roots.push_back(id);
                            if (urgent_roots.size() >= 64) break;
                        }
                    }
                }
            } else {
                for (int id : waiting_tasks) {
                    if ((launch_t - inst->tasks[id].arrival) >= pol.f_cap) {
                        if (inst->tasks[id].out_mem[inst->tasks[id].root] <= max_free_gpu) {
                            urgent_roots.push_back(id);
                        }
                    }
                }
            }
            if (!urgent_roots.empty()) {
                sort(urgent_roots.begin(), urgent_roots.end(), [&](int a, int b) {
                    if (inst->tasks[a].arrival != inst->tasks[b].arrival)
                        return inst->tasks[a].arrival < inst->tasks[b].arrival;
                    return inst->tasks[a].out_mem[inst->tasks[a].root] < inst->tasks[b].out_mem[inst->tasks[b].root];
                });
                int launched_pw = 0;
                int max_pw = max(1, min(total_free_slots, max(2, K)));
                for (int id : urgent_roots) {
                    if (total_free_slots <= 0 || launched_pw >= max_pw) break;
                    const TaskGraph& tg = inst->tasks[id];
                    int r = tg.root;
                    long long cur_max_free = 0;
                    for (int k = 1; k <= K; ++k) {
                        if (running[k] < B) cur_max_free = max(cur_max_free, inst->M[k] - peak_mem[k]);
                    }
                    if ((double)tg.out_mem[r] <= pol.f_mem_cap * (double)cur_max_free) {
                        int g = pick_gpu(id, r, pol, true, 0, false);
                        if (g != -1) {
                            ts[id].ready_kernels.clear();
                            commit_launch(id, r, g, launch_t, out_decs, true);
                            total_free_slots--;
                            launched_pw++;
                        }
                    }
                }
                if (offline_sorted_mode) advance_wait_cursor();
            }
        }

        if (total_free_slots <= 0) return;

        max_free_gpu = 0;
        long long max_ws_avail = 0;
        bool any_empty_gpu = false;
        for (int k = 1; k <= K; ++k) {
            if (running[k] < B) {
                max_free_gpu = max(max_free_gpu, inst->M[k] - peak_mem[k]);
                if (active_on_gpu[k] == 0) any_empty_gpu = true;
                long long cap_ws = (pol.ws_oversub > 0.0) ? (long long)(pol.ws_oversub * (double)inst->M[k]) : inst->M[k];
                max_ws_avail = max(max_ws_avail, cap_ws - ws_reserved[k]);
            }
        }

        static vector<pair<double, int>> cand_tasks;
        cand_tasks.clear();
        for (int id : live_tasks) {
            if (!ts[id].ready_kernels.empty()) {
                cand_tasks.push_back({task_priority(id, pol, task_mult), id});
            }
        }
        bool can_admit_new = (pol.max_active == 0 || active_count < pol.max_active);
        if (can_admit_new && has_waiting_tasks()) {
            if (offline_sorted_mode) {
                int added_w = 0;
                int max_w_probe = min(total_free_slots + 24, 96);
                for (size_t i = wait_cursor; i < sorted_waiting.size() && added_w < max_w_probe; ++i) {
                    int id = sorted_waiting[i].second;
                    if (ts[id].state != 0) continue;
                    const TaskGraph& tg = inst->tasks[id];
                    if (tg.out_mem[tg.root] > max_free_gpu) continue;
                    if (pol.ws_oversub > 0.0 && !any_empty_gpu && tg.seq_peak > max_ws_avail) continue;
                    cand_tasks.push_back(sorted_waiting[i]);
                    added_w++;
                }
            } else {
                for (int id : waiting_tasks) {
                    const TaskGraph& tg = inst->tasks[id];
                    if (tg.out_mem[tg.root] > max_free_gpu) continue;
                    if (pol.ws_oversub > 0.0 && !any_empty_gpu && tg.seq_peak > max_ws_avail) continue;
                    cand_tasks.push_back({task_priority(id, pol, task_mult), id});
                }
            }
        }
        sort(cand_tasks.begin(), cand_tasks.end());

        long long tot_used = 0;
        for (int k = 1; k <= K; ++k) tot_used += peak_mem[k];
        bool mem_tight = ((double)tot_used * inst->inv_sum_M) >= pol.mem_tight_thr;

        long long hp_unlock_wait = numeric_limits<long long>::max();
        double hp_active_pri = numeric_limits<double>::max();
        if (pol.holdback_slow && active_count > 0) {
            for (int id : live_tasks) {
                const TaskRunState& st = ts[id];
                if (st.state == 2 && st.running_cnt > 0 && st.unscheduled_cnt > 0) {
                    double pri = task_priority(id, pol, task_mult);
                    if (pri < hp_active_pri) hp_active_pri = pri;
                    if (st.soonest_fin > launch_t) {
                        long long dt = st.soonest_fin - launch_t;
                        if (dt < hp_unlock_wait) hp_unlock_wait = dt;
                    }
                }
            }
        }

        int consec_wait_fail = 0;
        for (const auto& pr : cand_tasks) {
            if (total_free_slots <= 0) break;
            int id = pr.second;
            TaskRunState& st = ts[id];
            if (st.ready_kernels.empty()) continue;

            if (pol.max_active > 0 && st.state != 2 && active_count >= pol.max_active) continue;
            if (st.state == 0 && consec_wait_fail >= 14) continue;

            const TaskGraph& tg = inst->tasks[id];

            if (pol.holdback_slow && st.state != 2 && active_count > 0 &&
                total_free_slots <= max(K, 4) &&
                hp_unlock_wait < numeric_limits<long long>::max() &&
                pr.first > hp_active_pri * 2.2) {
                int v0 = st.ready_kernels[0];
                if ((double)tg.tau[v0] > pol.holdback_ratio * (double)hp_unlock_wait) continue;
            }

            if (st.ready_kernels.size() > 1) {
                sort(st.ready_kernels.begin(), st.ready_kernels.end(), [&](int a, int b) {
                    if (pol.kernel_mode == 4) {
                        // Smith's rule for memory-time bloat minimization:
                        // Highest net memory-release rate (in_mem - 0.5*out_mem) / tau first!
                        double ra = ((double)tg.in_mem[a] - 0.5 * (double)tg.out_mem[a]) / (double)max(1, tg.tau[a]);
                        double rb = ((double)tg.in_mem[b] - 0.5 * (double)tg.out_mem[b]) / (double)max(1, tg.tau[b]);
                        if (fabs(ra - rb) > 1e-9) return ra > rb;
                        return tg.blevel[a] > tg.blevel[b];
                    }
                    if (mem_tight || pol.kernel_mode == 1) {
                        long long da = tg.out_mem[a] - tg.in_mem[a];
                        long long db = tg.out_mem[b] - tg.in_mem[b];
                        bool rel_a = (da <= 0);
                        bool rel_b = (db <= 0);
                        if (rel_a != rel_b) return rel_a > rel_b;
                        if (mem_tight && da != db) return da < db;
                    }
                    if (pol.kernel_mode == 2) {
                        return tg.safe_rank[a] < tg.safe_rank[b];
                    }
                    if (pol.kernel_mode == 3) {
                        if (tg.tau[a] != tg.tau[b]) return tg.tau[a] < tg.tau[b];
                    }
                    if (tg.blevel[a] != tg.blevel[b]) return tg.blevel[a] > tg.blevel[b];
                    long long da = tg.out_mem[a] - tg.in_mem[a];
                    long long db = tg.out_mem[b] - tg.in_mem[b];
                    return da < db;
                });
            }

            bool was_waiting = (st.state == 0);
            bool launched_any = false;
            int pg = (pref_gpu && !pref_gpu->empty()) ? (*pref_gpu)[id] : 0;

            vector<int> still_ready;
            for (size_t idx = 0; idx < st.ready_kernels.size(); ++idx) {
                int v = st.ready_kernels[idx];
                if (total_free_slots <= 0) {
                    still_ready.push_back(v);
                    continue;
                }
                int g = pick_gpu(id, v, pol, true, pg, true);
                if (g != -1) {
                    commit_launch(id, v, g, launch_t, out_decs, false, pol.use_par_peak);
                    total_free_slots--;
                    launched_any = true;
                    tot_used = 0;
                    for (int k = 1; k <= K; ++k) tot_used += peak_mem[k];
                    mem_tight = ((double)tot_used * inst->inv_sum_M) >= pol.mem_tight_thr;
                } else {
                    still_ready.push_back(v);
                }
            }
            st.ready_kernels.swap(still_ready);

            if (was_waiting) {
                if (launched_any) consec_wait_fail = 0;
                else consec_wait_fail++;
            }
        }

        // Phase 2: Guaranteed deadlock-free progress fallback if ALL GPUs are completely idle!
        bool any_running = false;
        for (int k = 1; k <= K; ++k) {
            if (running[k] > 0) { any_running = true; break; }
        }
        if (offline_sorted_mode) advance_wait_cursor();
        if (!any_running && (!live_tasks.empty() || has_waiting_tasks())) {
            bool launched_fb = false;
            int best_live = -1;
            int best_drain_g = -1;
            for (int id : live_tasks) {
                ensure_H(id);
                const TaskRunState& st = ts[id];
                int drain_g = -1;
                if (inst->M[st.home_gpu] - peak_mem[st.home_gpu] >= st.H_home) drain_g = st.home_gpu;
                else if (inst->M[1] - peak_mem[1] >= st.H_gpu1) drain_g = 1;
                if (drain_g != -1) {
                    if (best_live == -1 ||
                        (st.state > ts[best_live].state) ||
                        (st.state == ts[best_live].state && st.rem_work < ts[best_live].rem_work)) {
                        best_live = id;
                        best_drain_g = drain_g;
                    }
                }
            }
            if (best_live != -1) {
                TaskRunState& st = ts[best_live];
                const TaskGraph& tg = inst->tasks[best_live];
                for (int v : tg.safe_order) {
                    if (st.sched_gpu[v] == 0) {
                        for (size_t i = 0; i < st.ready_kernels.size(); ++i) {
                            if (st.ready_kernels[i] == v) {
                                st.ready_kernels[i] = st.ready_kernels.back();
                                st.ready_kernels.pop_back();
                                break;
                            }
                        }
                        commit_launch(best_live, v, best_drain_g, launch_t, out_decs, false);
                        launched_fb = true;
                        break;
                    }
                }
            }
            if (!launched_fb && has_waiting_tasks()) {
                int best_id = -1;
                if (offline_sorted_mode) {
                    for (size_t i = wait_cursor; i < sorted_waiting.size(); ++i) {
                        int id = sorted_waiting[i].second;
                        if (ts[id].state != 0) continue;
                        if (peak_mem[1] + inst->tasks[id].out_mem[inst->tasks[id].root] <= inst->M[1]) {
                            best_id = id;
                            break;
                        }
                    }
                } else {
                    for (int id : waiting_tasks) {
                        const TaskGraph& tg = inst->tasks[id];
                        if (peak_mem[1] + tg.out_mem[tg.root] <= inst->M[1]) {
                            if (best_id == -1 || tg.total_work < inst->tasks[best_id].total_work) {
                                best_id = id;
                            }
                        }
                    }
                }
                if (best_id != -1) {
                    const TaskGraph& tg = inst->tasks[best_id];
                    ts[best_id].ready_kernels.clear();
                    commit_launch(best_id, tg.root, 1, launch_t, out_decs, false);
                }
            }
        }
    }

    long long simulate_to_completion(long long start_launch_t, const Policy& pol,
                                     vector<Decision>& out_decs,
                                     const vector<double>* task_mult = nullptr,
                                     const vector<int>* pref_gpu = nullptr) {
        out_decs.clear();
        offline_sorted_mode = true;
        sorted_waiting.clear();
        sorted_waiting.reserve(waiting_tasks.size());
        for (int id : waiting_tasks) {
            if (ts[id].state == 0) {
                sorted_waiting.push_back({task_priority(id, pol, task_mult), id});
            }
        }
        sort(sorted_waiting.begin(), sorted_waiting.end());
        wait_cursor = 0;

        long long t = start_launch_t;
        long long target = inst->total_kernels_arrived;
        while (scheduled_total < target) {
            advance_to(t);
            dispatch_at(t, pol, out_decs, task_mult, pref_gpu);
            if (scheduled_total >= target) break;

            long long nxt = next_event_time();
            if (nxt == numeric_limits<long long>::max()) {
                t++;
            } else if (nxt > t) {
                t = nxt;
            } else {
                t++;
            }
        }
        return cur_sum_D + cur_max_C + cur_max_F;
    }
};

// ============================================================================
// Offline Multi-Strategy Portfolio + Fine Sweep + Bottleneck-Driven SA
// ============================================================================
static vector<Decision> optimize_offline(const SchedulerState& base_state, long long start_launch_t,
                                         double budget_ms) {
    auto t0 = chrono::steady_clock::now();
    auto elapsed_ms = [&]() -> double {
        return chrono::duration<double, milli>(chrono::steady_clock::now() - t0).count();
    };

    const Instance* inst = base_state.inst;
    int K = inst->K;
    int N = inst->N;

    // Detect compute-vs-memory dominance from exact physical ratio!
    double avg_t_comp = (double)inst->sum_work_arrived * inst->inv_KB;
    double avg_t_mem = (double)inst->sum_mem_area_arrived * inst->inv_sum_M;
    bool mem_dom = (avg_t_mem > 0.9 * avg_t_comp);

    // Order portfolio so the most promising policies for THIS instance's regime run FIRST!
    vector<Policy> portfolio;
    if (mem_dom) {
        // Memory-area dominated regime:
        // Test par_peak zero-bloat admission + seq_peak admission + kernel_mode 1/4/2!
        portfolio.push_back({0, 0.05, 1.0, 0.02, 0.05, 0.20, 1.00, 0, false, 2.2, 0, 0.55, 0, 1, 0.60, false, true, true});
        portfolio.push_back({0, 0.05, 1.0, 0.02, 0.05, 0.20, 1.15, 0, false, 2.2, 0, 0.55, 0, 4, 0.60, true, true, true});
        portfolio.push_back({0, 0.05, 1.0, 0.02, 0.05, 0.20, 1.00, 0, false, 2.2, 0, 0.55, 0, 1, 0.60, false, true, false});
        portfolio.push_back({0, 0.05, 1.0, 0.02, 0.05, 0.20, 1.20, 0, false, 2.2, 0, 0.55, 0, 4, 0.58, true, true, false});
        portfolio.push_back({0, 0.05, 1.0, 0.02, 0.05, 0.20, 1.45, 0, false, 2.2, 0, 0.55, 0, 1, 0.62, true, false, false});
        portfolio.push_back({0, 0.05, 1.0, 0.02, 0.05, 0.15, 0.90, 0, false, 2.2, 0, 0.55, 0, 2, 0.55, false, true, false});
        portfolio.push_back({2, 1.0, 1.0, 0.05, 0.0, 0.20, 1.15, 0, false, 2.2, 0, 0.55, 0, 4, 0.62, true, false, true});
        portfolio.push_back({0, 0.10, 1.0, 0.02, 0.15, 0.20, 1.90, 0, false, 2.2, 0, 0.55, 0, 4, 0.65, true, false, false});
        portfolio.push_back({1, 1.0, 0.0, 0.05, 0.0, 0.25, 1.35, 0, false, 2.2, 0, 0.55, 0, 0, 0.70, true, false, false});
        portfolio.push_back({1, 1.0, 0.0, 0.05, 0.0, 0.20, 0.0, 0, false, 2.2, 0, 0.55, 0, 0, 0.72, true, false, false});
    } else {
        // Compute / mixed regime:
        portfolio.push_back({1, 1.0, 0.0, 0.05, 0.0, 0.25, 1.50, 0, false, 2.2, 0, 0.55, 0, 0, 0.72, true, false, false});
        portfolio.push_back({2, 1.0, 1.0, 0.05, 0.0, 0.25, 1.50, 0, false, 2.2, 0, 0.55, 0, 0, 0.72, true, false, false});
        portfolio.push_back({1, 1.0, 0.0, 0.05, 0.0, 0.15, 0.0, 0, false, 2.2, 0, 0.55, 0, 0, 0.75, true, false, false});
        portfolio.push_back({1, 1.0, 0.0, 0.05, 0.0, 0.10, 1.40, max(2, K), true, 2.0, 0, 0.55, 1, 0, 0.75, true, false, false});
        portfolio.push_back({1, 1.0, 0.0, 0.05, 0.0, 0.05, 1.40, max(1, K / 2), true, 1.8, 0, 0.55, 1, 0, 0.75, true, false, false});
        portfolio.push_back({1, 1.0, 0.0, 0.05, 0.0, 0.05, 1.20, 1, false, 2.0, 0, 0.55, 1, 0, 0.72, true, false, false});
        portfolio.push_back({0, 0.15, 1.0, 0.05, 0.20, 0.20, 1.15, 0, false, 2.2, 0, 0.55, 0, 4, 0.60, true, true, true});
        portfolio.push_back({0, 0.4, 0.9, 0.10, 0.35, 0.20, 1.25, 0, false, 2.2, 0, 0.50, 0, 2, 0.58, true, true, false});
        portfolio.push_back({0, 0.5, 1.0, 0.10, 0.25, 0.20, 1.05, 0, false, 2.2, 0, 0.50, 0, 4, 0.60, false, true, true});
        portfolio.push_back({1, 1.0, 0.0, 0.45, 0.0, 0.30, 1.80, 0, false, 2.2, 0, 0.55, 1, 0, 0.75, true, false, false});
        portfolio.push_back({1, 1.0, 0.0, 0.05, 0.0, 0.20, 2.20, 0, false, 2.2, 0, 0.55, 2, 3, 0.72, true, false, false});
    }

    long long best_V = numeric_limits<long long>::max();
    long long best_sumD = 0, best_maxC = 0, best_maxF = 0;
    int best_argC = -1;
    Policy best_pol = portfolio[0];
    vector<Decision> best_decs;
    vector<Decision> cur_decs;
    cur_decs.reserve((size_t)(inst->total_kernels_arrived - base_state.scheduled_total + 16));

    for (size_t i = 0; i < portfolio.size(); ++i) {
        if (i > 0 && elapsed_ms() > budget_ms * 0.55) break;
        SchedulerState sim = base_state;
        long long V = sim.simulate_to_completion(start_launch_t, portfolio[i], cur_decs);
        if (V < best_V) {
            best_V = V;
            best_sumD = sim.cur_sum_D;
            best_maxC = sim.cur_max_C;
            best_maxF = sim.cur_max_F;
            best_argC = sim.argmax_C;
            best_pol = portfolio[i];
            best_decs.swap(cur_decs);
        }
    }

    // Phase 2A: Fine-tune ws_oversub & gpu_fit_mode around best_pol!
    if (elapsed_ms() < budget_ms * 0.68) {
        double base_ws = best_pol.ws_oversub;
        vector<double> ws_cands;
        if (base_ws > 0.0) {
            ws_cands = {max(0.85, base_ws * 0.80), base_ws * 1.25, base_ws * 1.60};
        } else {
            ws_cands = {1.3, 2.0, 3.2};
        }
        for (double wc : ws_cands) {
            if (elapsed_ms() > budget_ms * 0.72) break;
            Policy p = best_pol;
            p.ws_oversub = wc;
            SchedulerState sim = base_state;
            long long V = sim.simulate_to_completion(start_launch_t, p, cur_decs);
            if (V < best_V) {
                best_V = V;
                best_sumD = sim.cur_sum_D;
                best_maxC = sim.cur_max_C;
                best_maxF = sim.cur_max_F;
                best_argC = sim.argmax_C;
                best_pol = p;
                best_decs.swap(cur_decs);
            }
        }
    }

    // Phase 2B: Smart O(m^2)-aware F_cap sweep
    if (best_maxF > 15 && (double)best_maxF > 0.003 * (double)best_V && elapsed_ms() < budget_ms * 0.80) {
        static const double fracs[] = {0.82, 0.66, 0.50, 0.34, 0.18, 0.06};
        long long orig_maxF = best_maxF;
        for (double fr : fracs) {
            if (elapsed_ms() > budget_ms * 0.83) break;
            long long cand_fcap = max(1LL, (long long)(fr * (double)orig_maxF));
            if (cand_fcap <= base_state.cur_max_F) continue;
            Policy p = best_pol;
            p.f_cap = cand_fcap;
            p.f_mem_cap = 0.60;
            SchedulerState sim = base_state;
            long long V = sim.simulate_to_completion(start_launch_t, p, cur_decs);
            if (V < best_V) {
                best_V = V;
                best_sumD = sim.cur_sum_D;
                best_maxC = sim.cur_max_C;
                best_maxF = sim.cur_max_F;
                best_argC = sim.argmax_C;
                best_pol = p;
                best_decs.swap(cur_decs);
            }
        }
    }

    vector<int> rem_ids;
    rem_ids.reserve(N);
    for (int id = 1; id <= N; ++id) {
        if (base_state.ts[id].state != 3) rem_ids.push_back(id);
    }
    if (rem_ids.empty() || elapsed_ms() > budget_ms * 0.88) {
        return best_decs;
    }

    vector<double> best_mult(N + 1, 1.0);
    vector<int> best_pref_gpu(N + 1, 0);

    // Phase 2C: Targeted max_C promotion
    if ((double)best_maxC > 0.01 * (double)best_V && best_argC >= 1 && best_argC <= N && elapsed_ms() < budget_ms * 0.86) {
        static const double promos[] = {0.5, 0.2};
        for (double pm : promos) {
            if (elapsed_ms() > budget_ms * 0.88) break;
            vector<double> try_mult = best_mult;
            try_mult[best_argC] *= pm;
            SchedulerState sim = base_state;
            long long V = sim.simulate_to_completion(start_launch_t, best_pol, cur_decs, &try_mult, &best_pref_gpu);
            if (V < best_V) {
                best_V = V;
                best_sumD = sim.cur_sum_D;
                best_maxC = sim.cur_max_C;
                best_maxF = sim.cur_max_F;
                best_argC = sim.argmax_C;
                best_mult.swap(try_mult);
                best_decs.swap(cur_decs);
            }
        }
    }

    // Phase 3: Bottleneck-Driven Simulated Annealing on task priorities & GPU preferences
    if (elapsed_ms() < budget_ms * 0.92) {
        double t_probe = elapsed_ms();
        SchedulerState probe = base_state;
        probe.simulate_to_completion(start_launch_t, best_pol, cur_decs, &best_mult, &best_pref_gpu);
        double sim_ms = max(0.2, elapsed_ms() - t_probe);

        int max_iters = (int)((budget_ms - elapsed_ms()) / (sim_ms * 1.15));
        max_iters = min(max_iters, 350);

        uint64_t rng = 0x9e3779b97f4a7c15ULL ^ ((uint64_t)N * 2654435761ULL) ^ ((uint64_t)best_V);
        auto next_u64 = [&]() -> uint64_t {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            return rng * 2685821657736338717ULL;
        };
        auto rand_01 = [&]() -> double {
            return (double)(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        };

        vector<int> ranked = rem_ids;
        sort(ranked.begin(), ranked.end(), [&](int a, int b) {
            return base_state.task_priority(a, best_pol, &best_mult) <
                   base_state.task_priority(b, best_pol, &best_mult);
        });

        vector<double> cur_mult = best_mult;
        vector<int> cur_pref = best_pref_gpu;
        long long cur_V = best_V;
        int cur_argC = best_argC;

        double T0 = max(1.0, (double)best_V * 0.005);
        double T1 = max(0.1, (double)best_V * 0.0001);

        for (int iter = 0; iter < max_iters; ++iter) {
            if (elapsed_ms() + sim_ms * 1.12 > budget_ms) break;
            double frac = (double)iter / (double)max(1, max_iters);
            double temp = T0 * pow(T1 / T0, frac);

            vector<double> cand_mult = cur_mult;
            vector<int> cand_pref = cur_pref;

            uint64_t r = next_u64() % 100;
            if (r < 55 && ranked.size() >= 2) {
                size_t idx = next_u64() % (ranked.size() - 1);
                size_t dist = 1 + (next_u64() % min<size_t>(6, ranked.size() - 1 - idx));
                int a = ranked[idx];
                int b = ranked[idx + dist];
                double pa = base_state.task_priority(a, best_pol, &cand_mult);
                double pb = base_state.task_priority(b, best_pol, &cand_mult);
                if (pa > 1e-9 && pb > 1e-9) {
                    double ratio = pb / pa;
                    cand_mult[a] = max(0.05, min(20.0, cand_mult[a] * ratio * 1.04));
                    cand_mult[b] = max(0.05, min(20.0, cand_mult[b] / ratio * 0.96));
                }
            } else if (r < 72 && cur_argC >= 1 && cur_argC <= N) {
                double f = 0.40 + 0.45 * rand_01();
                cand_mult[cur_argC] = max(0.05, cand_mult[cur_argC] * f);
            } else if (r < 85 && K > 1) {
                int id = rem_ids[next_u64() % rem_ids.size()];
                cand_pref[id] = (int)(next_u64() % (K + 1));
            } else {
                int km = 1 + (int)(next_u64() % min<size_t>(4, rem_ids.size()));
                for (int m = 0; m < km; ++m) {
                    int id = rem_ids[next_u64() % rem_ids.size()];
                    double f = exp((rand_01() - 0.5) * 0.85);
                    cand_mult[id] = max(0.05, min(20.0, cand_mult[id] * f));
                }
            }

            SchedulerState sim = base_state;
            long long V = sim.simulate_to_completion(start_launch_t, best_pol, cur_decs, &cand_mult, &cand_pref);
            long long delta = V - cur_V;
            if (delta <= 0 || rand_01() < exp(-(double)delta / temp)) {
                cur_V = V;
                cur_mult.swap(cand_mult);
                cur_pref.swap(cand_pref);
                cur_argC = sim.argmax_C;
                if (V < best_V) {
                    best_V = V;
                    best_sumD = sim.cur_sum_D;
                    best_maxC = sim.cur_max_C;
                    best_maxF = sim.cur_max_F;
                    best_argC = sim.argmax_C;
                    best_mult = cur_mult;
                    best_pref_gpu = cur_pref;
                    best_decs.swap(cur_decs);
                }
            }
        }
    }

    (void)best_sumD;
    return best_decs;
}

// ============================================================================
// Main Interactive Loop
// ============================================================================
int main() {
    FastIO io;
    Instance inst;
    if (!io.read_int(inst.N)) return 0;
    io.read_int(inst.K);
    io.read_int(inst.B);
    inst.M.resize(inst.K + 1);
    inst.sum_M = 0;
    for (int k = 1; k <= inst.K; ++k) {
        io.read_int(inst.M[k]);
        inst.sum_M += inst.M[k];
    }
    inst.inv_KB = 1.0 / (double)max(1, inst.K * inst.B);
    inst.inv_sum_M = 1.0 / (double)max(1LL, inst.sum_M);
    inst.inv_avg_M = (double)inst.K / (double)max(1LL, inst.sum_M);
    inst.tasks.resize(inst.N + 1);

    SchedulerState state;
    state.init(&inst);

    Policy online_pol;
    online_pol.pri_mode = 1;
    online_pol.w_comp = 1.0;
    online_pol.w_mem = 1.0;
    online_pol.w_cp = 0.40;
    online_pol.w_peak_cp = 0.15;
    online_pol.active_bonus = 0.45;
    online_pol.ws_oversub = 2.20;
    online_pol.max_active = 0;
    online_pol.holdback_slow = false;
    online_pol.holdback_ratio = 2.0;
    online_pol.f_cap = 0;
    online_pol.f_mem_cap = 0.35;
    online_pol.gpu_fit_mode = 0;
    online_pol.kernel_mode = 0;
    online_pol.mem_tight_thr = 0.72;
    online_pol.allow_split = true;
    online_pol.aggressive_pin = false;

    if (inst.B == 1) {
        online_pol.max_active = max(1, inst.K / 2);
        online_pol.active_bonus = 0.08;
        online_pol.holdback_slow = true;
        online_pol.holdback_ratio = 1.8;
    }

    vector<Decision> step_decs;
    step_decs.reserve(256);

    long long t;
    int n_in;
    long long next_ev = numeric_limits<long long>::max();
    bool has_pending_work = false;

    while (io.read_int(t) && io.read_int(n_in)) {
        if (n_in == 0 && (t + 1) < next_ev && !has_pending_work) {
            io.write_zero_flush();
            continue;
        }

        for (int i = 0; i < n_in; ++i) {
            int id, n, e;
            io.read_int(id);
            io.read_int(n);
            io.read_int(e);
            TaskGraph& tg = inst.tasks[id];
            tg.id = id;
            tg.arrival = t;
            tg.n = n;
            tg.e = e;
            tg.tau.resize(n + 1);
            for (int v = 1; v <= n; ++v) io.read_int(tg.tau[v]);
            tg.edges.resize(e);
            for (int j = 0; j < e; ++j) {
                io.read_int(tg.edges[j].u);
                io.read_int(tg.edges[j].v);
                io.read_int(tg.edges[j].s);
            }
            tg.preprocess();
            if (!tg.is_tree) inst.all_trees = false;
            inst.arrived_tasks++;
            inst.total_kernels_arrived += n;
            inst.sum_work_arrived += tg.total_work;
            inst.sum_mem_area_arrived += (double)tg.mem_area;
            inst.sum_cp_arrived += tg.cp_len;
            inst.sum_peak_arrived += tg.seq_peak;
            state.add_arrived_task(id);
            has_pending_work = true;
        }

        // All N tasks arrived -> full offline multi-strategy + F_cap + SA optimization!
        if (inst.arrived_tasks == inst.N) {
            long long rem_k = inst.total_kernels_arrived - state.scheduled_total;
            double budget_ms = 420.0;
            if (t > 200000) budget_ms = 50.0;
            else if (t > 20000) budget_ms = 220.0;
            else if (t > 0) budget_ms = 320.0;
            if (rem_k <= 30) budget_ms = min(budget_ms, 20.0);

            vector<Decision> final_decs = optimize_offline(state, t + 1, budget_ms);
            io.append_int((long long)final_decs.size());
            io.out_buf.push_back('\n');
            for (const auto& d : final_decs) {
                io.append_int(d.id);
                io.out_buf.push_back(' ');
                io.append_int(d.v);
                io.out_buf.push_back(' ');
                io.append_int(d.start_t);
                io.out_buf.push_back(' ');
                io.append_int(d.gpu);
                io.out_buf.push_back('\n');
            }
            io.flush_out();
            break;
        }

        // Physics-based online regime auto-adaptation (compute-bound vs memory-bound!)
        if (inst.arrived_tasks >= 3 && inst.B > 1) {
            double tc = (double)inst.sum_work_arrived * inst.inv_KB;
            double tm = (double)inst.sum_mem_area_arrived * inst.inv_sum_M;
            double ratio = tm / max(1e-6, tc);
            if (ratio > 1.25) {
                // Memory-area dominated regime!
                online_pol.pri_mode = 0;
                online_pol.w_comp = 0.08;
                online_pol.w_mem = 1.0;
                online_pol.w_cp = 0.03;
                online_pol.w_peak_cp = 0.08;
                online_pol.active_bonus = 0.22;
                online_pol.ws_oversub = 1.15;
                online_pol.kernel_mode = 4;
                online_pol.aggressive_pin = true;
            } else if (ratio > 0.65) {
                // Mixed compute + memory regime
                online_pol.pri_mode = 2;
                online_pol.w_comp = 1.0;
                online_pol.w_mem = 1.0;
                online_pol.w_cp = 0.15;
                online_pol.active_bonus = 0.35;
                online_pol.ws_oversub = 1.70;
                online_pol.kernel_mode = 0;
                online_pol.aggressive_pin = false;
            } else {
                // Compute-bound regime
                online_pol.pri_mode = 1;
                online_pol.w_cp = 0.35;
                online_pol.active_bonus = 0.42;
                online_pol.ws_oversub = 2.40;
                online_pol.kernel_mode = 0;
                online_pol.aggressive_pin = false;
            }
        }

        // Adaptive online anti-starvation F_cap
        if (inst.arrived_tasks > 0) {
            long long avg_cp = max(10LL, inst.sum_cp_arrived / inst.arrived_tasks);
            if (inst.N <= 30) {
                online_pol.f_cap = max(avg_cp / 3, state.cur_max_F);
                online_pol.f_mem_cap = 0.45;
            } else if (inst.N <= 150) {
                online_pol.f_cap = max(avg_cp, (long long)(1.15 * (double)state.cur_max_F));
                online_pol.f_mem_cap = 0.30;
            } else {
                online_pol.f_cap = max(avg_cp * 2, (long long)(1.25 * (double)state.cur_max_F));
                online_pol.f_mem_cap = 0.22;
            }
        }

        long long launch_t = t + 1;
        state.advance_to(launch_t);
        step_decs.clear();
        state.dispatch_at(launch_t, online_pol, step_decs);

        if (step_decs.empty()) {
            io.write_zero_flush();
        } else {
            io.append_int((long long)step_decs.size());
            io.out_buf.push_back('\n');
            for (const auto& d : step_decs) {
                io.append_int(d.id);
                io.out_buf.push_back(' ');
                io.append_int(d.v);
                io.out_buf.push_back(' ');
                io.append_int(d.start_t);
                io.out_buf.push_back(' ');
                io.append_int(d.gpu);
                io.out_buf.push_back('\n');
            }
            io.flush_out();
        }

        next_ev = state.next_event_time();
        has_pending_work = false;
    }

    return 0;
}

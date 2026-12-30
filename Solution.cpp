#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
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

struct MinAreaDinic {
    struct E { int to, nxt; long long cap; };
    vector<int> head, lvl, it, q;
    vector<E> edges;
    void reset(int n, int max_e) {
        head.assign(n, -1);
        lvl.resize(n);
        it.resize(n);
        q.reserve(n);
        edges.clear();
        edges.reserve(max_e * 2);
    }
    inline void add(int u, int v, long long c) {
        edges.push_back({v, head[u], c});
        head[u] = (int)edges.size() - 1;
        edges.push_back({u, head[v], 0});
        head[v] = (int)edges.size() - 1;
    }
    bool bfs(int s, int t) {
        fill(lvl.begin(), lvl.end(), -1);
        q.clear();
        lvl[s] = 0;
        q.push_back(s);
        for (size_t qi = 0; qi < q.size(); ++qi) {
            int u = q[qi];
            for (int ei = head[u]; ei != -1; ei = edges[ei].nxt) {
                if (edges[ei].cap > 0 && lvl[edges[ei].to] < 0) {
                    lvl[edges[ei].to] = lvl[u] + 1;
                    q.push_back(edges[ei].to);
                }
            }
        }
        return lvl[t] >= 0;
    }
    long long dfs(int u, int t, long long f) {
        if (u == t || f == 0) return f;
        for (int& ei = it[u]; ei != -1; ei = edges[ei].nxt) {
            if (edges[ei].cap > 0 && lvl[edges[ei].to] == lvl[u] + 1) {
                long long pushed = dfs(edges[ei].to, t, min(f, edges[ei].cap));
                if (pushed > 0) {
                    edges[ei].cap -= pushed;
                    edges[ei ^ 1].cap += pushed;
                    return pushed;
                }
            }
        }
        return 0;
    }
    void maxflow(int s, int t) {
        while (bfs(s, t)) {
            it = head;
            while (dfs(s, t, (1LL << 55)) > 0) {}
        }
    }
};

struct TaskGraph {
    int id = 0;
    long long arrival = 0;
    int n = 0, e = 0;
    int root = 1;
    int prewarm_root = 1;
    int safe_first = 1;
    long long min_root_out = 0;
    vector<int> roots;
    bool is_tree = false;
    bool lp_computed = false;
    bool lp_has_shift = false;

    vector<int> tau;            // 1..n
    vector<Edge> edges;         // 0..e-1
    vector<vector<int>> out_e;  // 1..n -> edge indices
    vector<vector<int>> in_e;   // 1..n -> edge indices
    vector<int> in_deg0;        // 1..n initial in-degree
    vector<long long> in_mem;   // 1..n sum of incoming tensor sizes
    vector<long long> out_mem;  // 1..n sum of outgoing tensor sizes
    vector<long long> blevel;   // 1..n longest path (inclusive of tau[v]) to sink
    vector<long long> est;      // 1..n earliest start time (infinite resources)
    vector<long long> x_lp;     // 1..n exact min-memory-area start times (fixed CP horizon)
    vector<long long> lp_tail;  // 1..n cp_len - x_lp[v]
    vector<long long> static_slack; // 1..n cp_len - (est[v] + blevel[v])
    vector<long long> suf_par_peak; // 1..n max ASAP live memory at any t >= est[v]
    vector<long long> lp_suf_par_peak; // 1..n max LP-schedule live memory at any t >= x_lp[v]
    vector<long long> node_mem_area; // 1..n portion of true_mem_area credited when v launches
    struct SafeNode {
        int v;
        long long out_m;
        long long in_m;
        long long suf_out;
        long long suf_alloc;
    };
    vector<int> safe_order;     // 0..n-1 valid topological order minimizing sequential peak mem
    vector<SafeNode> safe_nodes;
    vector<int> safe_rank;      // 1..n position in safe_order

    long long total_work = 0;
    long long cp_len = 0;
    long long s_total = 0;
    long long seq_peak = 0;
    long long par_peak = 0;     // exact peak memory under full-parallel earliest-start execution
    long long lp_par_peak = 0;  // exact peak memory under LP min-area execution
    long long avg_mem = 0;      // mem_area / max(1, cp_len)
    long long lp_avg_mem = 0;   // lp_mem_area / max(1, cp_len)
    long long post_root_H = 0;  // exact drain headroom on same GPU immediately after root is scheduled
    long long mem_area = 0;     // exact earliest-start memory * time area (captures residual skips!)
    long long lp_mem_area = 0;  // exact LP-schedule memory * time area
    long long suf_par_area = 0; // exact integral of suf_par_peak(t) over [0, cp_len] (admission-budget area!)
    long long lp_suf_par_area = 0; // exact integral of lp_suf_par_peak(t) over [0, cp_len]
    double elig_frac = 1.0;     // fraction of total cluster memory on GPUs with M[k] >= seq_peak
    int elig_K = 1;             // largest k with M[k] >= seq_peak (since M[1..K] is non-increasing)
    int node_off = 0;           // offset in global flat arrays
    int blk_node_off = 0;       // offset in rem_in_{home,g1}_flat (only allocated when n_blks > 0!)
    int blk_off = 0;            // offset in blk_{home,g1}
    int n_blks = 0;             // ceil(n / 16) when 64 <= n <= 1024, else 0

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
        roots.clear();
        bool all_in_le1 = true;
        for (int v = 1; v <= n; ++v) {
            total_work += tau[v];
            if (in_deg0[v] == 0) roots.push_back(v);
            if (in_deg0[v] > 1) all_in_le1 = false;
        }
        if (roots.empty()) roots.push_back(1);
        root = roots[0];
        prewarm_root = roots[0];
        min_root_out = out_mem[prewarm_root];
        for (int r : roots) {
            if (out_mem[r] < min_root_out) {
                min_root_out = out_mem[r];
                prewarm_root = r;
            }
        }
        is_tree = all_in_le1 && (e == n - 1) && (roots.size() == 1);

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
        static_slack.assign(n + 1, 0);
        for (int v = 1; v <= n; ++v) {
            long long sl = cp_len - (est[v] + blevel[v]);
            static_slack[v] = (sl > 0) ? sl : 0;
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
        vector<pair<long long, long long>> prof;
        prof.reserve(pevs.size() / 2 + 1);
        for (size_t i = 0; i < pevs.size(); ) {
            long long tt = pevs[i].first;
            while (i < pevs.size() && pevs[i].first == tt) {
                pcur += pevs[i].second;
                ++i;
            }
            prof.push_back({tt, pcur});
            if (pcur > par_peak) par_peak = pcur;
        }
        // Suffix max of ASAP memory profile for dynamic par_peak shrinking + exact suf_par_area!
        vector<long long> prof_suf(prof.size(), 0);
        long long smx = 0;
        for (size_t i = prof.size(); i-- > 0; ) {
            if (prof[i].second > smx) smx = prof[i].second;
            prof_suf[i] = smx;
        }
        suf_par_area = 0;
        for (size_t i = 0; i + 1 < prof.size(); ++i) {
            suf_par_area += prof_suf[i] * (prof[i + 1].first - prof[i].first);
        }
        if (suf_par_area < mem_area) suf_par_area = mem_area;
        suf_par_peak.assign(n + 1, 0);
        for (int v = 1; v <= n; ++v) {
            auto it = lower_bound(prof.begin(), prof.end(), make_pair(est[v], -1LL));
            if (it != prof.end()) {
                suf_par_peak[v] = prof_suf[(size_t)(it - prof.begin())];
            }
        }

        // Defer exact Min-Area LP until lazily requested by offline mem_dom / LP-exec probes
        // (ZERO CPU overhead on online streams and compute-bound Phase 1!).
        x_lp = est;
        lp_tail.assign(n + 1, 0);
        for (int v = 1; v <= n; ++v) lp_tail[v] = cp_len - est[v];
        lp_computed = (is_tree || e == 0);
        lp_has_shift = false;

        compute_safe_order();
        if (par_peak < seq_peak) par_peak = seq_peak;
        avg_mem = mem_area / max(1LL, cp_len);

        lp_mem_area = mem_area;
        lp_par_peak = par_peak;
        lp_suf_par_area = suf_par_area;
        lp_suf_par_peak = suf_par_peak;
        lp_avg_mem = avg_mem;
    }

    void ensure_lp() {
        if (lp_computed) return;
        lp_computed = true;
        if (is_tree || e == 0) return;
        vector<long long> lst(n + 1);
        for (int v = 1; v <= n; ++v) lst[v] = cp_len - blevel[v];
        if (n <= 160) {
            static MinAreaDinic din;
            const long long INF_LP = (1LL << 52);
            int max_iters = min(n, 32);
            for (int iter = 0; iter < max_iters; ++iter) {
                int SRC = 0, SNK = n + 1;
                din.reset(n + 2, n + e + 2);
                long long pos_sum = 0;
                for (int v = 1; v <= n; ++v) {
                    if (x_lp[v] >= lst[v]) {
                        din.add(v, SNK, INF_LP);
                    } else {
                        long long gain = out_mem[v] - in_mem[v];
                        if (gain > 0) { din.add(SRC, v, gain); pos_sum += gain; }
                        else if (gain < 0) din.add(v, SNK, -gain);
                    }
                }
                if (pos_sum == 0) break;
                for (const auto& ed : edges) {
                    if (x_lp[ed.v] - x_lp[ed.u] == tau[ed.u]) din.add(ed.u, ed.v, INF_LP);
                }
                din.maxflow(SRC, SNK);
                int cntS = 0;
                for (int v = 1; v <= n; ++v) if (din.lvl[v] >= 0) cntS++;
                if (cntS == 0) break;
                long long delta = INF_LP;
                for (int v = 1; v <= n; ++v) {
                    if (din.lvl[v] >= 0) delta = min(delta, lst[v] - x_lp[v]);
                }
                for (const auto& ed : edges) {
                    if (din.lvl[ed.u] >= 0 && din.lvl[ed.v] < 0) {
                        delta = min(delta, x_lp[ed.v] - x_lp[ed.u] - tau[ed.u]);
                    }
                }
                if (delta <= 0 || delta >= INF_LP) break;
                for (int v = 1; v <= n; ++v) {
                    if (din.lvl[v] >= 0) x_lp[v] += delta;
                }
            }
        } else {
            for (int v = n; v >= 1; --v) {
                if (out_mem[v] <= in_mem[v]) continue;
                long long latest = lst[v];
                for (int ei : out_e[v]) latest = min(latest, x_lp[edges[ei].v] - tau[v]);
                if (latest > x_lp[v]) x_lp[v] = latest;
            }
        }
        lp_has_shift = false;
        for (int v = 1; v <= n; ++v) {
            lp_tail[v] = cp_len - x_lp[v];
            if (out_mem[v] > in_mem[v] && x_lp[v] > est[v]) lp_has_shift = true;
        }
        if (lp_has_shift) {
            lp_mem_area = 0;
            vector<pair<long long, long long>> lpevs;
            lpevs.reserve(e * 2);
            for (int i = 0; i < e; ++i) {
                int u = edges[i].u, v = edges[i].v;
                long long ts = x_lp[u], te = x_lp[v] + tau[v];
                lp_mem_area += (long long)edges[i].s * (te - ts);
                lpevs.push_back({ts, +edges[i].s});
                lpevs.push_back({te, -edges[i].s});
            }
            sort(lpevs.begin(), lpevs.end());
            long long pcur = 0;
            lp_par_peak = 0;
            vector<pair<long long, long long>> lprof;
            lprof.reserve(lpevs.size() / 2 + 1);
            for (size_t i = 0; i < lpevs.size(); ) {
                long long tt = lpevs[i].first;
                while (i < lpevs.size() && lpevs[i].first == tt) {
                    pcur += lpevs[i].second;
                    ++i;
                }
                lprof.push_back({tt, pcur});
                if (pcur > lp_par_peak) lp_par_peak = pcur;
            }
            vector<long long> lpsuf(lprof.size(), 0);
            long long smx = 0;
            for (size_t i = lprof.size(); i-- > 0; ) {
                if (lprof[i].second > smx) smx = lprof[i].second;
                lpsuf[i] = smx;
            }
            lp_suf_par_area = 0;
            for (size_t i = 0; i + 1 < lprof.size(); ++i) {
                lp_suf_par_area += lpsuf[i] * (lprof[i + 1].first - lprof[i].first);
            }
            if (lp_suf_par_area < lp_mem_area) lp_suf_par_area = lp_mem_area;
            lp_suf_par_peak.assign(n + 1, 0);
            for (int v = 1; v <= n; ++v) {
                auto it = lower_bound(lprof.begin(), lprof.end(), make_pair(x_lp[v], -1LL));
                if (it != lprof.end()) lp_suf_par_peak[v] = lpsuf[(size_t)(it - lprof.begin())];
            }
            if (lp_par_peak < seq_peak) lp_par_peak = seq_peak;
            lp_avg_mem = lp_mem_area / max(1LL, cp_len);
        }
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
            // Exact O(n log n) Abdel-Wahab & Kameda (1978) / Monma-Sidney globally optimal
            // interleaved minimum-peak-memory order on rooted out-trees!
            if (n == 1) {
                safe_order.push_back(root);
                seq_peak = 0;
            } else {
                vector<int> parent(n + 1, 0);
                for (int i = 0; i < e; ++i) parent[edges[i].v] = edges[i].u;
                vector<int> dsu(n + 1), tail(n + 1), nxt(n + 1, 0), ver(n + 1, 0);
                vector<uint8_t> alive(n + 1, 1);
                vector<long long> H(n + 1, 0), D(n + 1, 0);
                for (int v = 1; v <= n; ++v) {
                    dsu[v] = v;
                    tail[v] = v;
                    H[v] = out_mem[v];
                    D[v] = out_mem[v] - in_mem[v];
                }
                auto find_dsu = [&](int x) {
                    int r = x;
                    while (dsu[r] != r) r = dsu[r];
                    while (dsu[x] != r) { int p = dsu[x]; dsu[x] = r; x = p; }
                    return r;
                };
                struct TreeBlockKey {
                    uint8_t grp;   // 0 for D <= 0 (net-releasing), 1 for D > 0 (net-increasing)
                    long long pri; // grp==0: H ascending; grp==1: -(H - D) ascending (i.e. H-D descending)
                    int id;
                    int v;
                    bool operator>(const TreeBlockKey& o) const {
                        if (grp != o.grp) return grp > o.grp;
                        if (pri != o.pri) return pri > o.pri;
                        return id > o.id;
                    }
                };
                auto make_key = [&](int r) -> TreeBlockKey {
                    if (D[r] <= 0) return {0, H[r], r, ver[r]};
                    return {1, -(H[r] - D[r]), r, ver[r]};
                };
                priority_queue<TreeBlockKey, vector<TreeBlockKey>, greater<TreeBlockKey>> pq;
                for (int v = 1; v <= n; ++v) {
                    if (v != root) pq.push(make_key(v));
                }
                while (!pq.empty()) {
                    TreeBlockKey cur = pq.top();
                    pq.pop();
                    int r = cur.id;
                    if (!alive[r] || ver[r] != cur.v) continue;
                    int p = find_dsu(parent[r]);
                    H[p] = max(H[p], D[p] + H[r]);
                    D[p] += D[r];
                    nxt[tail[p]] = r;
                    tail[p] = tail[r];
                    dsu[r] = p;
                    alive[r] = 0;
                    if (p != root) {
                        ver[p]++;
                        pq.push(make_key(p));
                    }
                }
                for (int cur = root; cur != 0; cur = nxt[cur]) safe_order.push_back(cur);
                seq_peak = eval_order_peak(safe_order);
            }
        } else {
            vector<int> best_ord(n);
            iota(best_ord.begin(), best_ord.end(), 1);
            long long best_peak = eval_order_peak(best_ord);

            for (int mode = 0; mode < 7; ++mode) {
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
                    } else if (mode == 2) {
                        bool ra = (out_mem[a] <= in_mem[a]);
                        bool rb = (out_mem[b] <= in_mem[b]);
                        if (ra != rb) return ra < rb;
                        if (in_mem[a] != in_mem[b]) return in_mem[a] < in_mem[b];
                        return out_mem[a] > out_mem[b];
                    } else if (mode == 3) {
                        // Deepest-first (DFS-like branch draining): smallest blevel first, then net release
                        if (blevel[a] != blevel[b]) return blevel[a] > blevel[b];
                        return (out_mem[a] - in_mem[a]) > (out_mem[b] - in_mem[b]);
                    } else if (mode == 4) {
                        // Highest est first (finish started layers before opening new ones)
                        if (est[a] != est[b]) return est[a] < est[b];
                        return (out_mem[a] - in_mem[a]) > (out_mem[b] - in_mem[b]);
                    } else if (mode == 5) {
                        // Net-releasing first, tie-break by smallest blevel (fast sink drain)
                        bool ra = (out_mem[a] <= in_mem[a]);
                        bool rb = (out_mem[b] <= in_mem[b]);
                        if (ra != rb) return ra < rb;
                        if (blevel[a] != blevel[b]) return blevel[a] > blevel[b];
                        return out_mem[a] > out_mem[b];
                    } else {
                        // Min immediate peak (out_mem), tie-break by largest in_mem (max release)
                        long long da = out_mem[a] - in_mem[a];
                        long long db = out_mem[b] - in_mem[b];
                        if (out_mem[a] != out_mem[b]) return out_mem[a] > out_mem[b];
                        if (da != db) return da > db;
                        return blevel[a] > blevel[b];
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
            // Mode 7: Dynamic greedy min-peak with lookahead (fast for n <= 180)
            if (n <= 180) {
                vector<int> deg = in_deg0;
                vector<int> ready;
                ready.reserve(n);
                for (int v = 1; v <= n; ++v) if (deg[v] == 0) ready.push_back(v);
                vector<int> ord;
                ord.reserve(n);
                long long cur_m = 0, run_pk = 0;
                while (!ready.empty()) {
                    int best_idx = 0;
                    long long best_pk_after = numeric_limits<long long>::max();
                    long long best_net = numeric_limits<long long>::max();
                    for (int i = 0; i < (int)ready.size(); ++i) {
                        int u = ready[i];
                        long long p = cur_m + out_mem[u];
                        long long net = out_mem[u] - in_mem[u];
                        long long unlock_bonus = 0;
                        for (int ei : out_e[u]) {
                            int w = edges[ei].v;
                            if (deg[w] == 1 && in_mem[w] > out_mem[w]) {
                                unlock_bonus += (in_mem[w] - out_mem[w]) / 2;
                            }
                        }
                        long long eff_pk = max(run_pk, p);
                        long long eff_net = net - unlock_bonus;
                        if (eff_pk < best_pk_after ||
                            (eff_pk == best_pk_after && eff_net < best_net) ||
                            (eff_pk == best_pk_after && eff_net == best_net && p < cur_m + out_mem[ready[best_idx]])) {
                            best_pk_after = eff_pk;
                            best_net = eff_net;
                            best_idx = i;
                        }
                    }
                    int u = ready[best_idx];
                    ready[best_idx] = ready.back();
                    ready.pop_back();
                    ord.push_back(u);
                    long long p = cur_m + out_mem[u];
                    if (p > run_pk) run_pk = p;
                    cur_m = p - in_mem[u];
                    for (int ei : out_e[u]) {
                        int w = edges[ei].v;
                        if (--deg[w] == 0) ready.push_back(w);
                    }
                }
                if ((int)ord.size() == n && run_pk < best_peak) {
                    best_peak = run_pk;
                    best_ord.swap(ord);
                }
            }
            safe_order.swap(best_ord);
            seq_peak = best_peak;
        }

        safe_rank.assign(n + 1, 0);
        for (int i = 0; i < n; ++i) safe_rank[safe_order[i]] = i;
        safe_first = safe_order[0];

        long long cur = out_mem[safe_first];
        long long peak = cur;
        for (int i = 1; i < n; ++i) {
            int v = safe_order[i];
            cur += out_mem[v];
            if (cur > peak) peak = cur;
            cur -= in_mem[v];
        }
        post_root_H = peak - out_mem[safe_first];
        safe_nodes.resize(n);
        long long rem_out = 0, rem_all = 0;
        for (int i = n - 1; i >= 0; --i) {
            int v = safe_order[i];
            rem_out += out_mem[v];
            rem_all += out_mem[v] + in_mem[v];
            safe_nodes[i] = {v, out_mem[v], in_mem[v], rem_out, rem_all};
        }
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
    bool allow_small_home = false; // allow starting tasks on small GPUs (M[k] < seq_peak) with Banker GPU-1 evacuation
    double avg_mem_blend = 0.0; // blend ws_hold toward avg_mem: (1-b)*peak + b*avg_mem
    double slack_weight = 0.0;  // global kernel priority: task_pri * (1 + slack_weight * slack_ratio)
    bool jit_mem = false;       // zero-delay ALAP deferral of net memory producers waiting on running siblings
    bool dyn_par_ws = false;    // dynamically shrink par_peak ws_hold via suf_par_peak as peak layers finish
    double elig_pow = 0.0;      // heterogeneous GPU eligibility scarcity: score *= pow(elig_frac, elig_pow)
    int proj_cp_mode = 0;       // 0=auto(pri!=3), 1=always_on, -1=always_off
    double inflight_w = 0.0;    // weight on exact in-flight remaining work in SRPT
    int lp_exec_mode = 0;       // 0=off, 1=releaser-safe LP-tail sync, 2=mem_tight-gated releaser-safe LP-tail sync
    bool no_banker = false;     // offline-only optimistic probe (deadlock aborts simulation to INF!)
    bool use_lp_ws = false;     // use LP-schedule memory profile (lp_par_peak, lp_mem_area, lp_suf_par_peak)
    double lam_mem = 0.5;
    double edf_beta = 0.0;
};

static inline double process_cpu_ms() {
    return 1000.0 * (double)clock() / (double)CLOCKS_PER_SEC;
}

static inline bool waiting_pol_same(const Policy& a, const Policy& b) {
    return a.pri_mode == b.pri_mode &&
           a.w_comp == b.w_comp &&
           a.w_mem == b.w_mem &&
           a.w_cp == b.w_cp &&
           a.w_peak_cp == b.w_peak_cp &&
           a.elig_pow == b.elig_pow &&
           a.use_par_peak == b.use_par_peak &&
           a.avg_mem_blend == b.avg_mem_blend &&
           a.use_lp_ws == b.use_lp_ws &&
           a.lam_mem == b.lam_mem;
}

// ============================================================================
// Global Problem Instance
// ============================================================================
struct Instance {
    int N = 0, K = 0, B = 0;
    vector<long long> M; // 1..K
    vector<double> inv_M; // 1..K
    double inv_M1 = 1.0;
    double inv_B = 1.0;
    long long sum_M = 0;
    double inv_KB = 1.0;
    double inv_sum_M = 1.0;
    double inv_avg_M = 1.0;
    vector<TaskGraph> tasks; // 1..N
    int arrived_tasks = 0;
    long long total_kernels_arrived = 0;
    int total_blk_nodes_arrived = 0;
    int total_blks_arrived = 0;
    long long sum_work_arrived = 0;
    double sum_mem_area_arrived = 0.0;
    long long sum_cp_arrived = 0;
    long long sum_peak_arrived = 0;
    double min_elig_frac = 1.0;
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

template <typename T>
struct MinHeap {
    vector<T> a;
    inline bool empty() const { return a.empty(); }
    inline const T& top() const { return a[0]; }
    inline void clear() { a.clear(); }
    inline void copy_from(const MinHeap<T>& o) { a.assign(o.a.begin(), o.a.end()); }
    inline void push(const T& x) {
        size_t i = a.size();
        a.push_back(x);
        while (i > 0) {
            size_t p = (i - 1) >> 1;
            if (!(a[p] > a[i])) break;
            swap(a[p], a[i]);
            i = p;
        }
    }
    inline void pop() {
        a[0] = a.back();
        a.pop_back();
        size_t n = a.size(), i = 0;
        while (true) {
            size_t l = (i << 1) + 1;
            if (l >= n) break;
            size_t r = l + 1;
            size_t c = (r < n && a[l] > a[r]) ? r : l;
            if (!(a[i] > a[c])) break;
            swap(a[i], a[c]);
            i = c;
        }
    }
};

// Task states:
// 0 = WAITING, 1 = PREWARMED (root only), 2 = ACTIVE, 3 = DONE
struct TaskRunState {
    uint8_t state = 0;
    int home_gpu = 1;
    int unscheduled_cnt = 0;
    int running_cnt = 0;
    long long rem_work = 0;
    long long inflight_fin_sum = 0;
    long long rem_mem_area = 0;
    long long rem_s_total = 0;
    long long ws_hold = 0;
    long long first_start = -1;
    long long max_end = 0;
    long long proj_sink = 0;       // max over launched kernels u of (S_u + blevel[u]): exact dynamic CP projection!
    long long total_live = 0;
    long long soonest_fin = numeric_limits<long long>::max();
    int ready_beg = 0;
    int ready_end = 0;
    int first_unsched_rank = 0;
    long long H_home = 0;
    long long H_gpu1 = 0;
    bool H_home_dirty = false;
    bool H_gpu1_dirty = false;
    bool all_on_home = true;
};

struct HDBlk {
    long long h;
    long long d;
};

struct SchedulerState {
    const Instance* inst = nullptr;
    int K = 0, B = 0, K_stride = 1;
    long long scheduled_total = 0;
    long long cur_max_F = 0;
    long long cur_max_C = 0;
    long long cur_sum_D = 0;
    int argmax_C = -1;
    int argmax_F = -1;

    vector<long long> mem_used;    // 1..K
    vector<long long> peak_mem;    // 1..K
    vector<int> running;           // 1..K
    uint64_t free_slot_mask = 0;
    vector<long long> cur_L_gpu;   // 1..K
    vector<long long> ws_reserved; // 1..K
    vector<int> active_on_gpu;     // 1..K
    vector<vector<int>> live_on_home; // 1..K: live tasks whose home_gpu == k (for O(1) local Banker's!)

    vector<TaskRunState> ts;       // 1..N
    vector<int> rem_in_deg_flat;
    vector<int8_t> sched_gpu_flat;
    vector<long long> node_fin_flat;
    vector<int> ready_flat;
    vector<long long> live_on_gpu_flat; // (N+1) * (K+1)
    vector<long long> rem_in_home_flat; // only populated for tasks with n_blks > 0 (n >= 64)
    vector<long long> rem_in_g1_flat;
    vector<HDBlk> blk_home;
    vector<HDBlk> blk_g1;

    vector<int> waiting_tasks;     // state == 0
    vector<int> live_tasks;        // state == 1 or 2
    int active_count = 0;

    MinHeap<FinEvent> fin_pq;
    MinHeap<DeallocEvent> dealloc_pq;
    MinHeap<long long> jit_pq;

    // Offline & online fast sorted waiting list + O(1) suffix-min / block-min skip arrays
    bool offline_sorted_mode = false;
    bool track_par_ws = false;
    vector<pair<double, int>> sorted_waiting;
    vector<long long> suffix_min_root_mem;
    vector<long long> suffix_min_ws;
    vector<long long> block_min_root;
    vector<long long> block_min_ws;
    size_t wait_cursor = 0;

    // Persistent online waiting structures (O((N + E*L) log N) instead of O(E * N log N)!)
    vector<int> wait_pos;                 // id -> index in waiting_tasks (-1 if not waiting)
    vector<int> online_arrival_q;         // task ids in non-decreasing arrival order (for O(1) F_cap prewarm)
    size_t online_arr_head = 0;
    vector<int> online_new_ids;           // newly arrived ids awaiting pri evaluation into online_buf
    vector<pair<double, int>> online_buf; // small unsorted waiting buffer (< 64) before merging into sorted_waiting
    bool online_idx_valid = false;
    Policy online_idx_pol;

    int rem_unfinished_cnt = 0;
    long long sum_unfinished_A = 0;
    long long sum_waiting_cp = 0;

    inline long long* live_ptr(int id) {
        return live_on_gpu_flat.data() + (size_t)id * (size_t)K_stride;
    }
    inline const long long* live_ptr(int id) const {
        return live_on_gpu_flat.data() + (size_t)id * (size_t)K_stride;
    }

    void init(const Instance* instance) {
        inst = instance;
        K = inst->K;
        B = inst->B;
        K_stride = K + 1;
        scheduled_total = 0;
        cur_max_F = 0;
        cur_max_C = 0;
        cur_sum_D = 0;
        argmax_C = -1;
        argmax_F = -1;
        rem_unfinished_cnt = 0;
        sum_unfinished_A = 0;
        sum_waiting_cp = 0;
        mem_used.assign(K + 1, 0);
        peak_mem.assign(K + 1, 0);
        running.assign(K + 1, 0);
        free_slot_mask = (K >= 64) ? ~0ULL : ((1ULL << K) - 1ULL);
        cur_L_gpu.assign(K + 1, 0);
        ws_reserved.assign(K + 1, 0);
        active_on_gpu.assign(K + 1, 0);
        live_on_home.assign(K + 1, {});
        ts.resize(inst->N + 1);
        rem_in_deg_flat.clear();
        rem_in_deg_flat.reserve(32768);
        sched_gpu_flat.clear();
        sched_gpu_flat.reserve(32768);
        node_fin_flat.clear();
        node_fin_flat.reserve(32768);
        ready_flat.clear();
        ready_flat.reserve(32768);
        live_on_gpu_flat.assign((size_t)(inst->N + 1) * (size_t)K_stride, 0);
        rem_in_home_flat.clear();
        rem_in_g1_flat.clear();
        blk_home.clear();
        blk_g1.clear();
        waiting_tasks.clear();
        live_tasks.clear();
        active_count = 0;
        fin_pq.clear();
        dealloc_pq.clear();
        jit_pq.clear();
        offline_sorted_mode = false;
        track_par_ws = false;
        sorted_waiting.clear();
        suffix_min_root_mem.clear();
        suffix_min_ws.clear();
        block_min_root.clear();
        block_min_ws.clear();
        wait_cursor = 0;
        wait_pos.assign(inst->N + 1, -1);
        online_arrival_q.clear();
        online_arrival_q.reserve(inst->N);
        online_arr_head = 0;
        online_new_ids.clear();
        online_buf.clear();
        online_idx_valid = false;
    }

    void copy_from(const SchedulerState& o) {
        inst = o.inst;
        K = o.K;
        B = o.B;
        K_stride = o.K_stride;
        scheduled_total = o.scheduled_total;
        cur_max_F = o.cur_max_F;
        cur_max_C = o.cur_max_C;
        cur_sum_D = o.cur_sum_D;
        argmax_C = o.argmax_C;
        argmax_F = o.argmax_F;
        rem_unfinished_cnt = o.rem_unfinished_cnt;
        sum_unfinished_A = o.sum_unfinished_A;
        sum_waiting_cp = o.sum_waiting_cp;
        mem_used.assign(o.mem_used.begin(), o.mem_used.end());
        peak_mem.assign(o.peak_mem.begin(), o.peak_mem.end());
        running.assign(o.running.begin(), o.running.end());
        free_slot_mask = o.free_slot_mask;
        cur_L_gpu.assign(o.cur_L_gpu.begin(), o.cur_L_gpu.end());
        ws_reserved.assign(o.ws_reserved.begin(), o.ws_reserved.end());
        active_on_gpu.assign(o.active_on_gpu.begin(), o.active_on_gpu.end());
        if ((int)live_on_home.size() != K + 1) live_on_home.resize(K + 1);
        for (int k = 1; k <= K; ++k) {
            live_on_home[k].assign(o.live_on_home[k].begin(), o.live_on_home[k].end());
        }
        ts.assign(o.ts.begin(), o.ts.end());
        rem_in_deg_flat.assign(o.rem_in_deg_flat.begin(), o.rem_in_deg_flat.end());
        sched_gpu_flat.assign(o.sched_gpu_flat.begin(), o.sched_gpu_flat.end());
        node_fin_flat.assign(o.node_fin_flat.begin(), o.node_fin_flat.end());
        ready_flat.assign(o.ready_flat.begin(), o.ready_flat.end());
        live_on_gpu_flat.assign(o.live_on_gpu_flat.begin(), o.live_on_gpu_flat.end());
        if (!o.blk_home.empty()) {
            rem_in_home_flat.assign(o.rem_in_home_flat.begin(), o.rem_in_home_flat.end());
            rem_in_g1_flat.assign(o.rem_in_g1_flat.begin(), o.rem_in_g1_flat.end());
            blk_home.assign(o.blk_home.begin(), o.blk_home.end());
            blk_g1.assign(o.blk_g1.begin(), o.blk_g1.end());
        } else if (!blk_home.empty()) {
            rem_in_home_flat.clear();
            rem_in_g1_flat.clear();
            blk_home.clear();
            blk_g1.clear();
        }
        waiting_tasks.assign(o.waiting_tasks.begin(), o.waiting_tasks.end());
        live_tasks.assign(o.live_tasks.begin(), o.live_tasks.end());
        active_count = o.active_count;
        fin_pq.copy_from(o.fin_pq);
        dealloc_pq.copy_from(o.dealloc_pq);
        jit_pq.copy_from(o.jit_pq);
        offline_sorted_mode = o.offline_sorted_mode;
        track_par_ws = o.track_par_ws;
        wait_cursor = o.wait_cursor;
        online_idx_valid = false;
    }

    void add_arrived_task(int id) {
        const TaskGraph& g = inst->tasks[id];
        TaskRunState& st = ts[id];
        st.state = 0;
        st.home_gpu = 1;
        st.unscheduled_cnt = g.n;
        st.running_cnt = 0;
        st.rem_work = g.total_work;
        st.inflight_fin_sum = 0;
        st.rem_mem_area = g.mem_area;
        st.rem_s_total = g.s_total;
        st.ws_hold = 0;
        st.first_start = -1;
        st.max_end = 0;
        st.proj_sink = 0;
        st.total_live = 0;
        st.soonest_fin = numeric_limits<long long>::max();
        size_t need = (size_t)(g.node_off + g.n);
        if (rem_in_deg_flat.size() < need) {
            rem_in_deg_flat.resize(need, 0);
            sched_gpu_flat.resize(need, 0);
            node_fin_flat.resize(need, 0);
            ready_flat.resize(need, 0);
        }
        for (int v = 1; v <= g.n; ++v) {
            rem_in_deg_flat[g.node_off + v - 1] = g.in_deg0[v];
            sched_gpu_flat[g.node_off + v - 1] = 0;
            node_fin_flat[g.node_off + v - 1] = 0;
        }
        if (g.n_blks > 0) {
            size_t bneed = (size_t)(g.blk_node_off + g.n);
            if (rem_in_home_flat.size() < bneed) {
                rem_in_home_flat.resize(bneed, 0);
                rem_in_g1_flat.resize(bneed, 0);
            }
            for (int v = 1; v <= g.n; ++v) {
                rem_in_home_flat[g.blk_node_off + v - 1] = 0;
                rem_in_g1_flat[g.blk_node_off + v - 1] = 0;
            }
            size_t bsz = (size_t)(g.blk_off + g.n_blks);
            if (blk_home.size() < bsz) {
                blk_home.resize(bsz);
                blk_g1.resize(bsz);
            }
            for (int b = 0; b < g.n_blks; ++b) {
                int lo = b << 4, hi = min(g.n, lo + 16);
                long long cur = 0, pk = 0;
                for (int i = lo; i < hi; ++i) {
                    cur += g.safe_nodes[i].out_m;
                    if (cur > pk) pk = cur;
                    cur -= g.safe_nodes[i].in_m;
                }
                blk_home[g.blk_off + b] = {pk, cur};
                blk_g1[g.blk_off + b] = {pk, cur};
            }
        }
        st.ready_beg = g.node_off;
        st.ready_end = g.node_off;
        for (int v = 1; v <= g.n; ++v) {
            if (g.in_deg0[v] == 0) ready_flat[st.ready_end++] = v;
        }
        long long* lp = live_ptr(id);
        for (int k = 0; k <= K; ++k) lp[k] = 0;
        st.H_home = g.seq_peak;
        st.H_gpu1 = g.seq_peak;
        st.H_home_dirty = false;
        st.H_gpu1_dirty = false;
        st.all_on_home = true;
        st.first_unsched_rank = 0;
        wait_pos[id] = (int)waiting_tasks.size();
        waiting_tasks.push_back(id);
        online_arrival_q.push_back(id);
        if (online_idx_valid) online_new_ids.push_back(id);
        rem_unfinished_cnt++;
        sum_unfinished_A += g.arrival;
        sum_waiting_cp += (g.cp_len - 1);
    }

    inline int choose_home_gpu(const TaskGraph& tg, int launch_gpu) const {
        if (inst->M[launch_gpu] >= tg.seq_peak) return launch_gpu;
        for (int k = K; k >= 1; --k) {
            if (inst->M[k] >= tg.seq_peak) return k;
        }
        return 1;
    }

    inline void update_ws_hold(int id, long long new_hold) {
        TaskRunState& st = ts[id];
        if (st.ws_hold != new_hold) {
            ws_reserved[st.home_gpu] += (new_hold - st.ws_hold);
            st.ws_hold = new_hold;
        }
    }

    inline void recompute_blk_home(const TaskGraph& tg, int b) {
        const int8_t* sg = sched_gpu_flat.data() + tg.node_off - 1;
        const long long* rih = rem_in_home_flat.data() + tg.blk_node_off - 1;
        const auto* sn = tg.safe_nodes.data();
        int lo = b << 4, hi = min(tg.n, lo + 16);
        long long cur = 0, pk = 0;
        for (int i = lo; i < hi; ++i) {
            int v = sn[i].v;
            if (sg[v] != 0) continue;
            cur += sn[i].out_m + rih[v];
            if (cur > pk) pk = cur;
            cur -= sn[i].in_m;
        }
        blk_home[tg.blk_off + b] = {pk, cur};
    }

    inline void recompute_blk_g1(const TaskGraph& tg, int b) {
        const int8_t* sg = sched_gpu_flat.data() + tg.node_off - 1;
        const long long* rig = rem_in_g1_flat.data() + tg.blk_node_off - 1;
        const auto* sn = tg.safe_nodes.data();
        int lo = b << 4, hi = min(tg.n, lo + 16);
        long long cur = 0, pk = 0;
        for (int i = lo; i < hi; ++i) {
            int v = sn[i].v;
            if (sg[v] != 0) continue;
            cur += sn[i].out_m + rig[v];
            if (cur > pk) pk = cur;
            cur -= sn[i].in_m;
        }
        blk_g1[tg.blk_off + b] = {pk, cur};
    }

    long long compute_H_for_gpu_slow(int id, int g_target, int cand_v = -1, int cand_gpu = -1) const {
        const TaskGraph& tg = inst->tasks[id];
        const TaskRunState& st = ts[id];

        if (st.state == 0 && tg.roots.size() == 1 && cand_v == tg.safe_first) {
            return (cand_gpu == g_target) ? tg.post_root_H : tg.seq_peak;
        }

        const int8_t* sg = sched_gpu_flat.data() + tg.node_off - 1;
        long long cur = 0;
        long long peak = 0;
        bool check_cross = !(st.all_on_home && st.home_gpu == g_target && (cand_v == -1 || cand_gpu == g_target));

        const auto* sn = tg.safe_nodes.data();
        const int nn = tg.n;
        if (!check_cross) {
            for (int i = st.first_unsched_rank; i < nn; ++i) {
                if (cur + sn[i].suf_out <= peak) break;
                int v = sn[i].v;
                if (sg[v] != 0 || v == cand_v) continue;
                cur += sn[i].out_m;
                if (cur > peak) peak = cur;
                cur -= sn[i].in_m;
            }
        } else {
            for (int i = st.first_unsched_rank; i < nn; ++i) {
                if (cur + sn[i].suf_alloc <= peak) break;
                int v = sn[i].v;
                if (sg[v] != 0 || v == cand_v) continue;
                long long alloc = sn[i].out_m;
                for (int ei : tg.in_e[v]) {
                    const Edge& e = tg.edges[ei];
                    int u_gpu = (e.u == cand_v) ? cand_gpu : (int)sg[e.u];
                    if (u_gpu != 0 && u_gpu != g_target) alloc += e.s;
                }
                cur += alloc;
                if (cur > peak) peak = cur;
                cur -= sn[i].in_m;
            }
        }
        return peak;
    }

    long long compute_H_for_gpu(int id, int g_target, int cand_v = -1, int cand_gpu = -1) const {
        const TaskGraph& tg = inst->tasks[id];
        const TaskRunState& st = ts[id];

        if (st.state == 0 && tg.roots.size() == 1 && cand_v == tg.safe_first) {
            return (cand_gpu == g_target) ? tg.post_root_H : tg.seq_peak;
        }

        bool use_home_blk = (tg.n_blks > 0 && st.state != 0 && g_target == st.home_gpu);
        bool use_g1_blk = (tg.n_blks > 0 && st.state != 0 && g_target == 1 && st.home_gpu != 1);
        if (use_home_blk || use_g1_blk) {
            const HDBlk* blks = (use_home_blk ? blk_home.data() : blk_g1.data()) + tg.blk_off;
            int b0 = st.first_unsched_rank >> 4;
            int nb = tg.n_blks;
            long long res = 0;
            if (cand_v == -1) {
                long long cur = 0, peak = 0;
                for (int b = b0; b < nb; ++b) {
                    long long p = cur + blks[b].h;
                    if (p > peak) peak = p;
                    cur += blks[b].d;
                }
                res = peak;
            } else {
                const int8_t* sg = sched_gpu_flat.data() + tg.node_off - 1;
                const long long* ri_arr = (use_home_blk ? rem_in_home_flat.data() : rem_in_g1_flat.data()) + tg.blk_node_off - 1;
                const auto* sn = tg.safe_nodes.data();
                uint64_t dirty_m = 1ULL << (tg.safe_rank[cand_v] >> 4);
                bool add_remote = (cand_gpu != g_target);
                if (add_remote) {
                    for (int ei : tg.out_e[cand_v]) {
                        int w = tg.edges[ei].v;
                        if (sg[w] == 0) dirty_m |= (1ULL << (tg.safe_rank[w] >> 4));
                    }
                }
                long long cur = 0, peak = 0;
                for (int b = b0; b < nb; ++b) {
                    if (!(dirty_m & (1ULL << b))) {
                        long long p = cur + blks[b].h;
                        if (p > peak) peak = p;
                        cur += blks[b].d;
                    } else {
                        int lo = b << 4, hi = min(tg.n, lo + 16);
                        for (int i = lo; i < hi; ++i) {
                            int v = sn[i].v;
                            if (sg[v] != 0 || v == cand_v) continue;
                            long long alloc = sn[i].out_m + ri_arr[v];
                            if (add_remote) {
                                for (int ei : tg.in_e[v]) {
                                    if (tg.edges[ei].u == cand_v) alloc += tg.edges[ei].s;
                                }
                            }
                            cur += alloc;
                            if (cur > peak) peak = cur;
                            cur -= sn[i].in_m;
                        }
                    }
                }
                res = peak;
            }
#ifdef VERIFY_HD_EXACT
            long long ref = compute_H_for_gpu_slow(id, g_target, cand_v, cand_gpu);
            if (res != ref) {
                fprintf(stderr, "HD_MISMATCH id=%d g=%d cv=%d cg=%d fast=%lld ref=%lld\n", id, g_target, cand_v, cand_gpu, res, ref);
                abort();
            }
#endif
            return res;
        }
        return compute_H_for_gpu_slow(id, g_target, cand_v, cand_gpu);
    }

    inline void ensure_H_home(int id) {
        TaskRunState& st = ts[id];
        if (!st.H_home_dirty) return;
        st.H_home = compute_H_for_gpu(id, st.home_gpu);
        st.H_home_dirty = false;
        if (st.home_gpu == 1) {
            st.H_gpu1 = st.H_home;
            st.H_gpu1_dirty = false;
        }
        // Dynamically tighten ws_hold to exact remaining peak memory on home_gpu
        // (skip when tracking par_peak so parallel headroom isn't clobbered to serial seq_peak!)
        if (st.state == 2 && !track_par_ws) {
            long long exact_peak = min(inst->M[st.home_gpu], live_ptr(id)[st.home_gpu] + st.H_home);
            if (exact_peak < st.ws_hold) {
                update_ws_hold(id, exact_peak);
            }
        }
    }

    inline void ensure_H(int id) {
        ensure_H_home(id);
        TaskRunState& st = ts[id];
        if (!st.H_gpu1_dirty) return;
        st.H_gpu1 = (st.home_gpu == 1) ? st.H_home : compute_H_for_gpu(id, 1);
        st.H_gpu1_dirty = false;
    }

    // Ultra-fast, 100% mathematically exact Banker's Algorithm deadlock-freedom check!
    // Uses:
    //   1) O(1) Exact rem_s_total Bypass Theorem (H(id, g) <= rem_s_total ALWAYS!)
    //   2) Per-GPU Local Drain Fast-Path (lazy H_home only, never computes H_gpu1!)
    //   3) Exact Global GPU-1 Evacuation Fallback
    bool is_banker_safe(int cand_id, int cand_v, int cand_gpu) {
        const TaskGraph& ctg = inst->tasks[cand_id];
        const TaskRunState& cst = ts[cand_id];

        if (cst.unscheduled_cnt == 1) return true;

        const int8_t* csg = sched_gpu_flat.data() + ctg.node_off - 1;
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
            add_touch(csg[e.u], -e.s);
        }

        // Quick feasibility check on touched GPUs
        long long delta_on_1 = 0;
        for (int i = 0; i < n_touched; ++i) {
            int g = touched_gpus[i];
            if (cur_L_gpu[g] + touched_delta[i] > inst->M[g]) return false;
            if (g == 1) delta_on_1 = touched_delta[i];
        }

        int c_home = (cst.state == 0) ? cand_gpu : cst.home_gpu;
        long long c_rem_after = cst.rem_s_total - ctg.in_mem[cand_v];

        // PER-GPU LOCAL FAST-PATH!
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
            // Tier 1: O(loc.size()) exact rem_s_total bypass (ZERO compute_H_for_gpu calls!)
            // Keep ensure_H_home active when GPU is ws-tight under !track_par_ws so ws_hold shrinks tightly.
            bool allow_triv_local = track_par_ws || (ctg.n > 100) || (ws_reserved[cand_gpu] * 10 < inst->M[cand_gpu] * 7);
            if (allow_triv_local && f_local >= c_rem_after) {
                long long f_triv = f_local + (live_ptr(cand_id)[cand_gpu] + delta_on_cand);
                bool all_triv = true;
                for (int id : loc) {
                    if (id == cand_id) continue;
                    const TaskRunState& st = ts[id];
                    long long ub_H = st.H_home_dirty ? st.rem_s_total : st.H_home;
                    if (f_triv >= ub_H) {
                        f_triv += live_ptr(id)[cand_gpu];
                    } else {
                        all_triv = false;
                        break;
                    }
                }
                if (all_triv) return true;
            }
            // Tier 2: Exact local drain using lazy H_home only (never computes H_gpu1!)
            long long c_H_home = compute_H_for_gpu(cand_id, c_home, cand_v, cand_gpu);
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
                long long c_L = live_ptr(cand_id)[cand_gpu] + delta_on_cand;
                add_loc(c_H_home, c_L);
                for (int id : loc) {
                    if (id == cand_id) continue;
                    ensure_H_home(id);
                    add_loc(ts[id].H_home, live_ptr(id)[cand_gpu]);
                }
                if (nl == 0) return true;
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

        // Tier 1B: O(live_tasks.size()) Global GPU-1 rem_s_total bypass (ZERO compute_H_for_gpu calls!)
        {
            long long f1 = inst->M[1] - (cur_L_gpu[1] + delta_on_1);
            if (f1 >= c_rem_after) {
                long long f1_run = f1 + live_ptr(cand_id)[1] + delta_on_1;
                bool all_ok_1 = true;
                for (int id : live_tasks) {
                    if (id == cand_id) continue;
                    const TaskRunState& st = ts[id];
                    long long ub_H1 = st.H_gpu1_dirty ? st.rem_s_total : st.H_gpu1;
                    if (f1_run >= ub_H1) {
                        f1_run += live_ptr(id)[1];
                    } else {
                        all_ok_1 = false;
                        break;
                    }
                }
                if (all_ok_1) return true;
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

        long long c_H_home = compute_H_for_gpu(cand_id, c_home, cand_v, cand_gpu);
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
                const long long* lp = live_ptr(id);
                if (id == cand_id) {
                    for (int k = 1; k <= K; ++k) free_mem[k] += lp[k];
                    for (int i = 0; i < n_touched; ++i) free_mem[touched_gpus[i]] += touched_delta[i];
                } else {
                    for (int k = 1; k <= K; ++k) {
                        if (lp[k] > 0) free_mem[k] += lp[k];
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
        auto drain_item = [&](DrainItem& it) {
            it.done = true;
            remaining--;
            const long long* lp = live_ptr(it.id);
            if (it.id == cand_id) {
                for (int k = 1; k <= K; ++k) free_mem[k] += lp[k];
                for (int i = 0; i < n_touched; ++i) free_mem[touched_gpus[i]] += touched_delta[i];
            } else {
                for (int k = 1; k <= K; ++k) {
                    if (lp[k] > 0) free_mem[k] += lp[k];
                }
            }
        };
        bool progress = true;
        while (remaining > 0 && progress) {
            progress = false;
            for (auto& it : items) {
                if (it.done) continue;
                if (free_mem[it.home] >= it.H_home || free_mem[1] >= it.H_gpu1) {
                    drain_item(it);
                    progress = true;
                }
            }
            // Multi-GPU Drain Certificate Extension: if {home, GPU 1} stalls and K >= 2,
            // allow draining onto ANY GPU g (especially largest-free non-GPU1 GPUs on homogeneous/multi-big-GPU clusters!)
            if (remaining > 0 && !progress && K >= 2) {
                int best_g = 1;
                for (int k = 2; k <= K; ++k) {
                    if (free_mem[k] > free_mem[best_g]) best_g = k;
                }
                for (auto& it : items) {
                    if (it.done) continue;
                    int cv = (it.id == cand_id) ? cand_v : -1;
                    bool ok_mg = false;
                    // Quick O(1) upper-bound check against best_g
                    long long rem_ub = (it.id == cand_id) ? c_rem_after : ts[it.id].rem_s_total;
                    if (free_mem[best_g] >= rem_ub) {
                        ok_mg = true;
                    } else if (best_g != 1 && best_g != it.home) {
                        // If neither GPU 1 nor best_g holds live tensors for it.id, H(best_g) == H(gpu1) in O(1)!
                        const long long* lp = live_ptr(it.id);
                        bool zero_1 = (lp[1] == 0) && !(it.id == cand_id && cand_gpu == 1);
                        bool zero_bg = (lp[best_g] == 0) && !(it.id == cand_id && cand_gpu == best_g);
                        long long h_bg = (zero_1 && zero_bg) ? it.H_gpu1 : compute_H_for_gpu(it.id, best_g, cv, cand_gpu);
                        if (free_mem[best_g] >= h_bg) ok_mg = true;
                    }
                    // Also check any GPU where it.id already has live tensors (local reuse lowers H_g!)
                    if (!ok_mg) {
                        const long long* lp = live_ptr(it.id);
                        for (int k = 2; k <= K; ++k) {
                            if (k == it.home || k == best_g) continue;
                            bool has_live = (lp[k] > 0) || (it.id == cand_id && cand_gpu == k);
                            if (!has_live) continue;
                            if (free_mem[k] >= compute_H_for_gpu(it.id, k, cv, cand_gpu)) {
                                ok_mg = true;
                                break;
                            }
                        }
                    }
                    if (ok_mg) {
                        drain_item(it);
                        progress = true;
                        break; // Re-run cheap {home, GPU 1} loop first with newly freed memory!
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
            if (--running[ev.gpu] < B) free_slot_mask |= (1ULL << (ev.gpu - 1));
            const TaskGraph& tg = inst->tasks[ev.id];
            mem_used[ev.gpu] -= tg.in_mem[ev.v];
            TaskRunState& st = ts[ev.id];
            st.running_cnt--;
            st.inflight_fin_sum -= ev.t_done;
            if (st.running_cnt == 0) {
                st.soonest_fin = numeric_limits<long long>::max();
            } else if (st.soonest_fin == ev.t_done) {
                st.soonest_fin = -1; // lazily recomputed only if holdback_slow reads it!
            }
            int* rid = rem_in_deg_flat.data() + tg.node_off - 1;
            for (int ei : tg.out_e[ev.v]) {
                int w = tg.edges[ei].v;
                if (--rid[w] == 0) {
                    ready_flat[st.ready_end++] = w;
                }
            }
        }
        while (!jit_pq.empty() && jit_pq.top() <= launch_t) {
            jit_pq.pop();
        }
        for (int k = 1; k <= K; ++k) {
            peak_mem[k] = mem_used[k];
        }
    }

    inline long long compute_ws_base(const TaskGraph& tg, const Policy& pol) const {
        long long pp = pol.use_lp_ws ? tg.lp_par_peak : tg.par_peak;
        long long am = pol.use_lp_ws ? tg.lp_avg_mem : tg.avg_mem;
        long long base_pk = pol.use_par_peak ? pp : tg.seq_peak;
        if (pol.avg_mem_blend > 0.0) {
            base_pk = (long long)((1.0 - pol.avg_mem_blend) * (double)base_pk + pol.avg_mem_blend * (double)am);
        }
        return base_pk;
    }

    void commit_launch(int id, int v, int gpu, long long launch_t, vector<Decision>& out_decs,
                       const Policy& pol, bool as_prewarm = false) {
        const TaskGraph& tg = inst->tasks[id];
        TaskRunState& st = ts[id];
        int8_t* sg = sched_gpu_flat.data() + tg.node_off - 1;
        long long* lp = live_ptr(id);

        long long alloc_on_gpu = tg.out_mem[v];
        for (int ei : tg.in_e[v]) {
            const Edge& e = tg.edges[ei];
            int ug = sg[e.u];
            if (ug != gpu) {
                alloc_on_gpu += e.s;
                dealloc_pq.push({launch_t + 1, ug, e.s});
            }
        }
        peak_mem[gpu] += alloc_on_gpu;
        mem_used[gpu] += alloc_on_gpu;

        if (++running[gpu] >= B) free_slot_mask &= ~(1ULL << (gpu - 1));
        long long t_done = launch_t + tg.tau[v];
        node_fin_flat[tg.node_off + v - 1] = t_done;
        fin_pq.push({t_done, id, v, gpu});
        st.running_cnt++;
        st.inflight_fin_sum += t_done;
        if (st.running_cnt == 1) st.soonest_fin = t_done;
        else if (st.soonest_fin >= 0 && t_done < st.soonest_fin) st.soonest_fin = t_done;

        for (int ei : tg.in_e[v]) {
            const Edge& e = tg.edges[ei];
            int ug = sg[e.u];
            lp[ug] -= e.s;
            st.total_live -= e.s;
            cur_L_gpu[ug] -= e.s;
            st.rem_s_total -= e.s;
        }
        if (tg.out_mem[v] > 0) {
            lp[gpu] += tg.out_mem[v];
            st.total_live += tg.out_mem[v];
            cur_L_gpu[gpu] += tg.out_mem[v];
        }
        st.rem_mem_area -= tg.node_mem_area[v];
        if (st.rem_mem_area < 0) st.rem_mem_area = 0;

        sg[v] = (int8_t)gpu;
        if (tg.n_blks > 0) {
            int eff_home = (st.state == 0) ? gpu : st.home_gpu;
            uint64_t dh_mask = 1ULL << (tg.safe_rank[v] >> 4);
            uint64_t dg1_mask = dh_mask;
            long long* rih = rem_in_home_flat.data() + tg.blk_node_off - 1;
            long long* rig = rem_in_g1_flat.data() + tg.blk_node_off - 1;
            if (gpu != eff_home) {
                for (int ei : tg.out_e[v]) {
                    const Edge& e = tg.edges[ei];
                    rih[e.v] += e.s;
                    dh_mask |= (1ULL << (tg.safe_rank[e.v] >> 4));
                }
            }
            if (gpu != 1) {
                for (int ei : tg.out_e[v]) {
                    const Edge& e = tg.edges[ei];
                    rig[e.v] += e.s;
                    dg1_mask |= (1ULL << (tg.safe_rank[e.v] >> 4));
                }
            }
            while (dh_mask) {
                int b = __builtin_ctzll(dh_mask);
                dh_mask &= (dh_mask - 1);
                recompute_blk_home(tg, b);
            }
            if (eff_home != 1) {
                while (dg1_mask) {
                    int b = __builtin_ctzll(dg1_mask);
                    dg1_mask &= (dg1_mask - 1);
                    recompute_blk_g1(tg, b);
                }
            }
        }
        if (tg.safe_rank[v] == st.first_unsched_rank) {
            int r = st.first_unsched_rank + 1;
            int nn = tg.n;
            const auto* sn = tg.safe_nodes.data();
            while (r < nn && sg[sn[r].v] != 0) ++r;
            st.first_unsched_rank = r;
        }
        st.unscheduled_cnt--;
        st.rem_work -= tg.tau[v];
        st.H_home_dirty = true;
        st.H_gpu1_dirty = true;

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
        long long ps_v = launch_t + tg.blevel[v];
        if (ps_v > st.proj_sink) st.proj_sink = ps_v;

        long long base_pk = compute_ws_base(tg, pol);
        if (st.state == 0) {
            sum_waiting_cp -= (tg.cp_len - 1);
            st.home_gpu = gpu;
            st.all_on_home = true;
            if (!offline_sorted_mode) {
                int wp = wait_pos[id];
                if (wp >= 0 && wp < (int)waiting_tasks.size() && waiting_tasks[wp] == id) {
                    int last = waiting_tasks.back();
                    waiting_tasks[wp] = last;
                    wait_pos[last] = wp;
                    waiting_tasks.pop_back();
                    wait_pos[id] = -1;
                }
            }
            if (st.unscheduled_cnt > 0) {
                if (as_prewarm) {
                    st.state = 1;
                    update_ws_hold(id, min(inst->M[gpu], tg.out_mem[v]));
                } else {
                    st.state = 2;
                    active_count++;
                    active_on_gpu[gpu]++;
                    update_ws_hold(id, min(inst->M[gpu], min(base_pk, st.rem_s_total)));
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
                long long dyn_pk = base_pk;
                if (pol.use_par_peak && pol.dyn_par_ws) {
                    long long rem_pp = 0;
                    for (int ri = st.ready_beg; ri < st.ready_end; ++ri) {
                        long long sp = pol.use_lp_ws ? tg.lp_suf_par_peak[ready_flat[ri]] : tg.suf_par_peak[ready_flat[ri]];
                        if (sp > rem_pp) rem_pp = sp;
                    }
                    if (rem_pp > 0) {
                        if (pol.avg_mem_blend > 0.0) {
                            long long am = pol.use_lp_ws ? tg.lp_avg_mem : tg.avg_mem;
                            rem_pp = (long long)((1.0 - pol.avg_mem_blend) * (double)rem_pp + pol.avg_mem_blend * (double)am);
                        }
                        dyn_pk = min(dyn_pk, rem_pp);
                    }
                }
                if (pol.dyn_par_ws && st.ws_hold > 0 && st.ws_hold < dyn_pk) dyn_pk = st.ws_hold;
                long long new_ws = min(inst->M[st.home_gpu], max(lp[st.home_gpu], min(dyn_pk, st.rem_s_total)));
                update_ws_hold(id, new_ws);
            }
        }

        if (st.state == 3) {
            cur_sum_D += (st.max_end - tg.arrival);
            rem_unfinished_cnt--;
            sum_unfinished_A -= tg.arrival;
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
        if (!jit_pq.empty()) nxt = min(nxt, jit_pq.top());
        return nxt;
    }

    long long next_online_f_wake(long long launch_t, const Policy& pol) {
        if (pol.f_cap <= 0 || free_slot_mask == 0 || waiting_tasks.empty()) {
            return numeric_limits<long long>::max();
        }
        while (online_arr_head < online_arrival_q.size() && ts[online_arrival_q[online_arr_head]].state != 0) {
            online_arr_head++;
        }
        int checked = 0;
        for (size_t i = online_arr_head; i < online_arrival_q.size() && checked < 16; ++i) {
            int id = online_arrival_q[i];
            if (ts[id].state != 0) continue;
            checked++;
            long long ft = inst->tasks[id].arrival + pol.f_cap;
            if (ft > launch_t) return ft;
        }
        return numeric_limits<long long>::max();
    }

    // Releaser-safe Dynamic LP-Tail Sync + Exact Zero-Delay Sibling JIT Deferral:
    // NEVER defers net memory releasers (tg.out_mem[v] <= tg.in_mem[v])!
    inline long long jit_defer_until(int id, int v, long long launch_t, const Policy& pol, bool mem_tight_now) const {
        const TaskGraph& tg = inst->tasks[id];
        if (tg.out_mem[v] <= tg.in_mem[v]) return 0;
        const TaskRunState& st = ts[id];
        if (pol.lp_exec_mode > 0 && tg.lp_has_shift && st.first_start >= 0 && tg.x_lp[v] > tg.est[v]) {
            if (pol.lp_exec_mode == 1 || mem_tight_now) {
                long long ref_end = max(st.proj_sink, st.first_start + tg.cp_len);
                long long wake = ref_end - tg.lp_tail[v];
                if (wake > launch_t) return wake;
            }
        }
        if (!pol.jit_mem || tg.out_e[v].empty()) return 0;
        const long long* nf = node_fin_flat.data() + tg.node_off - 1;
        long long earliest_use = numeric_limits<long long>::max();
        for (int ei : tg.out_e[v]) {
            int w = tg.edges[ei].v;
            long long w_wait = 0;
            for (int iei : tg.in_e[w]) {
                int u = tg.edges[iei].u;
                if (u != v && nf[u] > w_wait) w_wait = nf[u];
            }
            if (w_wait <= launch_t + tg.tau[v]) return 0;
            if (w_wait < earliest_use) earliest_use = w_wait;
        }
        if (earliest_use == numeric_limits<long long>::max()) return 0;
        long long wake = earliest_use - tg.tau[v];
        return (wake > launch_t) ? wake : 0;
    }

    double task_priority(int id, const Policy& pol, const vector<double>* mult = nullptr,
                         const vector<uint8_t>* cp_fastlane = nullptr, long long cur_t = -1) const {
        const TaskGraph& tg = inst->tasks[id];
        const TaskRunState& st = ts[id];
        double rem_cp = 0.0;
        bool need_rem_cp = !(pol.pri_mode == 7 && pol.w_cp <= 1e-6);
        if (need_rem_cp) {
            for (int i = st.ready_beg; i < st.ready_end; ++i) {
                int v = ready_flat[i];
                if ((double)tg.blevel[v] > rem_cp) rem_cp = (double)tg.blevel[v];
            }
            if (cur_t >= 0 && (pol.proj_cp_mode == 1 || (pol.proj_cp_mode == 0 && pol.pri_mode != 3 && pol.pri_mode != 6 && pol.pri_mode != 7)) && st.proj_sink > cur_t) {
                double rcp_run = (double)(st.proj_sink - cur_t);
                if (rcp_run > rem_cp) rem_cp = rcp_run;
            }
            if (rem_cp == 0.0) rem_cp = (double)tg.cp_len;
        }

        double eff_rw = (double)st.rem_work;
        if (cur_t >= 0 && pol.inflight_w > 0.0 && st.running_cnt > 0) {
            long long inf_rem = st.inflight_fin_sum - (long long)st.running_cnt * cur_t;
            if (inf_rem > 0) eff_rw += pol.inflight_w * (double)inf_rem;
        }

        double score = 0.0;
        if (pol.pri_mode == 7) {
            // Dimensionally-consistent Dual-Resource Smith's Rule: (1-lam)*t_comp + lam*t_mem (+ optional CP-overlap!)
            double t_comp = eff_rw * inst->inv_KB;
            double rem_frac = (tg.mem_area > 0) ? ((double)st.rem_mem_area / (double)tg.mem_area) : 1.0;
            double base_ma = pol.use_lp_ws ? (double)tg.lp_mem_area : (double)tg.mem_area;
            double base_adm = pol.use_lp_ws ? (double)tg.lp_suf_par_area : (double)tg.suf_par_area;
            double t_mem = ((1.0 - pol.w_peak_cp) * base_ma + pol.w_peak_cp * base_adm) * rem_frac * inst->inv_sum_M;
            score = (1.0 - pol.lam_mem) * t_comp + pol.lam_mem * t_mem;
            if (pol.w_cp > 1e-6) {
                score *= pow(max(1.0, eff_rw) / max(1.0, rem_cp), pol.w_cp);
            }
        } else if (pol.pri_mode == 1) {
            score = eff_rw + pol.w_cp * rem_cp;
        } else if (pol.pri_mode == 3) {
            // Critical-path overlap SRPT: prefer shorter total work, and among comparable tasks,
            // boost deeper critical paths (narrower DAGs) so their serial chain overlaps wide tasks!
            score = max(1.0, eff_rw - pol.w_cp * rem_cp);
        } else if (pol.pri_mode == 6) {
            // Scale-invariant CP-overlap SRPT: rem_work * (rem_work / rem_cp)^w_cp (never collapses serial chains!)
            double rw = max(1.0, eff_rw);
            score = rw * pow(rw / max(1.0, rem_cp), pol.w_cp);
        } else if (pol.pri_mode == 2) {
            double t_comp = eff_rw * inst->inv_KB;
            double t_mem = (double)st.rem_mem_area * inst->inv_sum_M;
            score = max(pol.w_comp * t_comp, pol.w_mem * t_mem) + pol.w_cp * rem_cp;
        } else if (pol.pri_mode == 4) {
            // Exact admission-budget Smith's rule: blends rem_mem_area with suf_par_area (scaled by remaining fraction)
            double t_comp = eff_rw * inst->inv_KB;
            double t_mem = (double)st.rem_mem_area * inst->inv_sum_M;
            double rem_frac = (tg.mem_area > 0) ? ((double)st.rem_mem_area / (double)tg.mem_area) : 1.0;
            double t_adm = ((double)tg.suf_par_area * rem_frac) * inst->inv_sum_M;
            score = pol.w_comp * t_comp + (1.0 - pol.w_peak_cp) * t_mem + pol.w_peak_cp * t_adm + pol.w_cp * rem_cp;
        } else {
            double t_comp = eff_rw * inst->inv_KB;
            double t_mem = (double)st.rem_mem_area * inst->inv_sum_M;
            double t_peak_cp = ((double)tg.seq_peak * inst->inv_avg_M) * rem_cp;
            score = pol.w_comp * t_comp + pol.w_mem * t_mem + pol.w_cp * rem_cp + pol.w_peak_cp * t_peak_cp;
        }
        if (score < 1e-6) score = 1e-6;

        if (pol.elig_pow > 0.0 && tg.elig_frac < 0.999) {
            score *= pow(tg.elig_frac, pol.elig_pow);
        }
        bool is_fl = (cp_fastlane && !cp_fastlane->empty() && (*cp_fastlane)[id] != 0);
        if (st.state == 2 && !is_fl) {
            score *= pol.active_bonus;
        }
        if (mult && !mult->empty()) {
            score *= (*mult)[id];
        }
        return score;
    }

    int pick_gpu(int id, int v, const Policy& pol, bool check_banker, int pref_gpu = 0, bool enforce_ws = true, long long max_free_gpu = -1) {
        const TaskGraph& tg = inst->tasks[id];
        const TaskRunState& st = ts[id];
        long long total_in = tg.in_mem[v];
        long long out_m = tg.out_mem[v];
        if (max_free_gpu >= 0 && out_m > max_free_gpu) return -1;

        // Ultra-fast single-GPU pinned fast-path (and aggressive_pin home-GPU O(1) shortcut!)
        bool fast_reuse = (total_in == 0 || st.all_on_home);
        bool home_only_fast = (fast_reuse && st.state == 2 && max_free_gpu >= 0 && (out_m + total_in) > max_free_gpu);
        bool pinned_home = (!pol.allow_split && st.state != 0 && inst->M[st.home_gpu] >= tg.seq_peak);
        if (pinned_home || home_only_fast || (pol.aggressive_pin && st.state == 2 && pref_gpu == 0)) {
            int k = st.home_gpu;
            if (running[k] < B) {
                long long reuse_k = 0;
                if (total_in > 0) {
                    if (st.all_on_home) {
                        reuse_k = total_in;
                    } else {
                        const int8_t* sg = sched_gpu_flat.data() + tg.node_off - 1;
                        for (int ei : tg.in_e[v]) {
                            const Edge& e = tg.edges[ei];
                            if (sg[e.u] == k) reuse_k += e.s;
                        }
                    }
                }
                long long extra_alloc = out_m + (total_in - reuse_k);
                if ((pinned_home || home_only_fast || reuse_k * 2 >= total_in) && peak_mem[k] + extra_alloc <= inst->M[k]) {
                    bool ws_ok = true;
                    if (enforce_ws && st.state == 1 && pol.ws_oversub > 0.0) {
                        long long base_pk = compute_ws_base(tg, pol);
                        long long need_k = min(inst->M[k], min(base_pk, st.rem_s_total));
                        long long add_ws = max(0LL, need_k - st.ws_hold);
                        long long cap_ws = (long long)(pol.ws_oversub * (double)inst->M[k]);
                        if (active_on_gpu[k] > 0 && ws_reserved[k] + add_ws > cap_ws) ws_ok = false;
                    }
                    if (ws_ok && (!check_banker || is_banker_safe(id, v, k))) return k;
                }
            }
            if (pinned_home || home_only_fast) return -1;
        }

        long long reuse[65];
        if (!fast_reuse) {
            for (int k = 1; k <= K; ++k) reuse[k] = 0;
            const int8_t* sg = sched_gpu_flat.data() + tg.node_off - 1;
            for (int ei : tg.in_e[v]) {
                const Edge& e = tg.edges[ei];
                reuse[sg[e.u]] += e.s;
            }
        }

        bool entering_active = enforce_ws && (st.state == 0 || st.state == 1) && (pol.ws_oversub > 0.0);
        long long base_pk = compute_ws_base(tg, pol);
        long long needed_ws = min(base_pk, st.rem_s_total);

        int cands[65];
        double cscores[65];
        int nc = 0;

        const double inv_total_in = (total_in > 0) ? (1.0 / (double)total_in) : 0.0;
        const double inv_M1 = inst->inv_M1;
        const double inv_B = inst->inv_B;
        const double* inv_M_arr = inst->inv_M.data();
        const long long* M_arr = inst->M.data();
        uint64_t mask = free_slot_mask;
        while (mask) {
            int k = __builtin_ctzll(mask) + 1;
            mask &= (mask - 1);
            long long Mk = M_arr[k];
            if (!pol.allow_split && st.state == 0 && Mk < tg.seq_peak && k != 1) continue;
            long long rk = fast_reuse ? ((k == st.home_gpu) ? total_in : 0LL) : reuse[k];
            long long extra_alloc = out_m + (total_in - rk);
            long long pm_after = peak_mem[k] + extra_alloc;
            if (pm_after > Mk) continue;

            if (entering_active) {
                long long need_k = min(Mk, needed_ws);
                long long add_ws = (st.state == 1 && k == st.home_gpu) ? max(0LL, need_k - st.ws_hold) : need_k;
                long long cap_ws = (long long)(pol.ws_oversub * (double)Mk);
                if (active_on_gpu[k] > 0 && ws_reserved[k] + add_ws > cap_ws) continue;
                if (active_on_gpu[k] == 0 && Mk < tg.seq_peak && k != 1 && !pol.allow_small_home) continue;
            }

            bool fits_home = (st.state != 0) || (Mk >= tg.seq_peak);
            double inv_Mk = inv_M_arr[k];
            double util_mem = (double)pm_after * inv_Mk;
            double util_ws = (double)(ws_reserved[k] + (st.state == 0 ? min(Mk, needed_ws) : 0)) * inv_Mk;
            double util_run = (double)(running[k] + 1) * inv_B;

            double sc = 0.0;
            if (rk > 0) {
                double reuse_w = (pol.gpu_fit_mode == 1) ? (20.0 + 35.0 * util_mem) : 55.0;
                sc += reuse_w * ((double)rk * inv_total_in);
            }
            if (st.state != 0 && k == st.home_gpu) {
                sc += (pol.aggressive_pin ? 45.0 : 14.0);
            }
            if (pref_gpu == k) {
                sc += 58.0;
            }
            if (!fits_home) {
                sc -= (pol.allow_small_home ? 35.0 : 80.0);
            }
            if (pol.gpu_fit_mode == 0) {
                double cap_excess = (double)max(0LL, Mk - tg.seq_peak) * inv_M1;
                sc -= 24.0 * cap_excess + 22.0 * util_ws + 22.0 * util_run + 12.0 * util_mem;
            } else if (pol.gpu_fit_mode == 1) {
                sc -= 42.0 * util_run + 16.0 * util_ws + 10.0 * util_mem;
            } else if (pol.gpu_fit_mode == 3) {
                // Best-Fit Memory Bin Packing: protect big GPUs from tiny tasks, pack tightly!
                double cap_excess = (double)max(0LL, Mk - base_pk) * inv_M1;
                sc += 28.0 * util_ws - 38.0 * cap_excess - 8.0 * util_run;
            } else if (pol.gpu_fit_mode == 4) {
                // Root-only cap_excess: protect big GPUs for new task homes, spread child kernels freely!
                double cap_excess = (st.state == 0) ? ((double)max(0LL, Mk - tg.seq_peak) * inv_M1) : 0.0;
                sc -= 24.0 * cap_excess + 22.0 * util_ws + 26.0 * util_run + 12.0 * util_mem;
            } else {
                sc += 22.0 * ((double)(Mk - pm_after) * inv_M1) - 20.0 * util_run;
            }
            sc += 0.01 * k;

            cands[nc] = k;
            cscores[nc] = sc;
            nc++;
        }

        if (nc == 0) return -1;
        int best_idx = 0;
        for (int i = 1; i < nc; ++i) {
            if (cscores[i] > cscores[best_idx]) best_idx = i;
        }
        int best_k = cands[best_idx];
        if (!check_banker || is_banker_safe(id, v, best_k)) return best_k;
        if (nc == 1) return -1;
        for (int i = best_idx; i + 1 < nc; ++i) {
            cands[i] = cands[i + 1];
            cscores[i] = cscores[i + 1];
        }
        nc--;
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
            if (is_banker_safe(id, v, k)) {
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

    void build_sorted_waiting_meta(const Policy& pol) {
        size_t nw = sorted_waiting.size();
        suffix_min_root_mem.resize(nw);
        suffix_min_ws.resize(nw);
        size_t nb = (nw + 15) >> 4;
        block_min_root.assign(nb, numeric_limits<long long>::max());
        block_min_ws.assign(nb, numeric_limits<long long>::max());
        long long mr = numeric_limits<long long>::max();
        long long mw = numeric_limits<long long>::max();
        for (size_t i = nw; i-- > 0; ) {
            int id = sorted_waiting[i].second;
            const TaskGraph& tg = inst->tasks[id];
            long long rm = tg.min_root_out;
            long long ws = min(compute_ws_base(tg, pol), ts[id].rem_s_total);
            if (rm < mr) mr = rm;
            if (ws < mw) mw = ws;
            suffix_min_root_mem[i] = mr;
            suffix_min_ws[i] = mw;
            size_t b = i >> 4;
            if (rm < block_min_root[b]) block_min_root[b] = rm;
            if (ws < block_min_ws[b]) block_min_ws[b] = ws;
        }
        wait_cursor = 0;
    }

    void ensure_online_wait_index(const Policy& pol) {
        if (!online_idx_valid || !waiting_pol_same(online_idx_pol, pol)) {
            online_idx_valid = true;
            online_idx_pol = pol;
            online_new_ids.clear();
            online_buf.clear();
            sorted_waiting.clear();
            sorted_waiting.reserve(waiting_tasks.size());
            for (int id : waiting_tasks) {
                if (ts[id].state == 0) {
                    sorted_waiting.push_back({task_priority(id, pol), id});
                }
            }
            sort(sorted_waiting.begin(), sorted_waiting.end());
            build_sorted_waiting_meta(pol);
            return;
        }
        if (!online_new_ids.empty()) {
            for (int id : online_new_ids) {
                if (ts[id].state == 0) {
                    online_buf.push_back({task_priority(id, pol), id});
                }
            }
            online_new_ids.clear();
        }
        if (!online_buf.empty()) {
            size_t k = 0;
            for (size_t i = 0; i < online_buf.size(); ++i) {
                if (ts[online_buf[i].second].state == 0) online_buf[k++] = online_buf[i];
            }
            online_buf.resize(k);
        }
        advance_wait_cursor();
        bool need_merge = (online_buf.size() >= 64) ||
                          (sorted_waiting.size() > wait_cursor + waiting_tasks.size() * 2 + 128);
        if (need_merge) {
            size_t keep = 0;
            for (size_t i = wait_cursor; i < sorted_waiting.size(); ++i) {
                if (ts[sorted_waiting[i].second].state == 0) {
                    sorted_waiting[keep++] = sorted_waiting[i];
                }
            }
            sorted_waiting.resize(keep);
            if (!online_buf.empty()) {
                sort(online_buf.begin(), online_buf.end());
                size_t mid = sorted_waiting.size();
                sorted_waiting.insert(sorted_waiting.end(), online_buf.begin(), online_buf.end());
                inplace_merge(sorted_waiting.begin(), sorted_waiting.begin() + (ptrdiff_t)mid, sorted_waiting.end());
                online_buf.clear();
            }
            build_sorted_waiting_meta(pol);
        }
    }

    void dispatch_at(long long launch_t, const Policy& pol, vector<Decision>& out_decs,
                     const vector<double>* task_mult = nullptr,
                     const vector<int>* pref_gpu = nullptr,
                     const vector<uint8_t>* cp_fastlane = nullptr) {
        if (offline_sorted_mode) advance_wait_cursor();
        else if (!waiting_tasks.empty()) ensure_online_wait_index(pol);

        int total_free_slots = 0;
        long long max_free_gpu = 0;
        for (int k = 1; k <= K; ++k) {
            int fs = B - running[k];
            total_free_slots += fs;
            if (fs > 0) max_free_gpu = max(max_free_gpu, inst->M[k] - peak_mem[k]);
        }
        if (total_free_slots == 0) return;
        if (live_tasks.empty() && !has_waiting_tasks()) return;

        const bool chk_banker = !pol.no_banker;
        // Phase 0: Targeted F_cap PREWARM (runs BEFORE Phase 1 so it works even on B=1 / B=2!)
        int dormant_cnt = (int)live_tasks.size() - active_count;
        bool allow_pw = offline_sorted_mode || (dormant_cnt < max(24, K * 6));
        if (pol.f_cap > 0 && allow_pw && has_waiting_tasks()) {
            static vector<int> urgent_roots;
            urgent_roots.clear();
            if (offline_sorted_mode) {
                for (size_t i = wait_cursor; i < sorted_waiting.size(); ++i) {
                    int id = sorted_waiting[i].second;
                    if (ts[id].state != 0) continue;
                    if ((launch_t - inst->tasks[id].arrival) >= pol.f_cap) {
                        if (inst->tasks[id].min_root_out <= max_free_gpu) {
                            urgent_roots.push_back(id);
                            if (urgent_roots.size() >= 64) break;
                        }
                    }
                }
            } else {
                while (online_arr_head < online_arrival_q.size() && ts[online_arrival_q[online_arr_head]].state != 0) {
                    online_arr_head++;
                }
                int scanned_pw = 0;
                for (size_t i = online_arr_head; i < online_arrival_q.size(); ++i) {
                    int id = online_arrival_q[i];
                    if (ts[id].state != 0) continue;
                    if ((launch_t - inst->tasks[id].arrival) < pol.f_cap) break;
                    if (++scanned_pw > 256) break;
                    if (inst->tasks[id].min_root_out <= max_free_gpu) {
                        urgent_roots.push_back(id);
                        if (urgent_roots.size() >= 64) break;
                    }
                }
            }
            if (!urgent_roots.empty()) {
                sort(urgent_roots.begin(), urgent_roots.end(), [&](int a, int b) {
                    if (inst->tasks[a].arrival != inst->tasks[b].arrival)
                        return inst->tasks[a].arrival < inst->tasks[b].arrival;
                    return inst->tasks[a].min_root_out < inst->tasks[b].min_root_out;
                });
                int launched_pw = 0;
                int max_pw = max(1, min(total_free_slots, max(2, K)));
                for (int id : urgent_roots) {
                    if (total_free_slots <= 0 || launched_pw >= max_pw) break;
                    const TaskGraph& tg = inst->tasks[id];
                    int r = tg.prewarm_root;
                    long long cur_max_free = 0;
                    for (int k = 1; k <= K; ++k) {
                        if (running[k] < B) cur_max_free = max(cur_max_free, inst->M[k] - peak_mem[k]);
                    }
                    if ((double)tg.out_mem[r] <= pol.f_mem_cap * (double)cur_max_free) {
                        int g = pick_gpu(id, r, pol, chk_banker, 0, false);
                        if (g != -1) {
                            TaskRunState& st = ts[id];
                            for (int ri = st.ready_beg; ri < st.ready_end; ++ri) {
                                if (ready_flat[ri] == r) {
                                    ready_flat[ri] = ready_flat[st.ready_end - 1];
                                    st.ready_end--;
                                    break;
                                }
                            }
                            commit_launch(id, r, g, launch_t, out_decs, pol, true);
                            total_free_slots--;
                            launched_pw++;
                        }
                    }
                }
                if (offline_sorted_mode) advance_wait_cursor();
            }
        }

        if (total_free_slots <= 0) return;

        // Phase 0B: 1-Slot Critical-Path Fast-Lane for targeted max_C bottleneck tasks!
        // Advances ONLY zero-slack critical-path kernels of fast-laned tasks (1 slot each),
        // leaving all their non-critical branches in normal SRPT order so sum_D stays minimal!
        if (cp_fastlane && !cp_fastlane->empty() && total_free_slots > 0) {
            for (int id = 1; id <= inst->N && total_free_slots > 0; ++id) {
                if (!(*cp_fastlane)[id]) continue;
                TaskRunState& st = ts[id];
                if (st.state == 3 || st.ready_beg >= st.ready_end) continue;
                const TaskGraph& tg = inst->tasks[id];
                int best_ri = -1;
                long long best_bl = -1;
                for (int ri = st.ready_beg; ri < st.ready_end; ++ri) {
                    int v = ready_flat[ri];
                    if (tg.blevel[v] > best_bl) {
                        best_bl = tg.blevel[v];
                        best_ri = ri;
                    }
                }
                if (best_ri == -1) continue;
                int v = ready_flat[best_ri];
                if (st.state == 0 || tg.static_slack[v] == 0 || st.running_cnt == 0) {
                    int pg = (pref_gpu && !pref_gpu->empty()) ? (*pref_gpu)[id] : 0;
                    int g = pick_gpu(id, v, pol, chk_banker, pg, false);
                    if (g != -1) {
                        ready_flat[best_ri] = ready_flat[st.ready_end - 1];
                        st.ready_end--;
                        commit_launch(id, v, g, launch_t, out_decs, pol, false);
                        total_free_slots--;
                    }
                }
            }
            if (offline_sorted_mode) advance_wait_cursor();
            if (total_free_slots <= 0) return;
        }

        max_free_gpu = 0;
        long long max_ws_avail = 0;
        bool any_empty_gpu = false;
        long long max_empty_M = 0;
        for (int k = 1; k <= K; ++k) {
            if (running[k] < B) {
                max_free_gpu = max(max_free_gpu, inst->M[k] - peak_mem[k]);
                if (active_on_gpu[k] == 0) {
                    any_empty_gpu = true;
                    if (inst->M[k] > max_empty_M) max_empty_M = inst->M[k];
                }
                long long cap_ws = (pol.ws_oversub > 0.0) ? (long long)(pol.ws_oversub * (double)inst->M[k]) : inst->M[k];
                max_ws_avail = max(max_ws_avail, cap_ws - ws_reserved[k]);
            }
        }

        static vector<pair<double, int>> cand_tasks;
        cand_tasks.clear();
        for (int id : live_tasks) {
            if (ts[id].ready_beg < ts[id].ready_end) {
                cand_tasks.push_back({task_priority(id, pol, task_mult, cp_fastlane, launch_t), id});
            }
        }

        double best_waiting_pri = numeric_limits<double>::max();
        bool can_admit_new = (pol.max_active == 0 || active_count < pol.max_active);
        if (has_waiting_tasks()) {
            if (offline_sorted_mode) {
                if (wait_cursor < sorted_waiting.size()) {
                    best_waiting_pri = sorted_waiting[wait_cursor].first;
                }
                if (can_admit_new && wait_cursor < sorted_waiting.size()) {
                    bool skip_all_w = (suffix_min_root_mem[wait_cursor] > max_free_gpu) ||
                                      (pol.ws_oversub > 0.0 && !any_empty_gpu && suffix_min_ws[wait_cursor] > max_ws_avail);
                    if (!skip_all_w) {
                        int added_w = 0;
                        int max_w_probe = (K == 1 && B == 1) ? 6
                                          : ((pol.slack_weight == 0.0 && (pol.pri_mode == 0 || pol.pri_mode == 4))
                                             ? min(total_free_slots + 12, max(24, K * 2)) : min(total_free_slots + 20, max(64, K * 2)));
                        size_t scan_end = min(sorted_waiting.size(), wait_cursor + (size_t)max(256, K * 8));
                        bool chk_ws_blk = (pol.ws_oversub > 0.0 && !any_empty_gpu);
                        for (size_t i = wait_cursor; i < scan_end && added_w < max_w_probe; ) {
                            if ((i & 15) == 0) {
                                if (suffix_min_root_mem[i] > max_free_gpu) break;
                                if (chk_ws_blk && suffix_min_ws[i] > max_ws_avail) break;
                                size_t blk = i >> 4;
                                if (block_min_root[blk] > max_free_gpu || (chk_ws_blk && block_min_ws[blk] > max_ws_avail)) {
                                    i += 16;
                                    continue;
                                }
                            }
                            int id = sorted_waiting[i].second;
                            i++;
                            if (ts[id].state != 0) continue;
                            const TaskGraph& tg = inst->tasks[id];
                            if (tg.min_root_out > max_free_gpu) continue;
                            long long need_ws = min(compute_ws_base(tg, pol), ts[id].rem_s_total);
                            bool ok_empty = any_empty_gpu && (pol.allow_small_home || tg.seq_peak <= max_empty_M || max_empty_M == inst->M[1]);
                            if (pol.ws_oversub > 0.0 && !ok_empty && need_ws > max_ws_avail) continue;
                            cand_tasks.push_back(sorted_waiting[i - 1]);
                            added_w++;
                        }
                    }
                }
            } else {
                advance_wait_cursor();
                if (wait_cursor < sorted_waiting.size()) {
                    best_waiting_pri = sorted_waiting[wait_cursor].first;
                }
                for (const auto& pr : online_buf) {
                    int id = pr.second;
                    if (ts[id].state != 0) continue;
                    if (pr.first < best_waiting_pri) best_waiting_pri = pr.first;
                    if (!can_admit_new) continue;
                    const TaskGraph& tg = inst->tasks[id];
                    if (tg.min_root_out > max_free_gpu) continue;
                    long long need_ws = min(compute_ws_base(tg, pol), ts[id].rem_s_total);
                    bool ok_empty = any_empty_gpu && (pol.allow_small_home || tg.seq_peak <= max_empty_M || max_empty_M == inst->M[1]);
                    if (pol.ws_oversub > 0.0 && !ok_empty && need_ws > max_ws_avail) continue;
                    cand_tasks.push_back(pr);
                }
                if (can_admit_new && wait_cursor < sorted_waiting.size()) {
                    bool skip_all_w = (suffix_min_root_mem[wait_cursor] > max_free_gpu) ||
                                      (pol.ws_oversub > 0.0 && !any_empty_gpu && suffix_min_ws[wait_cursor] > max_ws_avail);
                    if (!skip_all_w) {
                        int added_w = 0;
                        int max_w_probe = (K == 1 && B == 1) ? 6
                                          : ((pol.slack_weight == 0.0 && (pol.pri_mode == 0 || pol.pri_mode == 4))
                                             ? min(total_free_slots + 12, max(24, K * 2)) : min(total_free_slots + 20, max(64, K * 2)));
                        size_t scan_end = min(sorted_waiting.size(), wait_cursor + (size_t)max(256, K * 8));
                        bool chk_ws_blk = (pol.ws_oversub > 0.0 && !any_empty_gpu);
                        for (size_t i = wait_cursor; i < sorted_waiting.size() && added_w < max_w_probe; ) {
                            if (i >= scan_end && added_w >= 4) break;
                            if ((i & 15) == 0) {
                                if (suffix_min_root_mem[i] > max_free_gpu) break;
                                if (chk_ws_blk && suffix_min_ws[i] > max_ws_avail) break;
                                size_t blk = i >> 4;
                                if (block_min_root[blk] > max_free_gpu || (chk_ws_blk && block_min_ws[blk] > max_ws_avail)) {
                                    i += 16;
                                    continue;
                                }
                            }
                            int id = sorted_waiting[i].second;
                            i++;
                            if (ts[id].state != 0) continue;
                            const TaskGraph& tg = inst->tasks[id];
                            if (tg.min_root_out > max_free_gpu) continue;
                            long long need_ws = min(compute_ws_base(tg, pol), ts[id].rem_s_total);
                            bool ok_empty = any_empty_gpu && (pol.allow_small_home || tg.seq_peak <= max_empty_M || max_empty_M == inst->M[1]);
                            if (pol.ws_oversub > 0.0 && !ok_empty && need_ws > max_ws_avail) continue;
                            cand_tasks.push_back(sorted_waiting[i - 1]);
                            added_w++;
                        }
                    }
                }
            }
        }
        sort(cand_tasks.begin(), cand_tasks.end());

        long long tot_used = 0;
        for (int k = 1; k <= K; ++k) tot_used += peak_mem[k];
        bool mem_tight = ((double)tot_used * inst->inv_sum_M) >= pol.mem_tight_thr;

        auto refresh_free = [&]() {
            long long mf = 0, tu = 0;
            for (int k = 1; k <= K; ++k) {
                tu += peak_mem[k];
                if (running[k] < B) {
                    long long f = inst->M[k] - peak_mem[k];
                    if (f > mf) mf = f;
                }
            }
            max_free_gpu = mf;
            mem_tight = ((double)tu * inst->inv_sum_M) >= pol.mem_tight_thr;
        };

        long long hp_unlock_wait = numeric_limits<long long>::max();
        double hp_active_pri = numeric_limits<double>::max();
        if (pol.holdback_slow && active_count > 0) {
            for (int id : live_tasks) {
                TaskRunState& st = ts[id];
                if (st.state == 2 && st.running_cnt > 0 && st.unscheduled_cnt > 0) {
                    double pri = task_priority(id, pol, task_mult);
                    if (pri < hp_active_pri) hp_active_pri = pri;
                    if (st.soonest_fin < 0) {
                        const TaskGraph& tg = inst->tasks[id];
                        const int8_t* sg = sched_gpu_flat.data() + tg.node_off - 1;
                        const long long* nf = node_fin_flat.data() + tg.node_off - 1;
                        long long mn = numeric_limits<long long>::max();
                        for (int v = 1; v <= tg.n; ++v) {
                            if (sg[v] != 0 && nf[v] > launch_t && nf[v] < mn) mn = nf[v];
                        }
                        st.soonest_fin = mn;
                    }
                    if (st.soonest_fin > launch_t && st.soonest_fin < numeric_limits<long long>::max()) {
                        long long dt = st.soonest_fin - launch_t;
                        if (dt < hp_unlock_wait) hp_unlock_wait = dt;
                    }
                }
            }
        }

        if (pol.edf_beta > 0.0) {
            struct ECandD {
                double kpri;
                double d_tie;
                long long tb;
                int id;
                int v;
                int lazy_slot;
                bool operator>(const ECandD& o) const {
                    if (kpri != o.kpri) return kpri > o.kpri;
                    if (d_tie != o.d_tie) return d_tie > o.d_tie;
                    if (tb != o.tb) return tb > o.tb;
                    return id > o.id;
                }
            };
            struct ELazyD {
                int id;
                int best_v;
                double hat_D;
                bool mt_snap;
            };
            static MinHeap<ECandD> kheap;
            static vector<ELazyD> lazy_tasks;
            kheap.clear();
            lazy_tasks.clear();
            long long cum_w = 0;
            double cum_ma = 0.0;
            int wait_added = 0;
            for (size_t ci = 0; ci < cand_tasks.size(); ++ci) {
                const auto& pr = cand_tasks[ci];
                int id = pr.second;
                const TaskRunState& st = ts[id];
                if (st.ready_beg >= st.ready_end) continue;
                if (pol.max_active > 0 && st.state != 2 && active_count >= pol.max_active) continue;
                if (st.state == 1 && active_count > 0 && pr.first > best_waiting_pri * 1.02) continue;
                if (st.state == 0) {
                    if (wait_added >= max(40, K * 2)) continue;
                    wait_added++;
                }
                const TaskGraph& tg = inst->tasks[id];
                double prev_load = pol.edf_beta * max((double)cum_w * inst->inv_KB, cum_ma * inst->inv_sum_M);
                long long ow = st.rem_work;
                double rma = (double)st.rem_mem_area;
                if (pol.use_lp_ws && tg.mem_area > 0) {
                    rma *= ((double)tg.lp_mem_area / (double)tg.mem_area);
                }
                cum_w += ow;
                cum_ma += rma;
                double own_load = pol.edf_beta * max((double)ow * inst->inv_KB, rma * inst->inv_sum_M);
                int best_v = -1;
                long long max_bl = 0, best_bl = -1, best_tb = numeric_limits<long long>::max();
                int feas_cnt = 0;
                for (int idx = st.ready_beg; idx < st.ready_end; ++idx) {
                    int v = ready_flat[idx];
                    long long bl = tg.blevel[v];
                    if (bl > max_bl) max_bl = bl;
                    if (tg.out_mem[v] <= max_free_gpu) {
                        feas_cnt++;
                        long long tb = mem_tight ? (tg.out_mem[v] - tg.in_mem[v]) : -bl;
                        if (best_v == -1 || bl > best_bl || (bl == best_bl && tb < best_tb)) {
                            best_v = v; best_bl = bl; best_tb = tb;
                        }
                    }
                }
                if (best_v == -1) continue;
                double hat_D = max((double)st.proj_sink, (double)launch_t + prev_load + max((double)max_bl, own_load));
                int lslot = -1;
                if (feas_cnt > 1) {
                    lslot = (int)lazy_tasks.size();
                    lazy_tasks.push_back({id, best_v, hat_D, mem_tight});
                }
                kheap.push({hat_D - (double)best_bl, hat_D, best_tb, id, best_v, lslot});
            }
            auto push_lazy_rest_d = [&](int lslot) {
                const ELazyD& lt = lazy_tasks[lslot];
                const TaskRunState& st = ts[lt.id];
                const TaskGraph& tg = inst->tasks[lt.id];
                for (int idx = st.ready_beg; idx < st.ready_end; ++idx) {
                    int v = ready_flat[idx];
                    if (v == lt.best_v || tg.out_mem[v] > max_free_gpu) continue;
                    long long bl = tg.blevel[v];
                    long long tb = lt.mt_snap ? (tg.out_mem[v] - tg.in_mem[v]) : -bl;
                    kheap.push({lt.hat_D - (double)bl, lt.hat_D, tb, lt.id, v, -1});
                }
            };
            long long min_jit_wake = numeric_limits<long long>::max();
            int consec_wait_fail = 0;
            while (total_free_slots > 0 && !kheap.empty()) {
                ECandD kc = kheap.top();
                kheap.pop();
                int id = kc.id, v = kc.v;
                TaskRunState& st = ts[id];
                if (pol.max_active > 0 && st.state != 2 && active_count >= pol.max_active) continue;
                if (st.state == 0 && consec_wait_fail >= 14) continue;
                const TaskGraph& tg = inst->tasks[id];
                if (tg.out_mem[v] > max_free_gpu) {
                    if (kc.lazy_slot >= 0) push_lazy_rest_d(kc.lazy_slot);
                    continue;
                }
                if ((pol.jit_mem || pol.lp_exec_mode > 0) && st.state == 2) {
                    long long wake = jit_defer_until(id, v, launch_t, pol, mem_tight);
                    if (wake > launch_t) {
                        if (wake < min_jit_wake) min_jit_wake = wake;
                        if (kc.lazy_slot >= 0) push_lazy_rest_d(kc.lazy_slot);
                        continue;
                    }
                }
                bool was_waiting = (st.state == 0);
                int pg = (pref_gpu && !pref_gpu->empty()) ? (*pref_gpu)[id] : 0;
                int g = pick_gpu(id, v, pol, chk_banker, pg, true, max_free_gpu);
                if (g != -1) {
                    for (int ri = st.ready_beg; ri < st.ready_end; ++ri) {
                        if (ready_flat[ri] == v) {
                            ready_flat[ri] = ready_flat[st.ready_end - 1];
                            st.ready_end--;
                            break;
                        }
                    }
                    commit_launch(id, v, g, launch_t, out_decs, pol, false);
                    total_free_slots--;
                    refresh_free();
                    if (was_waiting) consec_wait_fail = 0;
                    if (kc.lazy_slot >= 0 && total_free_slots > 0) push_lazy_rest_d(kc.lazy_slot);
                } else {
                    if (was_waiting && (pol.allow_small_home || tg.seq_peak <= max_free_gpu)) consec_wait_fail++;
                    if (kc.lazy_slot >= 0) push_lazy_rest_d(kc.lazy_slot);
                }
            }
            if (min_jit_wake < numeric_limits<long long>::max() && (jit_pq.empty() || min_jit_wake < jit_pq.top())) {
                jit_pq.push(min_jit_wake);
            }
        } else if (pol.slack_weight > 0.0) {
            // Exact lazy min-heap Slack-Aware Global Kernel Priority!
            struct KCand {
                double kpri;
                long long tie; // negative blevel or mem-release tie-break
                int id;
                int v;
                int lazy_slot; // >= 0 if remaining ready kernels of this task are not yet pushed
                bool operator>(const KCand& o) const {
                    if (kpri != o.kpri) return kpri > o.kpri;
                    if (tie != o.tie) return tie > o.tie;
                    return id > o.id;
                }
            };
            struct LazyTask {
                int id;
                int best_v;
                double task_pri;
                double inv_cp;
                long long proj_c;
                bool mt_snap;
            };
            static MinHeap<KCand> kheap;
            static vector<LazyTask> lazy_tasks;
            kheap.clear();
            lazy_tasks.clear();
            size_t ci = 0;
            int wait_added = 0;
            long long min_jit_wake = numeric_limits<long long>::max();
            int consec_wait_fail = 0;

            auto expand_one = [&]() {
                const auto& pr = cand_tasks[ci++];
                int id = pr.second;
                const TaskRunState& st = ts[id];
                if (st.ready_beg >= st.ready_end) return;
                if (pol.max_active > 0 && st.state != 2 && active_count >= pol.max_active) return;
                if (st.state == 1 && active_count > 0 && pr.first > best_waiting_pri * 1.02) return;
                if (st.state == 0) {
                    if (wait_added >= max(40, K * 2)) return;
                    wait_added++;
                }
                const TaskGraph& tg = inst->tasks[id];
                int rcnt = st.ready_end - st.ready_beg;
                if (rcnt == 1) {
                    int v = ready_flat[st.ready_beg];
                    if (tg.out_mem[v] > max_free_gpu) return;
                    long long proj_c = max(st.proj_sink, launch_t + tg.blevel[v]);
                    long long dyn_sl = proj_c - (launch_t + tg.blevel[v]);
                    double sl_ratio = (dyn_sl > 0) ? ((double)dyn_sl / (double)max(1LL, proj_c - launch_t)) : 0.0;
                    kheap.push({pr.first * (1.0 + pol.slack_weight * sl_ratio), -tg.blevel[v], id, v, -1});
                    return;
                }
                long long max_bl = 0;
                for (int idx = st.ready_beg; idx < st.ready_end; ++idx) {
                    int v = ready_flat[idx];
                    if (tg.blevel[v] > max_bl) max_bl = tg.blevel[v];
                }
                long long proj_c = max(st.proj_sink, launch_t + max_bl);
                double inv_cp = 1.0 / (double)max(1LL, proj_c - launch_t);
                if (rcnt <= 4) {
                    for (int idx = st.ready_beg; idx < st.ready_end; ++idx) {
                        int v = ready_flat[idx];
                        if (tg.out_mem[v] > max_free_gpu) continue;
                        long long dyn_sl = proj_c - (launch_t + tg.blevel[v]);
                        if (dyn_sl < 0) dyn_sl = 0;
                        double sl_ratio = (double)dyn_sl * inv_cp;
                        long long tb = mem_tight ? (tg.out_mem[v] - tg.in_mem[v]) : -tg.blevel[v];
                        kheap.push({pr.first * (1.0 + pol.slack_weight * sl_ratio), tb, id, v, -1});
                    }
                    return;
                }
                int best_v = -1;
                double best_kp = numeric_limits<double>::max();
                long long best_tb = numeric_limits<long long>::max();
                int feas_cnt = 0;
                for (int idx = st.ready_beg; idx < st.ready_end; ++idx) {
                    int v = ready_flat[idx];
                    if (tg.out_mem[v] > max_free_gpu) continue;
                    feas_cnt++;
                    long long dyn_sl = proj_c - (launch_t + tg.blevel[v]);
                    if (dyn_sl < 0) dyn_sl = 0;
                    double kp = pr.first * (1.0 + pol.slack_weight * ((double)dyn_sl * inv_cp));
                    long long tb = mem_tight ? (tg.out_mem[v] - tg.in_mem[v]) : -tg.blevel[v];
                    if (best_v == -1 || kp < best_kp || (kp == best_kp && tb < best_tb)) {
                        best_v = v;
                        best_kp = kp;
                        best_tb = tb;
                    }
                }
                if (best_v != -1) {
                    int lslot = -1;
                    if (feas_cnt > 1) {
                        lslot = (int)lazy_tasks.size();
                        lazy_tasks.push_back({id, best_v, pr.first, inv_cp, proj_c, mem_tight});
                    }
                    kheap.push({best_kp, best_tb, id, best_v, lslot});
                }
            };

            auto push_lazy_rest = [&](int lslot) {
                const LazyTask& lt = lazy_tasks[lslot];
                const TaskRunState& st = ts[lt.id];
                const TaskGraph& tg = inst->tasks[lt.id];
                for (int idx = st.ready_beg; idx < st.ready_end; ++idx) {
                    int v = ready_flat[idx];
                    if (v == lt.best_v || tg.out_mem[v] > max_free_gpu) continue;
                    long long dyn_sl = lt.proj_c - (launch_t + tg.blevel[v]);
                    if (dyn_sl < 0) dyn_sl = 0;
                    double kp = lt.task_pri * (1.0 + pol.slack_weight * ((double)dyn_sl * lt.inv_cp));
                    long long tb = lt.mt_snap ? (tg.out_mem[v] - tg.in_mem[v]) : -tg.blevel[v];
                    kheap.push({kp, tb, lt.id, v, -1});
                }
            };

            while (total_free_slots > 0) {
                while (ci < cand_tasks.size() && (kheap.empty() || cand_tasks[ci].first <= kheap.top().kpri)) {
                    expand_one();
                }
                if (kheap.empty()) break;
                KCand kc = kheap.top();
                kheap.pop();
                int id = kc.id, v = kc.v;
                TaskRunState& st = ts[id];
                if (pol.max_active > 0 && st.state != 2 && active_count >= pol.max_active) continue;
                if (st.state == 0 && consec_wait_fail >= 14) continue;
                const TaskGraph& tg = inst->tasks[id];
                if (tg.out_mem[v] > max_free_gpu) {
                    if (kc.lazy_slot >= 0) push_lazy_rest(kc.lazy_slot);
                    continue;
                }
                if ((pol.jit_mem || pol.lp_exec_mode > 0) && st.state == 2) {
                    long long wake = jit_defer_until(id, v, launch_t, pol, mem_tight);
                    if (wake > launch_t) {
                        if (wake < min_jit_wake) min_jit_wake = wake;
                        if (kc.lazy_slot >= 0) push_lazy_rest(kc.lazy_slot);
                        continue;
                    }
                }
                bool was_waiting = (st.state == 0);
                int pg = (pref_gpu && !pref_gpu->empty()) ? (*pref_gpu)[id] : 0;
                int g = pick_gpu(id, v, pol, chk_banker, pg, true, max_free_gpu);
                if (g != -1) {
                    for (int ri = st.ready_beg; ri < st.ready_end; ++ri) {
                        if (ready_flat[ri] == v) {
                            ready_flat[ri] = ready_flat[st.ready_end - 1];
                            st.ready_end--;
                            break;
                        }
                    }
                    commit_launch(id, v, g, launch_t, out_decs, pol, false);
                    total_free_slots--;
                    refresh_free();
                    if (was_waiting) consec_wait_fail = 0;
                    if (kc.lazy_slot >= 0 && total_free_slots > 0) push_lazy_rest(kc.lazy_slot);
                } else {
                    if (was_waiting && (pol.allow_small_home || tg.seq_peak <= max_free_gpu)) consec_wait_fail++;
                    if (kc.lazy_slot >= 0) push_lazy_rest(kc.lazy_slot);
                }
            }
            if (min_jit_wake < numeric_limits<long long>::max() &&
                (jit_pq.empty() || min_jit_wake < jit_pq.top())) {
                jit_pq.push(min_jit_wake);
            }
        } else {
            long long min_jit_wake = numeric_limits<long long>::max();
            int consec_wait_fail = 0;
            int max_wait_fail = (pol.pri_mode == 0) ? 10 : 18;
            for (const auto& pr : cand_tasks) {
                if (total_free_slots <= 0) break;
                int id = pr.second;
                TaskRunState& st = ts[id];
                if (st.ready_beg >= st.ready_end) continue;

                if (pol.max_active > 0 && st.state != 2 && active_count >= pol.max_active) continue;
                // Dormant PREWARM guard: never accidentally promote a low-priority prewarmed task
                // to ACTIVE while higher-priority waiting tasks remain unstarted!
                if (st.state == 1 && active_count > 0 && pr.first > best_waiting_pri * 1.02) continue;
                if (st.state == 0 && consec_wait_fail >= max_wait_fail) continue;

                const TaskGraph& tg = inst->tasks[id];

                if (pol.holdback_slow && st.state != 2 && active_count > 0 &&
                    total_free_slots <= max(K, 4) &&
                    hp_unlock_wait < numeric_limits<long long>::max() &&
                    pr.first > hp_active_pri * 2.2) {
                    int v0 = ready_flat[st.ready_beg];
                    if ((double)tg.tau[v0] > pol.holdback_ratio * (double)hp_unlock_wait) continue;
                }

                if (st.ready_end - st.ready_beg > 1) {
                    sort(ready_flat.begin() + st.ready_beg, ready_flat.begin() + st.ready_end, [&](int a, int b) {
                        if (pol.kernel_mode == 4) {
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

                int kept = st.ready_beg;
                for (int idx = st.ready_beg; idx < st.ready_end; ++idx) {
                    int v = ready_flat[idx];
                    if (total_free_slots <= 0 || tg.out_mem[v] > max_free_gpu) {
                        ready_flat[kept++] = v;
                        continue;
                    }
                    if ((pol.jit_mem || pol.lp_exec_mode > 0) && st.state == 2) {
                        long long wake = jit_defer_until(id, v, launch_t, pol, mem_tight);
                        if (wake > launch_t) {
                            if (wake < min_jit_wake) min_jit_wake = wake;
                            ready_flat[kept++] = v;
                            continue;
                        }
                    }
                    int g = pick_gpu(id, v, pol, chk_banker, pg, true, max_free_gpu);
                    if (g != -1) {
                        commit_launch(id, v, g, launch_t, out_decs, pol, false);
                        total_free_slots--;
                        launched_any = true;
                        refresh_free();
                    } else {
                        ready_flat[kept++] = v;
                    }
                }
                st.ready_end = kept;

                if (was_waiting) {
                    if (launched_any) consec_wait_fail = 0;
                    else if (tg.seq_peak <= max_free_gpu) consec_wait_fail++;
                }
            }
            if (min_jit_wake < numeric_limits<long long>::max() &&
                (jit_pq.empty() || min_jit_wake < jit_pq.top())) {
                jit_pq.push(min_jit_wake);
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
                else if (K >= 2) {
                    // Honor Multi-GPU Drain Certificate: check largest-free GPU & any GPU holding live tensors!
                    int best_g = 1;
                    long long best_fg = inst->M[1] - peak_mem[1];
                    for (int k = 2; k <= K; ++k) {
                        long long fg = inst->M[k] - peak_mem[k];
                        if (fg > best_fg) { best_fg = fg; best_g = k; }
                    }
                    if (best_g != 1 && best_g != st.home_gpu && best_fg >= compute_H_for_gpu(id, best_g)) {
                        drain_g = best_g;
                    } else {
                        const long long* lp = live_ptr(id);
                        for (int k = 2; k <= K; ++k) {
                            if (k == st.home_gpu || k == best_g || lp[k] <= 0) continue;
                            if (inst->M[k] - peak_mem[k] >= compute_H_for_gpu(id, k)) {
                                drain_g = k;
                                break;
                            }
                        }
                    }
                }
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
                const int8_t* sg = sched_gpu_flat.data() + tg.node_off - 1;
                for (int v : tg.safe_order) {
                    if (sg[v] == 0) {
                        for (int ri = st.ready_beg; ri < st.ready_end; ++ri) {
                            if (ready_flat[ri] == v) {
                                ready_flat[ri] = ready_flat[st.ready_end - 1];
                                st.ready_end--;
                                break;
                            }
                        }
                        commit_launch(best_live, v, best_drain_g, launch_t, out_decs, pol, false);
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
                        const TaskGraph& tg = inst->tasks[id];
                        if (peak_mem[1] + tg.out_mem[tg.safe_first] <= inst->M[1]) {
                            best_id = id;
                            break;
                        }
                    }
                } else {
                    for (int id : waiting_tasks) {
                        const TaskGraph& tg = inst->tasks[id];
                        if (peak_mem[1] + tg.out_mem[tg.safe_first] <= inst->M[1]) {
                            if (best_id == -1 || tg.total_work < inst->tasks[best_id].total_work) {
                                best_id = id;
                            }
                        }
                    }
                }
                if (best_id != -1) {
                    const TaskGraph& tg = inst->tasks[best_id];
                    TaskRunState& st = ts[best_id];
                    int v0 = tg.safe_first;
                    for (int ri = st.ready_beg; ri < st.ready_end; ++ri) {
                        if (ready_flat[ri] == v0) {
                            ready_flat[ri] = ready_flat[st.ready_end - 1];
                            st.ready_end--;
                            break;
                        }
                    }
                    commit_launch(best_id, v0, 1, launch_t, out_decs, pol, false);
                }
            }
        }
    }

    long long simulate_edf(long long start_launch_t, const Policy& pol,
                           const vector<long long>& init_D, double alpha,
                           vector<Decision>& out_decs,
                           const vector<int>* pref_gpu = nullptr,
                           long long cutoff_V = numeric_limits<long long>::max(),
                           double hard_cpu_limit_ms = 0.0) {
        out_decs.clear();
        offline_sorted_mode = true;
        track_par_ws = pol.use_par_peak;
        vector<long long> D = init_D;

        // Sort waiting tasks by target completion time D[id] ascending (earliest-finishing first!)
        vector<int> wait_ord;
        wait_ord.reserve(waiting_tasks.size());
        for (int id : waiting_tasks) {
            if (ts[id].state == 0) wait_ord.push_back(id);
        }
        sort(wait_ord.begin(), wait_ord.end(), [&](int a, int b) {
            if (D[a] != D[b]) return D[a] < D[b];
            return inst->tasks[a].total_work < inst->tasks[b].total_work;
        });
        size_t nw = wait_ord.size();
        size_t w_head = 0;

        vector<long long> suf_rm(nw), suf_ws(nw);
        long long mr = numeric_limits<long long>::max(), mw = numeric_limits<long long>::max();
        for (size_t i = nw; i-- > 0; ) {
            int id = wait_ord[i];
            const TaskGraph& tg = inst->tasks[id];
            long long rm = tg.min_root_out;
            long long ws = min(compute_ws_base(tg, pol), ts[id].rem_s_total);
            if (rm < mr) mr = rm;
            if (ws < mw) mw = ws;
            suf_rm[i] = mr;
            suf_ws[i] = mw;
        }

        struct ECand {
            double key;
            long long d_tie;
            int id;
            int v;
            int lazy_slot;
            bool operator>(const ECand& o) const {
                if (key != o.key) return key > o.key;
                if (d_tie != o.d_tie) return d_tie > o.d_tie;
                return id > o.id;
            }
        };
        struct ELazy {
            int id;
            int best_v;
            double di;
            long long d_tie;
        };
        static MinHeap<ECand> ekheap;
        static vector<ELazy> elazy;
        static vector<int> urg;

        long long t = start_launch_t;
        long long target = inst->total_kernels_arrived;
        const bool chk_banker = !pol.no_banker;
        int sim_steps = 0;

        while (scheduled_total < target) {
            if (hard_cpu_limit_ms > 0.0 && ((++sim_steps & 127) == 0)) {
                if (process_cpu_ms() >= hard_cpu_limit_ms) return numeric_limits<long long>::max();
            }
            if (cutoff_V < numeric_limits<long long>::max()) {
                long long lb_V = cur_sum_D + (long long)rem_unfinished_cnt * t - sum_unfinished_A + sum_waiting_cp
                               + max(cur_max_C, t) + cur_max_F;
                if (lb_V > cutoff_V) return lb_V;
            }
            advance_to(t);
            while (w_head < nw && ts[wait_ord[w_head]].state != 0) w_head++;

            int total_free_slots = 0;
            long long max_free_gpu = 0, max_ws_avail = 0, max_empty_M = 0, tot_used = 0;
            bool any_empty_gpu = false;
            for (int k = 1; k <= K; ++k) {
                tot_used += peak_mem[k];
                int fs = B - running[k];
                total_free_slots += fs;
                if (fs > 0) {
                    long long fg = inst->M[k] - peak_mem[k];
                    if (fg > max_free_gpu) max_free_gpu = fg;
                    if (active_on_gpu[k] == 0) {
                        any_empty_gpu = true;
                        if (inst->M[k] > max_empty_M) max_empty_M = inst->M[k];
                    }
                    long long cap_ws = (pol.ws_oversub > 0.0) ? (long long)(pol.ws_oversub * (double)inst->M[k]) : inst->M[k];
                    max_ws_avail = max(max_ws_avail, cap_ws - ws_reserved[k]);
                }
            }
            bool mem_tight = ((double)tot_used * inst->inv_sum_M) >= pol.mem_tight_thr;
            auto refresh_free = [&]() {
                long long mf = 0, tu = 0;
                for (int k = 1; k <= K; ++k) {
                    tu += peak_mem[k];
                    if (running[k] < B) {
                        long long fg = inst->M[k] - peak_mem[k];
                        if (fg > mf) mf = fg;
                    }
                }
                max_free_gpu = mf;
                mem_tight = ((double)tu * inst->inv_sum_M) >= pol.mem_tight_thr;
            };

            long long prev_sched = scheduled_total;
            if (total_free_slots > 0) {
                // Phase 0: Preserve F_cap dormant prewarm!
                if (pol.f_cap > 0 && w_head < nw) {
                    urg.clear();
                    for (size_t i = w_head; i < nw; ++i) {
                        int id = wait_ord[i];
                        if (ts[id].state != 0) continue;
                        if ((t - inst->tasks[id].arrival) >= pol.f_cap && inst->tasks[id].min_root_out <= max_free_gpu) {
                            urg.push_back(id);
                            if (urg.size() >= 64) break;
                        }
                    }
                    if (!urg.empty()) {
                        sort(urg.begin(), urg.end(), [&](int a, int b) {
                            if (inst->tasks[a].arrival != inst->tasks[b].arrival) return inst->tasks[a].arrival < inst->tasks[b].arrival;
                            return inst->tasks[a].min_root_out < inst->tasks[b].min_root_out;
                        });
                        int max_pw = max(1, min(total_free_slots, max(2, K)));
                        int lpw = 0;
                        for (int id : urg) {
                            if (total_free_slots <= 0 || lpw >= max_pw) break;
                            const TaskGraph& tg = inst->tasks[id];
                            int r = tg.prewarm_root;
                            if ((double)tg.out_mem[r] <= pol.f_mem_cap * (double)max_free_gpu) {
                                int g = pick_gpu(id, r, pol, chk_banker, 0, false, max_free_gpu);
                                if (g != -1) {
                                    TaskRunState& st = ts[id];
                                    for (int ri = st.ready_beg; ri < st.ready_end; ++ri) {
                                        if (ready_flat[ri] == r) { ready_flat[ri] = ready_flat[st.ready_end - 1]; st.ready_end--; break; }
                                    }
                                    commit_launch(id, r, g, t, out_decs, pol, true);
                                    total_free_slots--; lpw++; refresh_free();
                                }
                            }
                        }
                        while (w_head < nw && ts[wait_ord[w_head]].state != 0) w_head++;
                    }
                }

                // Exact Lazy Min-Heap Global Latest-Start EDF Dispatch: key(i, v) = D[i] - alpha * blevel[v]
                if (total_free_slots > 0) {
                    ekheap.clear();
                    elazy.clear();
                    auto push_task_lazy = [&](int id) {
                        const TaskGraph& tg = inst->tasks[id];
                        const TaskRunState& st = ts[id];
                        int rcnt = st.ready_end - st.ready_beg;
                        if (rcnt <= 0) return;
                        long long mf = st.proj_sink;
                        int best_v = -1;
                        long long best_bl = -1;
                        int feas_cnt = 0;
                        for (int ri = st.ready_beg; ri < st.ready_end; ++ri) {
                            int v = ready_flat[ri];
                            long long bl = tg.blevel[v];
                            if (t + bl > mf) mf = t + bl;
                            if (tg.out_mem[v] <= max_free_gpu) {
                                feas_cnt++;
                                if (bl > best_bl) { best_bl = bl; best_v = v; }
                            }
                        }
                        if (mf > D[id]) D[id] = mf;
                        if (best_v == -1) return;
                        double di = (double)D[id];
                        int lslot = -1;
                        if (feas_cnt > 1) {
                            lslot = (int)elazy.size();
                            elazy.push_back({id, best_v, di, D[id]});
                        }
                        ekheap.push({di - alpha * (double)best_bl, D[id], id, best_v, lslot});
                    };

                    long long head_D = (w_head < nw) ? D[wait_ord[w_head]] : numeric_limits<long long>::max();
                    for (int id : live_tasks) {
                        if (ts[id].state == 1 && active_count > 0 && (double)D[id] > (double)head_D * 1.02) continue;
                        push_task_lazy(id);
                    }
                    bool can_admit = (pol.max_active == 0 || active_count < pol.max_active);
                    if (can_admit && w_head < nw) {
                        bool skip_w = (suf_rm[w_head] > max_free_gpu) ||
                                      (pol.ws_oversub > 0.0 && !any_empty_gpu && suf_ws[w_head] > max_ws_avail);
                        if (!skip_w) {
                            int added = 0;
                            int max_wp = min(total_free_slots + 24, max(64, K * 2));
                            size_t scan_end = min(nw, w_head + (size_t)max(256, K * 8));
                            for (size_t i = w_head; i < scan_end && added < max_wp; ++i) {
                                int id = wait_ord[i];
                                if (ts[id].state != 0) continue;
                                const TaskGraph& tg = inst->tasks[id];
                                if (tg.min_root_out > max_free_gpu) continue;
                                long long need_ws = min(compute_ws_base(tg, pol), ts[id].rem_s_total);
                                bool ok_empty = any_empty_gpu && (pol.allow_small_home || tg.seq_peak <= max_empty_M || max_empty_M == inst->M[1]);
                                if (pol.ws_oversub > 0.0 && !ok_empty && need_ws > max_ws_avail) continue;
                                push_task_lazy(id);
                                added++;
                            }
                        }
                    }

                    auto expand_lazy = [&](int lslot) {
                        const ELazy& lt = elazy[lslot];
                        const TaskRunState& st = ts[lt.id];
                        const TaskGraph& tg = inst->tasks[lt.id];
                        for (int ri = st.ready_beg; ri < st.ready_end; ++ri) {
                            int v = ready_flat[ri];
                            if (v == lt.best_v || tg.out_mem[v] > max_free_gpu) continue;
                            ekheap.push({lt.di - alpha * (double)tg.blevel[v], lt.d_tie, lt.id, v, -1});
                        }
                    };

                    long long min_jit_wake = numeric_limits<long long>::max();
                    int consec_wf = 0;
                    while (total_free_slots > 0 && !ekheap.empty()) {
                        ECand c = ekheap.top();
                        ekheap.pop();
                        TaskRunState& st = ts[c.id];
                        const TaskGraph& tg = inst->tasks[c.id];
                        if (pol.max_active > 0 && st.state != 2 && active_count >= pol.max_active) continue;
                        if (st.state == 0 && consec_wf >= 14) continue;
                        if (tg.out_mem[c.v] > max_free_gpu) {
                            if (c.lazy_slot >= 0) expand_lazy(c.lazy_slot);
                            continue;
                        }
                        if ((pol.jit_mem || pol.lp_exec_mode > 0) && st.state == 2) {
                            long long wake = jit_defer_until(c.id, c.v, t, pol, mem_tight);
                            if (wake > t) {
                                if (wake < min_jit_wake) min_jit_wake = wake;
                                if (c.lazy_slot >= 0) expand_lazy(c.lazy_slot);
                                continue;
                            }
                        }
                        bool was_w = (st.state == 0);
                        int pg = (pref_gpu && !pref_gpu->empty()) ? (*pref_gpu)[c.id] : 0;
                        int g = pick_gpu(c.id, c.v, pol, chk_banker, pg, true, max_free_gpu);
                        if (g != -1) {
                            for (int ri = st.ready_beg; ri < st.ready_end; ++ri) {
                                if (ready_flat[ri] == c.v) { ready_flat[ri] = ready_flat[st.ready_end - 1]; st.ready_end--; break; }
                            }
                            commit_launch(c.id, c.v, g, t, out_decs, pol, false);
                            total_free_slots--;
                            refresh_free();
                            if (was_w) consec_wf = 0;
                            if (c.lazy_slot >= 0 && total_free_slots > 0) expand_lazy(c.lazy_slot);
                        } else {
                            if (was_w && (pol.allow_small_home || tg.seq_peak <= max_free_gpu)) consec_wf++;
                            if (c.lazy_slot >= 0) expand_lazy(c.lazy_slot);
                        }
                    }
                    if (min_jit_wake < numeric_limits<long long>::max() && (jit_pq.empty() || min_jit_wake < jit_pq.top())) {
                        jit_pq.push(min_jit_wake);
                    }
                }
            }

            // All-idle deadlock-free fallback (mirrors Multi-GPU Drain Certificate!)
            bool any_run = false;
            for (int k = 1; k <= K; ++k) if (running[k] > 0) { any_run = true; break; }
            if (!any_run && scheduled_total < target) {
                bool lfb = false;
                int bl = -1, bdg = -1;
                for (int id : live_tasks) {
                    ensure_H(id);
                    const TaskRunState& st = ts[id];
                    int dg = -1;
                    if (inst->M[st.home_gpu] - peak_mem[st.home_gpu] >= st.H_home) dg = st.home_gpu;
                    else if (inst->M[1] - peak_mem[1] >= st.H_gpu1) dg = 1;
                    else if (K >= 2) {
                        int bg = 1; long long bfg = inst->M[1] - peak_mem[1];
                        for (int k = 2; k <= K; ++k) {
                            long long fg = inst->M[k] - peak_mem[k];
                            if (fg > bfg) { bfg = fg; bg = k; }
                        }
                        if (bg != 1 && bg != st.home_gpu && bfg >= compute_H_for_gpu(id, bg)) dg = bg;
                        else {
                            const long long* lp = live_ptr(id);
                            for (int k = 2; k <= K; ++k) {
                                if (k == st.home_gpu || k == bg || lp[k] <= 0) continue;
                                if (inst->M[k] - peak_mem[k] >= compute_H_for_gpu(id, k)) { dg = k; break; }
                            }
                        }
                    }
                    if (dg != -1 && (bl == -1 || D[id] < D[bl])) { bl = id; bdg = dg; }
                }
                if (bl != -1) {
                    TaskRunState& st = ts[bl];
                    const TaskGraph& tg = inst->tasks[bl];
                    const int8_t* sg = sched_gpu_flat.data() + tg.node_off - 1;
                    for (int v : tg.safe_order) if (sg[v] == 0) {
                        for (int ri = st.ready_beg; ri < st.ready_end; ++ri)
                            if (ready_flat[ri] == v) { ready_flat[ri] = ready_flat[st.ready_end - 1]; st.ready_end--; break; }
                        commit_launch(bl, v, bdg, t, out_decs, pol, false);
                        lfb = true; break;
                    }
                }
                if (!lfb) {
                    while (w_head < nw && ts[wait_ord[w_head]].state != 0) w_head++;
                    for (size_t i = w_head; i < nw; ++i) {
                        int id = wait_ord[i];
                        if (ts[id].state != 0) continue;
                        const TaskGraph& tg = inst->tasks[id];
                        if (peak_mem[1] + tg.out_mem[tg.safe_first] <= inst->M[1]) {
                            TaskRunState& st = ts[id];
                            int v0 = tg.safe_first;
                            for (int ri = st.ready_beg; ri < st.ready_end; ++ri)
                                if (ready_flat[ri] == v0) { ready_flat[ri] = ready_flat[st.ready_end - 1]; st.ready_end--; break; }
                            commit_launch(id, v0, 1, t, out_decs, pol, false);
                            break;
                        }
                    }
                }
            }

            if (scheduled_total >= target) break;
            long long nxt = next_event_time();
            if (pol.f_cap > 0 && w_head < nw && free_slot_mask != 0) {
                long long ef = numeric_limits<long long>::max();
                for (size_t i = w_head; i < nw; ++i) {
                    int id = wait_ord[i];
                    if (ts[id].state != 0) continue;
                    long long ft = inst->tasks[id].arrival + pol.f_cap;
                    if (ft > t && ft < ef) ef = ft;
                }
                if (ef < numeric_limits<long long>::max() && ef + 10 < nxt) nxt = ef;
            }
            if (pol.no_banker && scheduled_total == prev_sched && nxt == numeric_limits<long long>::max()) {
                return numeric_limits<long long>::max();
            }
            if (nxt == numeric_limits<long long>::max() || nxt <= t) t++;
            else t = nxt;
        }
        return cur_sum_D + cur_max_C + cur_max_F;
    }

    long long simulate_to_completion(long long start_launch_t, const Policy& pol,
                                     vector<Decision>& out_decs,
                                     const vector<double>* task_mult = nullptr,
                                     const vector<int>* pref_gpu = nullptr,
                                     const vector<uint8_t>* cp_fastlane = nullptr,
                                     long long cutoff_V = numeric_limits<long long>::max(),
                                     double hard_cpu_limit_ms = 0.0) {
        out_decs.clear();
        offline_sorted_mode = true;
        track_par_ws = pol.use_par_peak;
        sorted_waiting.clear();
        sorted_waiting.reserve(waiting_tasks.size());
        for (int id : waiting_tasks) {
            if (ts[id].state == 0) {
                sorted_waiting.push_back({task_priority(id, pol, task_mult), id});
            }
        }
        sort(sorted_waiting.begin(), sorted_waiting.end());
        build_sorted_waiting_meta(pol);

        long long t = start_launch_t;
        long long target = inst->total_kernels_arrived;
        int sim_steps = 0;
        while (scheduled_total < target) {
            if (hard_cpu_limit_ms > 0.0 && ((++sim_steps & 127) == 0)) {
                if (process_cpu_ms() >= hard_cpu_limit_ms) {
                    return numeric_limits<long long>::max();
                }
            }
            if (cutoff_V < numeric_limits<long long>::max()) {
                long long lb_V = cur_sum_D + (long long)rem_unfinished_cnt * t - sum_unfinished_A + sum_waiting_cp
                               + max(cur_max_C, t) + cur_max_F;
                if (lb_V > cutoff_V) return lb_V;
            }
            advance_to(t);
            long long prev_sched = scheduled_total;
            dispatch_at(t, pol, out_decs, task_mult, pref_gpu, cp_fastlane);
            if (scheduled_total >= target) break;

            long long nxt = next_event_time();
            if (pol.no_banker && scheduled_total == prev_sched && nxt == numeric_limits<long long>::max()) {
                // Deadlocked optimistic no_banker probe -> reject cleanly!
                return numeric_limits<long long>::max();
            }
            if (pol.f_cap > 0 && has_waiting_tasks()) {
                bool any_free = false;
                for (int k = 1; k <= K; ++k) {
                    if (running[k] < B) { any_free = true; break; }
                }
                if (any_free) {
                    long long earliest_f = numeric_limits<long long>::max();
                    for (size_t i = wait_cursor; i < sorted_waiting.size(); ++i) {
                        int id = sorted_waiting[i].second;
                        if (ts[id].state != 0) continue;
                        long long ft = inst->tasks[id].arrival + pol.f_cap;
                        if (ft > t && ft < earliest_f) earliest_f = ft;
                    }
                    if (earliest_f < numeric_limits<long long>::max() && earliest_f + 10 < nxt) nxt = earliest_f;
                }
            }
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
// ============================================================================
// Exact Tensor-Lifetime Calendar Compactor (Monotonic Pass-1 Post-Optimizer)
// ============================================================================
struct CalSeg {
    long long l, r; // half-open [l, r)
    long long mem;
    int slots;
};

struct GPUCalendar {
    long long M_cap = 0;
    int B_cap = 0;
    vector<CalSeg> segs;

    void init(long long mcap, int bcap) {
        M_cap = mcap;
        B_cap = bcap;
        segs.clear();
        segs.push_back({0, (1LL << 60), 0, 0});
    }

    void build_from_events(vector<tuple<long long, long long, int>>& evs) {
        sort(evs.begin(), evs.end());
        segs.clear();
        long long cur_t = 0, cm = 0;
        int cs = 0;
        size_t i = 0;
        while (i < evs.size()) {
            long long t = get<0>(evs[i]);
            if (t > cur_t) {
                segs.push_back({cur_t, t, cm, cs});
                cur_t = t;
            }
            while (i < evs.size() && get<0>(evs[i]) == t) {
                cm += get<1>(evs[i]);
                cs += get<2>(evs[i]);
                ++i;
            }
        }
        segs.push_back({cur_t, (1LL << 60), cm, cs});
    }

    inline size_t find_seg(long long t) const {
        size_t lo = 0, hi = segs.size();
        while (lo + 1 < hi) {
            size_t mid = (lo + hi) >> 1;
            if (segs[mid].l <= t) lo = mid;
            else hi = mid;
        }
        return lo;
    }

    void apply_profile(const vector<CalSeg>& prof, long long d, int sign) {
        if (prof.empty()) return;
        long long p_beg = prof[0].l + d, p_end = prof.back().r + d;
        size_t start_i = find_seg(p_beg);
        size_t end_i = find_seg(p_end);
        if (end_i < segs.size() && segs[end_i].l < p_end) end_i++;
        static vector<CalSeg> mid;
        mid.clear();
        size_t i = start_i, j = 0;
        long long cur = segs[i].l;
        long long pl = prof[0].l + d, pr = prof[0].r + d;
        while (i < end_i) {
            while (j < prof.size() && prof[j].r + d <= cur) {
                j++;
                if (j < prof.size()) { pl = prof[j].l + d; pr = prof[j].r + d; }
            }
            long long nxt = segs[i].r;
            long long dm = 0;
            int ds = 0;
            if (j < prof.size()) {
                if (cur < pl) nxt = min(nxt, pl);
                else {
                    nxt = min(nxt, pr);
                    dm = prof[j].mem * sign;
                    ds = prof[j].slots * sign;
                }
            }
            long long nm = segs[i].mem + dm;
            int ns = segs[i].slots + ds;
            if (!mid.empty() && mid.back().mem == nm && mid.back().slots == ns) mid.back().r = nxt;
            else mid.push_back({cur, nxt, nm, ns});
            cur = nxt;
            if (cur == segs[i].r) i++;
        }
        size_t rep_l = start_i, rep_r = end_i;
        if (rep_l > 0 && !mid.empty() && segs[rep_l - 1].mem == mid[0].mem && segs[rep_l - 1].slots == mid[0].slots) {
            mid[0].l = segs[rep_l - 1].l;
            rep_l--;
        }
        if (rep_r < segs.size() && !mid.empty() && mid.back().mem == segs[rep_r].mem && mid.back().slots == segs[rep_r].slots) {
            mid.back().r = segs[rep_r].r;
            rep_r++;
        }
        size_t old_len = rep_r - rep_l, new_len = mid.size();
        if (new_len == old_len) {
            for (size_t k = 0; k < new_len; ++k) segs[rep_l + k] = mid[k];
        } else if (new_len < old_len) {
            for (size_t k = 0; k < new_len; ++k) segs[rep_l + k] = mid[k];
            segs.erase(segs.begin() + (ptrdiff_t)(rep_l + new_len), segs.begin() + (ptrdiff_t)rep_r);
        } else {
            size_t diff = new_len - old_len;
            segs.resize(segs.size() + diff);
            for (size_t k = segs.size(); k-- > rep_r + diff; ) segs[k] = segs[k - diff];
            for (size_t k = 0; k < new_len; ++k) segs[rep_l + k] = mid[k];
        }
    }

    inline long long check_or_jump(const vector<CalSeg>& prof, long long d, long long limit_d) const {
        if (prof.empty()) return d;
        size_t j = 0, i = find_seg(prof[0].l + d);
        const size_t ns = segs.size(), np = prof.size();
        while (j < np && i < ns) {
            long long pl = prof[j].l + d, pr = prof[j].r + d;
            if (segs[i].r <= pl) { i++; continue; }
            if (pr <= segs[i].l) { j++; continue; }
            if (segs[i].mem + prof[j].mem > M_cap || segs[i].slots + prof[j].slots > B_cap) {
                long long jd = segs[i].r - prof[j].l;
                return min(jd > d ? jd : d + 1, limit_d + 1);
            }
            if (segs[i].r < pr) i++;
            else j++;
        }
        return d;
    }

    inline long long check_or_jump_excl(const vector<CalSeg>& prof, long long d, long long limit_d,
                                        const vector<CalSeg>& excl, long long excl_d) const {
        if (prof.empty()) return d;
        const size_t ns = segs.size(), np = prof.size(), ne = excl.size();
        long long excl_beg = excl.empty() ? (1LL << 60) : excl[0].l + excl_d;
        long long excl_end = excl.empty() ? -(1LL << 60) : excl.back().r + excl_d;
        if (prof.back().r + d <= excl_beg || prof[0].l + d >= excl_end) {
            return check_or_jump(prof, d, limit_d);
        }
        size_t j = 0, k = 0, i = find_seg(prof[0].l + d);
        long long cur = prof[0].l + d;
        while (j < np && i < ns) {
            long long pl = prof[j].l + d, pr = prof[j].r + d;
            if (cur < pl) cur = pl;
            while (i < ns && segs[i].r <= cur) i++;
            if (i >= ns) break;
            if (pr <= segs[i].l) { j++; continue; }
            if (cur < segs[i].l) cur = segs[i].l;
            while (k < ne && excl[k].r + excl_d <= cur) k++;
            long long nxt = min(pr, segs[i].r);
            long long em = 0;
            int es = 0;
            if (k < ne) {
                long long el = excl[k].l + excl_d, er = excl[k].r + excl_d;
                if (cur < el) nxt = min(nxt, el);
                else { nxt = min(nxt, er); em = excl[k].mem; es = excl[k].slots; }
            }
            if (segs[i].mem - em + prof[j].mem > M_cap || segs[i].slots - es + prof[j].slots > B_cap) {
                long long jd = nxt - prof[j].l;
                return min(jd > d ? jd : d + 1, limit_d + 1);
            }
            cur = nxt;
            if (cur >= pr) j++;
        }
        return d;
    }
};

static void compact_calendar_pass1(const SchedulerState& base_state, long long start_launch_t,
                                   vector<Decision>& best_decs, long long& best_V,
                                   double budget_ms, double hard_cpu_cap) {
    auto t0 = chrono::steady_clock::now();
    auto el_ms = [&]() -> double {
        return chrono::duration<double, milli>(chrono::steady_clock::now() - t0).count();
    };
    const Instance* inst = base_state.inst;
    int N = inst->N, K = inst->K, B = inst->B;
    if (best_decs.empty() || budget_ms < 2.0 || process_cpu_ms() >= hard_cpu_cap) return;

    vector<vector<long long>> S(N + 1);
    vector<vector<int>> G(N + 1);
    vector<uint8_t> movable(N + 1, 0);
    for (int id = 1; id <= N; ++id) {
        const TaskGraph& tg = inst->tasks[id];
        S[id].assign(tg.n + 1, -1);
        G[id].assign(tg.n + 1, -1);
        if (base_state.ts[id].state == 0) movable[id] = 1;
        else {
            const int8_t* sg = base_state.sched_gpu_flat.data() + tg.node_off - 1;
            const long long* nf = base_state.node_fin_flat.data() + tg.node_off - 1;
            for (int v = 1; v <= tg.n; ++v) {
                if (sg[v] != 0) {
                    G[id][v] = sg[v];
                    S[id][v] = nf[v] - tg.tau[v];
                }
            }
        }
    }
    for (const auto& d : best_decs) {
        S[d.id][d.v] = d.start_t;
        G[d.id][d.v] = d.gpu;
    }

    struct TaskProf {
        long long start_t = 0, orig_start_t = 0, span = 0, peak_mem = 0;
        int single_gpu = 0;
        vector<pair<int, vector<CalSeg>>> gprofs;
    };
    vector<TaskProf> tprof(N + 1);
    vector<vector<tuple<long long, long long, int>>> g_evs(K + 1);
    vector<long long> C_task(N + 1, 0), F_task(N + 1, 0);
    long long sumD = 0;

    auto build_prof_from_evs = [](vector<tuple<long long, long long, int>>& evs, vector<CalSeg>& out, long long& pk_m) {
        sort(evs.begin(), evs.end());
        out.clear();
        long long cur_t = 0, cm = 0;
        int cs = 0;
        size_t i = 0;
        while (i < evs.size()) {
            long long t = get<0>(evs[i]);
            if (t > cur_t && (cm > 0 || cs > 0)) out.push_back({cur_t, t, cm, cs});
            cur_t = t;
            while (i < evs.size() && get<0>(evs[i]) == t) {
                cm += get<1>(evs[i]);
                cs += get<2>(evs[i]);
                ++i;
            }
            if (cm > pk_m) pk_m = cm;
        }
    };

    vector<int> mov_ids;
    mov_ids.reserve(N);
    for (int id = 1; id <= N; ++id) {
        const TaskGraph& tg = inst->tasks[id];
        long long mn_s = (1LL << 60), mx_c = 0;
        int g0 = G[id][1];
        bool same_g = true;
        for (int v = 1; v <= tg.n; ++v) {
            long long sv = S[id][v];
            int kv = G[id][v];
            if (sv < mn_s) mn_s = sv;
            if (sv + tg.tau[v] - 1 > mx_c) mx_c = sv + tg.tau[v] - 1;
            if (kv != g0) same_g = false;
            g_evs[kv].push_back({sv, 0, +1});
            g_evs[kv].push_back({sv + tg.tau[v], 0, -1});
        }
        for (const auto& e : tg.edges) {
            long long su = S[id][e.u], sv = S[id][e.v], ev = sv + tg.tau[e.v];
            int ku = G[id][e.u], kv = G[id][e.v];
            if (ku == kv) {
                g_evs[ku].push_back({su, +e.s, 0});
                g_evs[ku].push_back({ev, -e.s, 0});
            } else {
                g_evs[ku].push_back({su, +e.s, 0});
                g_evs[ku].push_back({sv + 1, -e.s, 0});
                g_evs[kv].push_back({sv, +e.s, 0});
                g_evs[kv].push_back({ev, -e.s, 0});
            }
        }
        C_task[id] = mx_c;
        F_task[id] = mn_s - tg.arrival;
        sumD += (mx_c - tg.arrival);

        if (movable[id]) {
            mov_ids.push_back(id);
            TaskProf& tp = tprof[id];
            tp.start_t = mn_s;
            tp.orig_start_t = mn_s;
            tp.span = mx_c - mn_s;
            tp.single_gpu = same_g ? g0 : 0;
            tp.peak_mem = 0;
            if (same_g) {
                vector<tuple<long long, long long, int>> evs;
                evs.reserve(tg.n * 2 + tg.e * 2);
                for (int v = 1; v <= tg.n; ++v) {
                    evs.push_back({S[id][v] - mn_s, 0, +1});
                    evs.push_back({S[id][v] + tg.tau[v] - mn_s, 0, -1});
                }
                for (const auto& e : tg.edges) {
                    evs.push_back({S[id][e.u] - mn_s, +e.s, 0});
                    evs.push_back({S[id][e.v] + tg.tau[e.v] - mn_s, -e.s, 0});
                }
                vector<CalSeg> seg;
                build_prof_from_evs(evs, seg, tp.peak_mem);
                tp.gprofs.push_back({g0, std::move(seg)});
            } else {
                vector<int> used_g;
                vector<vector<tuple<long long, long long, int>>> pev(K + 1);
                for (int v = 1; v <= tg.n; ++v) {
                    int kv = G[id][v];
                    if (pev[kv].empty()) used_g.push_back(kv);
                    pev[kv].push_back({S[id][v] - mn_s, 0, +1});
                    pev[kv].push_back({S[id][v] + tg.tau[v] - mn_s, 0, -1});
                }
                for (const auto& e : tg.edges) {
                    long long su = S[id][e.u] - mn_s, sv = S[id][e.v] - mn_s, ev = sv + tg.tau[e.v];
                    int ku = G[id][e.u], kv = G[id][e.v];
                    if (ku == kv) {
                        pev[ku].push_back({su, +e.s, 0});
                        pev[ku].push_back({ev, -e.s, 0});
                    } else {
                        pev[ku].push_back({su, +e.s, 0});
                        pev[ku].push_back({sv + 1, -e.s, 0});
                        pev[kv].push_back({sv, +e.s, 0});
                        pev[kv].push_back({ev, -e.s, 0});
                    }
                }
                for (int g : used_g) {
                    vector<CalSeg> seg;
                    long long pkm = 0;
                    build_prof_from_evs(pev[g], seg, pkm);
                    if (pkm > tp.peak_mem) tp.peak_mem = pkm;
                    tp.gprofs.push_back({g, std::move(seg)});
                }
            }
        }
    }
    if (mov_ids.empty() || el_ms() >= budget_ms) return;

    vector<GPUCalendar> cal(K + 1);
    for (int k = 1; k <= K; ++k) {
        cal[k].init(inst->M[k], B);
        cal[k].build_from_events(g_evs[k]);
    }

    bool any_changed = false;
    for (int pass = 0; pass < 6 && el_ms() < budget_ms && process_cpu_ms() < hard_cpu_cap; ++pass) {
        sort(mov_ids.begin(), mov_ids.end(), [&](int a, int b) {
            if (tprof[a].start_t != tprof[b].start_t) return tprof[a].start_t < tprof[b].start_t;
            return tprof[a].span < tprof[b].span;
        });
        bool improved_pass = false;
        for (int id : mov_ids) {
            if (el_ms() >= budget_ms || process_cpu_ms() >= hard_cpu_cap) break;
            TaskProf& tp = tprof[id];
            long long min_s = max(start_launch_t, inst->tasks[id].arrival + 1);
            if (tp.start_t <= min_s) continue;
            long long old_s = tp.start_t;
            int old_g = tp.single_gpu;
            long long best_d = old_s;
            int best_g = old_g;
            if (old_g > 0) {
                const auto& prof = tp.gprofs[0].second;
                long long d = min_s;
                while (d < best_d) {
                    long long jd = cal[old_g].check_or_jump_excl(prof, d, best_d, prof, old_s);
                    if (jd == d) break;
                    d = jd;
                }
                if (d < best_d) { best_d = d; best_g = old_g; }
                int checked = 0;
                for (int g = K; g >= 1 && checked < 16; --g) {
                    if (g == old_g || inst->M[g] < tp.peak_mem) continue;
                    checked++;
                    long long dg = min_s;
                    while (dg < best_d) {
                        long long jd = cal[g].check_or_jump(prof, dg, best_d);
                        if (jd == dg) break;
                        dg = jd;
                    }
                    if (dg < best_d) { best_d = dg; best_g = g; }
                }
            } else {
                long long d = min_s;
                while (d < best_d) {
                    long long nxt = d;
                    for (const auto& pr : tp.gprofs) {
                        long long jd = cal[pr.first].check_or_jump_excl(pr.second, d, best_d, pr.second, old_s);
                        if (jd > nxt) nxt = jd;
                    }
                    if (nxt == d) break;
                    d = nxt;
                }
                if (d < best_d) best_d = d;
            }
            if (best_d < old_s) {
                for (const auto& pr : tp.gprofs) cal[pr.first].apply_profile(pr.second, old_s, -1);
                if (tp.single_gpu > 0 && best_g > 0) {
                    tp.single_gpu = best_g;
                    tp.gprofs[0].first = best_g;
                }
                tp.start_t = best_d;
                for (const auto& pr : tp.gprofs) cal[pr.first].apply_profile(pr.second, best_d, +1);
                long long old_C = C_task[id];
                C_task[id] = best_d + tp.span;
                F_task[id] = best_d - inst->tasks[id].arrival;
                sumD += (C_task[id] - old_C);
                improved_pass = true;
                any_changed = true;
            }
        }
        if (!improved_pass) break;
    }

    if (any_changed) {
        long long mc = 0, mf = 0;
        for (int id = 1; id <= N; ++id) {
            if (C_task[id] > mc) mc = C_task[id];
            if (F_task[id] > mf) mf = F_task[id];
        }
        long long final_V = sumD + mc + mf;
        if (final_V < best_V) {
            best_V = final_V;
            for (auto& d : best_decs) {
                if (!movable[d.id]) continue;
                d.start_t += (tprof[d.id].start_t - tprof[d.id].orig_start_t);
                if (tprof[d.id].single_gpu > 0) d.gpu = tprof[d.id].single_gpu;
            }
        }
    }
}

static vector<Decision> optimize_offline(const SchedulerState& base_state, long long start_launch_t,
                                         double budget_ms) {
    auto t0 = chrono::steady_clock::now();
    double start_cpu_ms = process_cpu_ms();
    double hard_cpu_cap = (start_cpu_ms >= 740.0) ? start_cpu_ms : min(760.0, start_cpu_ms + budget_ms + 35.0);
    auto elapsed_ms = [&]() -> double {
        return chrono::duration<double, milli>(chrono::steady_clock::now() - t0).count();
    };

    Instance* mut_inst = const_cast<Instance*>(base_state.inst);
    const Instance* inst = base_state.inst;
    int K = inst->K;
    int N = inst->N;
    bool lp_ready = inst->all_trees;
    auto ensure_all_lp = [&]() {
        if (lp_ready) return;
        lp_ready = true;
        for (int id = 1; id <= N; ++id) {
            if (base_state.ts[id].state != 3) mut_inst->tasks[id].ensure_lp();
        }
    };

    // Detect compute-vs-memory dominance from REMAINING unfinished workload at handoff!
    long long rem_w_tot = 0;
    double rem_ma_tot = 0.0;
    for (int id = 1; id <= N; ++id) {
        if (base_state.ts[id].state != 3) {
            rem_w_tot += base_state.ts[id].rem_work;
            rem_ma_tot += (double)base_state.ts[id].rem_mem_area;
        }
    }
    double avg_t_comp = (double)rem_w_tot * inst->inv_KB;
    double avg_t_mem = rem_ma_tot * inst->inv_sum_M;
    bool mem_dom = (avg_t_mem > 0.9 * avg_t_comp);
    if (mem_dom) ensure_all_lp();
    long long total_e_arrived = 0;
    for (int id = 1; id <= N; ++id) total_e_arrived += inst->tasks[id].e;
    double avg_deg = (double)total_e_arrived / (double)max(1LL, inst->total_kernels_arrived);

    // Order portfolio so the most promising policies for THIS instance's regime run FIRST!
    bool het_gpus = (K > 1 && inst->M[K] < inst->M[1] * 7 / 10);
    vector<Policy> portfolio;
    if (mem_dom) {
        // Memory-area dominated regime: Dimensionally-consistent DualSmith (pri=7) + LP-profile + Non-Split + Best-Fit/Balanced!
        int def_lp = inst->all_trees ? 0 : 2;
        bool def_ulp = !inst->all_trees;
        auto make_p7 = [&](double lam, double adm, double ab, double ws, int fit, int km, double sw, int lm, bool ulp) {
            Policy p = {7, 0.05, 1.0, 0.0, adm, ab, ws, 0, false, 2.2, 0, 0.55, fit, km, 0.60, true, true, true, false, 0.0, sw, false, true};
            p.lp_exec_mode = lm;
            p.use_lp_ws = ulp;
            p.lam_mem = lam;
            return p;
        };
        portfolio.push_back(make_p7(0.65, 0.25, 0.25, 1.35, 0, 4, 20.0, def_lp, def_ulp));
        portfolio.push_back(make_p7(0.35, 0.55, 0.50, 1.35, 0, 4, 20.0, def_lp, def_ulp));
        portfolio.push_back(make_p7(0.75, 0.25, 0.25, 1.25, 3, 4, 12.0, def_lp, def_ulp));
        portfolio.push_back({1, 1.0, 0.0, 0.05, 0.0, 0.50, 1.35, 0, false, 2.2, 0, 0.55, 0, 0, 0.70, true, false, false, het_gpus, 0.0, 1.5, false, false});
        portfolio.push_back({0, 0.05, 1.0, 0.02, 0.05, 0.20, 0.90, 0, false, 2.2, 0, 0.55, 3, 2, 0.55, false, true, false, false, 0.0, 5.0, false, false});
        portfolio.push_back({4, 0.05, 1.0, 0.02, 0.55, 0.20, 1.25, 0, false, 2.2, 0, 0.55, 3, 4, 0.60, true, true, true, false, 0.0, 0.0, false, true});
        portfolio.push_back({0, 0.05, 1.0, 0.02, 0.05, 0.20, 1.35, 0, false, 2.2, 0, 0.55, 0, 4, 0.60, true, true, true, false, 0.0, 0.0, false, true});
        portfolio.push_back(make_p7(0.65, 0.00, 0.65, 1.35, 0, 4, 20.0, def_lp, def_ulp));
        portfolio.push_back(make_p7(0.90, 0.20, 0.20, 1.35, 0, 4, 0.0, inst->all_trees ? 0 : 1, def_ulp));
        portfolio.push_back({0, 0.05, 1.0, 0.02, 0.05, 0.20, 1.35, 0, false, 2.2, 0, 0.55, 0, 4, 0.60, true, true, true, false, 0.0, 5.0, false, true});
        portfolio.push_back({4, 0.05, 1.0, 0.02, 0.55, 0.50, 1.35, 0, false, 2.2, 0, 0.55, 0, 4, 0.60, true, true, true, false, 0.0, 5.0, false, true});
        portfolio.push_back({4, 0.05, 1.0, 0.02, 0.70, 0.20, 1.10, 0, false, 2.2, 0, 0.55, 3, 1, 0.60, false, true, true, false, 0.0, 0.0, false, true});
        portfolio.push_back({2, 1.0, 1.0, 0.05, 0.0, 0.25, 1.15, 0, false, 2.2, 0, 0.55, 3, 4, 0.62, true, false, true, het_gpus, 0.0, 0.0, false, true});
    } else {
        // Compute / mixed regime: preserve exact top-8 compute/CP-overlap ordering, then add DualSmith (pri=7)!
        portfolio.push_back({6, 1.0, 0.0, 0.35, 0.0, 0.85, 1.50, 0, false, 2.2, 0, 0.55, 0, 0, 0.72, true, false, false, het_gpus, 0.0, 3.0, false, false});
        portfolio.push_back({1, 1.0, 0.0, 0.05, 0.0, 1.00, 1.50, 0, false, 2.2, 0, 0.55, 0, 0, 0.72, true, false, false, het_gpus, 0.0, 10.0, false, false});
        portfolio.push_back({3, 1.0, 0.0, 0.65, 0.0, 0.75, 1.50, 0, false, 2.2, 0, 0.55, 0, 0, 0.72, true, false, false, het_gpus, 0.0, 2.0, false, false});
        portfolio.push_back({6, 1.0, 0.0, 0.65, 0.0, 0.85, 1.50, 0, false, 2.2, 0, 0.55, 1, 0, 0.72, true, false, false, het_gpus, 0.0, 6.0, false, false});
        portfolio.push_back({1, 1.0, 0.0, 0.05, 0.0, 0.85, 1.50, 0, false, 2.2, 0, 0.55, 0, 0, 0.72, true, false, false, het_gpus, 0.0, 2.0, false, false});
        portfolio.push_back({1, 1.0, 0.0, 0.05, 0.0, 0.25, 1.50, 0, false, 2.2, 0, 0.55, 0, 0, 0.72, true, false, false, false, 0.0, 0.0, false, false});
        portfolio.push_back({1, 1.0, 0.0, 0.05, 0.0, 0.25, 1.50, 0, false, 2.2, 0, 0.55, 0, 0, 0.72, true, false, false, het_gpus, 0.0, 2.5, false, false});
        portfolio.push_back({1, 1.0, 0.0, 0.05, 0.0, 0.85, 0.0, 0, false, 2.2, 0, 0.55, 1, 0, 0.75, true, false, false, het_gpus, 0.0, 1.5, false, false});
        portfolio.push_back({2, 1.0, 1.0, 0.05, 0.0, 0.40, 1.50, 0, false, 2.2, 0, 0.55, 0, 0, 0.72, true, false, false, het_gpus, 0.0, 1.5, false, false});
        portfolio.push_back({1, 1.0, 0.0, 0.05, 0.0, 0.15, 0.0, 0, false, 2.2, 0, 0.55, 0, 0, 0.75, true, false, false, het_gpus, 0.0, 0.0, false, false});
        portfolio.push_back({0, 0.15, 1.0, 0.05, 0.20, 0.20, 1.15, 0, false, 2.2, 0, 0.55, 0, 4, 0.60, true, true, true, het_gpus, 0.0, 0.0, false, false});
        portfolio.push_back({0, 0.15, 1.0, 0.05, 0.20, 0.20, 1.15, 0, false, 2.2, 0, 0.55, 3, 4, 0.60, true, true, true, het_gpus, 0.0, 0.0, false, true});
        portfolio.push_back({1, 1.0, 0.0, 0.05, 0.0, 0.10, 1.40, max(2, K), true, 2.0, 0, 0.55, 1, 0, 0.75, true, false, false, het_gpus, 0.0, 0.0, false, false});
        portfolio.push_back({1, 1.0, 0.0, 0.05, 0.0, 0.05, 1.40, max(1, K / 2), true, 1.8, 0, 0.55, 1, 0, 0.75, true, false, false, false, 0.0, 0.0, false, false});
        portfolio.push_back({0, 0.4, 0.9, 0.10, 0.35, 0.20, 1.25, 0, false, 2.2, 0, 0.50, 3, 2, 0.58, true, true, false, het_gpus, 0.0, 0.0, false, false});
        portfolio.push_back({0, 0.5, 1.0, 0.10, 0.25, 0.20, 1.05, 0, false, 2.2, 0, 0.50, 0, 4, 0.60, false, true, true, false, 0.0, 0.0, false, false});
        portfolio.push_back({3, 1.0, 0.0, 0.80, 0.0, 0.40, 1.80, 0, false, 2.2, 0, 0.55, 1, 0, 0.75, true, false, false, het_gpus, 0.0, 2.5, false, false});
        portfolio.push_back({1, 1.0, 0.0, 0.45, 0.0, 0.30, 1.80, 0, false, 2.2, 0, 0.55, 1, 0, 0.75, true, false, false, het_gpus, 0.0, 2.0, false, false});
    }

    long long best_V = numeric_limits<long long>::max();
    double last_sim_ms = 0.25;
    int p2b_evals = 0;
    long long best_sumD = 0, best_maxC = 0, best_maxF = 0;
    int best_argC = -1, best_argF = -1;
    Policy best_pol = portfolio[0];
    long long second_V = numeric_limits<long long>::max();
    Policy second_pol = portfolio[0];
    bool has_second = false;
    long long best_nosplit_V = numeric_limits<long long>::max();
    Policy best_nosplit_pol = portfolio[0];
    bool has_nosplit = false;
    vector<Decision> best_decs;
    vector<Decision> cur_decs;
    cur_decs.reserve((size_t)(inst->total_kernels_arrived - base_state.scheduled_total + 16));

    // Single reusable simulator state (zero mallocs across all evaluations!)
    SchedulerState sim;

    auto eval_policy = [&](const Policy& p, const vector<double>* mult = nullptr,
                           const vector<int>* pg = nullptr,
                           const vector<uint8_t>* fl = nullptr,
                           long long cutoff_V = numeric_limits<long long>::max()) -> long long {
        double ts0 = elapsed_ms();
        sim.copy_from(base_state);
        double lim = (best_V < numeric_limits<long long>::max()) ? hard_cpu_cap : 0.0;
        long long res_v = sim.simulate_to_completion(start_launch_t, p, cur_decs, mult, pg, fl, cutoff_V, lim);
        if (res_v <= cutoff_V && res_v < numeric_limits<long long>::max()) last_sim_ms = max(0.06, elapsed_ms() - ts0);
        return res_v;
    };

    for (size_t i = 0; i < portfolio.size(); ++i) {
        if (i > 0 && (elapsed_ms() > budget_ms * 0.50 || process_cpu_ms() >= hard_cpu_cap)) break;
        long long p1_cut = numeric_limits<long long>::max();
        if (best_V < numeric_limits<long long>::max()) {
            long long s_lim = (long long)((double)best_V * 1.046);
            p1_cut = has_second ? min(second_V - 1, s_lim) : s_lim;
        }
        long long V = eval_policy(portfolio[i], nullptr, nullptr, nullptr, p1_cut);
        bool completed = (V <= p1_cut && V < numeric_limits<long long>::max());
        if (completed && !portfolio[i].allow_split && V < best_nosplit_V) {
            best_nosplit_V = V;
            best_nosplit_pol = portfolio[i];
            has_nosplit = true;
        }
        if (completed && V < best_V) {
            if (best_V < numeric_limits<long long>::max() &&
                (best_pol.pri_mode != portfolio[i].pri_mode || best_pol.allow_split != portfolio[i].allow_split)) {
                second_V = best_V;
                second_pol = best_pol;
                has_second = true;
            }
            best_V = V;
            best_sumD = sim.cur_sum_D;
            best_maxC = sim.cur_max_C;
            best_maxF = sim.cur_max_F;
            best_argC = sim.argmax_C;
            best_argF = sim.argmax_F;
            best_pol = portfolio[i];
            best_decs.swap(cur_decs);
        } else if (completed && V < second_V &&
                   (portfolio[i].pri_mode != best_pol.pri_mode || portfolio[i].allow_split != best_pol.allow_split)) {
            second_V = V;
            second_pol = portfolio[i];
            has_second = true;
        }
    }

    bool use_edf_inst = (!mem_dom || N < 400);
    // Phase 2A: Coordinate fine-tuning around best_pol (ws_oversub, DualSmith, dyn_par_ws, slack_weight, LP-exec, etc.)
    double p2a_enter_lim = use_edf_inst ? (budget_ms * 0.550) : (budget_ms * 0.62);
    if (elapsed_ms() < p2a_enter_lim && (!use_edf_inst || last_sim_ms * 2.5 < budget_ms * 0.35)) {
        double p2a_main_lim = use_edf_inst ? (budget_ms * 0.660) : (budget_ms * 0.765);
        int p2a_stale = 0;
        double base_ws = best_pol.ws_oversub;
        vector<double> ws_cands;
        if (base_ws > 0.0) {
            if (mem_dom) {
                ws_cands = {max(0.85, base_ws * 0.85), base_ws * 1.12, base_ws * 1.28, base_ws * 1.50, 0.0};
            } else {
                ws_cands = {max(0.85, base_ws * 0.78), base_ws * 1.25, base_ws * 1.65, 0.0};
            }
        } else {
            ws_cands = {1.15, 1.6, 2.5};
        }
        for (double wc : ws_cands) {
            if (elapsed_ms() > budget_ms * 0.66) break;
            Policy p = best_pol;
            p.ws_oversub = wc;
            long long V = eval_policy(p, nullptr, nullptr, nullptr, best_V - 1);
            if (V < best_V) {
                best_V = V;
                best_sumD = sim.cur_sum_D;
                best_maxC = sim.cur_max_C;
                best_maxF = sim.cur_max_F;
                best_argC = sim.argmax_C;
                best_argF = sim.argmax_F;
                best_pol = p;
                best_decs.swap(cur_decs);
            }
        }
        // True sequential greedy coordinate descent around latest best_pol (improvements compose!)
        auto try_pol = [&](const Policy& tp) -> bool {
            if (elapsed_ms() > p2a_main_lim || (use_edf_inst && last_sim_ms > 18.0 && p2a_stale >= 5)) return false;
            long long V = eval_policy(tp, nullptr, nullptr, nullptr, best_V - 1);
            if (V < best_V) {
                if ((tp.pri_mode != best_pol.pri_mode || tp.allow_split != best_pol.allow_split) &&
                    (!has_second || best_V < second_V)) {
                    second_V = best_V;
                    second_pol = best_pol;
                    has_second = true;
                }
                best_V = V;
                best_sumD = sim.cur_sum_D;
                best_maxC = sim.cur_max_C;
                best_maxF = sim.cur_max_F;
                best_argC = sim.argmax_C;
                best_argF = sim.argmax_F;
                best_pol = tp;
                best_decs.swap(cur_decs);
                p2a_stale = 0;
                return true;
            }
            p2a_stale++;
            return false;
        };

        if (het_gpus && inst->min_elig_frac < 0.85) {
            for (double ep : {0.50, 1.00}) {
                if (fabs(ep - best_pol.elig_pow) > 0.15) {
                    Policy pe = best_pol; pe.elig_pow = ep; try_pol(pe);
                }
            }
        }
        if (mem_dom) {
            if (best_pol.pri_mode != 7) {
                for (double lm : {0.40, 0.70}) {
                    Policy p = best_pol; p.pri_mode = 7; p.lam_mem = lm; p.w_cp = 0.0; p.w_peak_cp = 0.25; try_pol(p);
                }
            }
            if (best_pol.pri_mode == 0) {
                for (double wp : {0.35, 0.65}) {
                    Policy p = best_pol; p.pri_mode = 4; p.w_peak_cp = wp; try_pol(p);
                }
            } else if (best_pol.pri_mode == 4) {
                { Policy p0 = best_pol; p0.pri_mode = 0; p0.w_peak_cp = 0.05; try_pol(p0); }
                for (double wp : {0.25, 0.80}) {
                    Policy p = best_pol; p.w_peak_cp = wp; try_pol(p);
                }
            }
        } else {
            if (best_pol.pri_mode != 6) {
                Policy p = best_pol; p.pri_mode = 6; p.w_cp = 0.40; try_pol(p);
            }
            if (best_pol.pri_mode != 3) {
                Policy p = best_pol; p.pri_mode = 3; p.w_cp = 0.75; try_pol(p);
            }
            if (best_pol.pri_mode != 1) {
                Policy p = best_pol; p.pri_mode = 1; p.w_cp = 0.08; try_pol(p);
            }
        }
        if (best_pol.pri_mode == 7) {
            double bl = best_pol.lam_mem;
            for (double lm : {max(0.15, bl - 0.20), min(0.95, bl + 0.20)}) {
                if (fabs(lm - best_pol.lam_mem) > 0.09) {
                    Policy p = best_pol; p.lam_mem = lm; try_pol(p);
                }
            }
            for (double wa : {0.0, 0.25, 0.55}) {
                if (fabs(wa - best_pol.w_peak_cp) > 0.12) {
                    Policy p = best_pol; p.w_peak_cp = wa; try_pol(p);
                }
            }
            { Policy p = best_pol; p.w_cp = (best_pol.w_cp > 0.05) ? 0.0 : 0.20; try_pol(p); }
        } else if (best_pol.pri_mode == 6) {
            for (double wc : {0.20, 0.55, 0.90}) {
                if (fabs(wc - best_pol.w_cp) > 0.12) {
                    Policy p = best_pol; p.w_cp = wc; try_pol(p);
                }
            }
        } else if (best_pol.pri_mode == 3) {
            for (double wc : {0.35, 1.05, 1.90}) {
                if (fabs(wc - best_pol.w_cp) > 0.20) {
                    Policy p = best_pol; p.w_cp = wc; try_pol(p);
                }
            }
        } else if (best_pol.pri_mode == 1) {
            for (double wc : {0.0, 0.25, 0.60}) {
                if (fabs(wc - best_pol.w_cp) > 0.12) {
                    Policy p = best_pol; p.w_cp = wc; try_pol(p);
                }
            }
        }
        for (int km : {0, 1, 2, 4}) {
            if (km != best_pol.kernel_mode) {
                Policy p = best_pol; p.kernel_mode = km; try_pol(p);
            }
        }
        for (double sw : {0.0, 1.0, 2.5, 5.0, 10.0, 20.0}) {
            if (fabs(sw - best_pol.slack_weight) > 0.4) {
                Policy p = best_pol; p.slack_weight = sw; try_pol(p);
            }
        }
        for (double ab : {0.15, 0.35, 0.50, 0.85, 1.00}) {
            if (fabs(ab - best_pol.active_bonus) > 0.12) {
                Policy p = best_pol; p.active_bonus = ab; try_pol(p);
            }
        }
        if (mem_dom || avg_deg > 2.0) {
            Policy p = best_pol; p.no_banker = true; try_pol(p);
        }
        for (int pm : {-1, 1}) {
            Policy p = best_pol; p.proj_cp_mode = pm; try_pol(p);
        }
        for (double iw : {0.0, 0.5, 1.0}) {
            if (fabs(iw - best_pol.inflight_w) > 0.15) {
                Policy p = best_pol; p.inflight_w = iw; try_pol(p);
            }
        }
        if (K > 1) {
            for (int fm = 0; fm <= 4; ++fm) {
                if (fm != best_pol.gpu_fit_mode) {
                    Policy p = best_pol; p.gpu_fit_mode = fm; try_pol(p);
                }
            }
            { Policy p = best_pol; p.aggressive_pin = !p.aggressive_pin; try_pol(p); }
            { Policy p = best_pol; p.allow_split = !p.allow_split; try_pol(p); }
            if (het_gpus) {
                Policy p = best_pol; p.allow_small_home = !p.allow_small_home; try_pol(p);
            }
        }
        if (best_pol.use_par_peak) {
            Policy p = best_pol; p.dyn_par_ws = !p.dyn_par_ws; try_pol(p);
        }
        if (best_pol.ws_oversub > 0.0) {
            { Policy p = best_pol; p.use_par_peak = !p.use_par_peak; try_pol(p); }
            for (double bl : {0.0, 0.35, 0.65}) {
                if (fabs(bl - best_pol.avg_mem_blend) > 0.15) {
                    Policy p = best_pol; p.avg_mem_blend = bl; try_pol(p);
                }
            }
        }
        if (!inst->all_trees) {
            if (!lp_ready && elapsed_ms() < p2a_main_lim) ensure_all_lp();
            if (lp_ready) {
                for (int lm : {2, 1, 0}) {
                    if (lm != best_pol.lp_exec_mode) {
                        Policy p = best_pol; p.lp_exec_mode = lm; try_pol(p);
                    }
                }
                { Policy p = best_pol; p.use_lp_ws = !p.use_lp_ws; try_pol(p); }
            }
        }
        {
            Policy p = best_pol; p.jit_mem = !p.jit_mem; try_pol(p);
        }
        if (best_pol.ws_oversub > 0.0 && elapsed_ms() < budget_ms * 0.775) {
            double bw = best_pol.ws_oversub;
            for (double mul : {0.90, 1.10, 1.22}) {
                Policy p = best_pol; p.ws_oversub = max(0.85, bw * mul); try_pol(p);
            }
        }
    }

    // Phase 2B: Smart O(m^2)-aware dormant-prewarm F_cap sweep + local refinement
    if (best_maxF > 15 && (double)best_maxF > 0.002 * (double)best_V && elapsed_ms() + last_sim_ms * 1.1 < budget_ms * 0.84) {
        static const double fracs[] = {0.85, 0.70, 0.55, 0.40, 0.25, 0.14, 0.05};
        long long orig_maxF = best_maxF;
        for (double fr : fracs) {
            if (elapsed_ms() + last_sim_ms * 1.05 > budget_ms * 0.85) break;
            long long cand_fcap = max(1LL, (long long)(fr * (double)orig_maxF));
            if (cand_fcap <= base_state.cur_max_F) continue;
            p2b_evals++;
            Policy p = best_pol;
            p.f_cap = cand_fcap;
            p.f_mem_cap = 0.85;
            long long V = eval_policy(p, nullptr, nullptr, nullptr, best_V - 1);
            if (V < best_V) {
                best_V = V;
                best_sumD = sim.cur_sum_D;
                best_maxC = sim.cur_max_C;
                best_maxF = sim.cur_max_F;
                best_argC = sim.argmax_C;
                best_argF = sim.argmax_F;
                best_pol = p;
                best_decs.swap(cur_decs);
            }
        }
        if (best_pol.f_cap > 0 && elapsed_ms() < budget_ms * 0.83) {
            long long fc0 = best_pol.f_cap;
            for (double mul : {0.88, 1.12}) {
                if (elapsed_ms() > budget_ms * 0.84) break;
                long long cand_fcap = max(1LL, (long long)(mul * (double)fc0));
                if (cand_fcap <= base_state.cur_max_F) continue;
                Policy p = best_pol;
                p.f_cap = cand_fcap;
                long long V = eval_policy(p, nullptr, nullptr, nullptr, best_V - 1);
                if (V < best_V) {
                    best_V = V;
                    best_sumD = sim.cur_sum_D;
                    best_maxC = sim.cur_max_C;
                    best_maxF = sim.cur_max_F;
                    best_argC = sim.argmax_C;
                    best_argF = sim.argmax_F;
                    best_pol = p;
                    best_decs.swap(cur_decs);
                }
            }
            // Cross-basin F_cap verification: check if diverse runner-up second_pol beats best_pol once F_cap is applied!
            if (has_second && (double)second_V < (double)best_V * 1.075 &&
                elapsed_ms() + last_sim_ms * 1.5 < budget_ms * 0.855) {
                Policy sp = second_pol;
                sp.f_cap = best_pol.f_cap;
                sp.f_mem_cap = best_pol.f_mem_cap;
                long long V = eval_policy(sp, nullptr, nullptr, nullptr, best_V - 1);
                if (V < best_V) {
                    Policy old_best = best_pol;
                    long long old_V = best_V;
                    best_V = V;
                    best_sumD = sim.cur_sum_D;
                    best_maxC = sim.cur_max_C;
                    best_maxF = sim.cur_max_F;
                    best_argC = sim.argmax_C;
                    best_argF = sim.argmax_F;
                    best_pol = sp;
                    best_decs.swap(cur_decs);
                    second_V = old_V;
                    second_pol = old_best;
                }
            }
        } else if (has_second && second_pol.allow_split != best_pol.allow_split &&
                   (double)second_V < (double)best_V * 1.075 &&
                   elapsed_ms() + last_sim_ms * 1.5 < budget_ms * 0.855) {
            long long cf = max(1LL, (long long)(0.75 * (double)orig_maxF));
            if (cf > base_state.cur_max_F) {
                Policy sp = second_pol;
                sp.f_cap = cf;
                sp.f_mem_cap = 0.85;
                long long V = eval_policy(sp, nullptr, nullptr, nullptr, best_V - 1);
                if (V < best_V) {
                    Policy old_best = best_pol;
                    long long old_V = best_V;
                    best_V = V;
                    best_sumD = sim.cur_sum_D;
                    best_maxC = sim.cur_max_C;
                    best_maxF = sim.cur_max_F;
                    best_argC = sim.argmax_C;
                    best_argF = sim.argmax_F;
                    best_pol = sp;
                    best_decs.swap(cur_decs);
                    second_V = old_V;
                    second_pol = old_best;
                }
            }
        }
        // Cross-basin non-split F_cap check for mem_dom (high-B non-split can drop dramatically once F_cap is active!)
        if (mem_dom && best_pol.allow_split && has_nosplit &&
            (double)best_nosplit_V < (double)best_V * 1.075 &&
            elapsed_ms() + last_sim_ms * 2.0 < budget_ms * 0.855) {
            long long cf = (best_pol.f_cap > 0) ? best_pol.f_cap : max(1LL, (long long)(0.75 * (double)orig_maxF));
            if (cf > base_state.cur_max_F) {
                for (double ws_try : {best_nosplit_pol.ws_oversub, 0.85}) {
                    if (elapsed_ms() > budget_ms * 0.86) break;
                    Policy sp = best_nosplit_pol;
                    sp.ws_oversub = ws_try;
                    sp.f_cap = cf;
                    sp.f_mem_cap = 0.85;
                    long long V = eval_policy(sp, nullptr, nullptr, nullptr, best_V - 1);
                    if (V < best_V) {
                        Policy old_best = best_pol;
                        long long old_V = best_V;
                        best_V = V;
                        best_sumD = sim.cur_sum_D;
                        best_maxC = sim.cur_max_C;
                        best_maxF = sim.cur_max_F;
                        best_argC = sim.argmax_C;
                        best_argF = sim.argmax_F;
                        best_pol = sp;
                        best_decs.swap(cur_decs);
                        second_V = old_V;
                        second_pol = old_best;
                        has_second = true;
                    }
                }
            }
        }
    }

    vector<int> rem_ids;
    rem_ids.reserve(N);
    for (int id = 1; id <= N; ++id) {
        if (base_state.ts[id].state != 3) rem_ids.push_back(id);
    }
    if (rem_ids.empty() || elapsed_ms() + last_sim_ms * 1.05 > budget_ms * 0.97) {
        if (mem_dom && budget_ms >= 30.0 && process_cpu_ms() < min(740.0, hard_cpu_cap)) {
            compact_calendar_pass1(base_state, start_launch_t, best_decs, best_V, 16.0, min(770.0, hard_cpu_cap + 18.0));
        }
        return best_decs;
    }

    vector<double> best_mult(N + 1, 1.0);
    vector<int> best_pref_gpu(N + 1, 0);
    vector<uint8_t> best_fastlane(N + 1, 0);
    int fastlane_cnt = 0;

    // Phase 2C: 1-Slot Critical-Path Fast-Lane + Iterative max_C promotion!
    if ((double)best_maxC > 0.008 * (double)best_V && elapsed_ms() < budget_ms * 0.86) {
        // First try 1-Slot Critical-Path Fast-Lane on top argmax_C bottleneck tasks (up to 4 tasks!)
        for (int round = 0; round < 4 && elapsed_ms() < budget_ms * 0.84; ++round) {
            if (best_argC < 1 || best_argC > N || best_fastlane[best_argC]) break;
            vector<uint8_t> try_fl = best_fastlane;
            try_fl[best_argC] = 1;
            long long V = eval_policy(best_pol, &best_mult, &best_pref_gpu, &try_fl, best_V - 1);
            if (V < best_V) {
                best_V = V;
                best_sumD = sim.cur_sum_D;
                best_maxC = sim.cur_max_C;
                best_maxF = sim.cur_max_F;
                best_argC = sim.argmax_C;
                best_argF = sim.argmax_F;
                best_fastlane.swap(try_fl);
                fastlane_cnt++;
                best_decs.swap(cur_decs);
            } else {
                break;
            }
        }
        // Also try priority promotion on remaining argmax_C
        static const double promos[] = {0.45, 0.15, 0.04, 0.008};
        const vector<uint8_t>* fl_ptr = (fastlane_cnt > 0) ? &best_fastlane : nullptr;
        for (int round = 0; round < 2 && elapsed_ms() < budget_ms * 0.87; ++round) {
            if (best_argC < 1 || best_argC > N) break;
            int target_c = best_argC;
            bool improved = false;
            for (double pm : promos) {
                if (elapsed_ms() > budget_ms * 0.88) break;
                vector<double> try_mult = best_mult;
                try_mult[target_c] = max(0.001, try_mult[target_c] * pm);
                long long V = eval_policy(best_pol, &try_mult, &best_pref_gpu, fl_ptr, best_V - 1);
                if (V < best_V) {
                    best_V = V;
                    best_sumD = sim.cur_sum_D;
                    best_maxC = sim.cur_max_C;
                    best_maxF = sim.cur_max_F;
                    best_argC = sim.argmax_C;
                    best_argF = sim.argmax_F;
                    best_mult.swap(try_mult);
                    best_decs.swap(cur_decs);
                    improved = true;
                }
            }
            if (!improved) break;
        }
    }

    // Phase 3: Bottleneck-Driven Simulated Annealing on task priorities & GPU preferences
    if (elapsed_ms() + last_sim_ms * 1.05 < budget_ms * 0.97) {
        const vector<uint8_t>* fl_ptr = (fastlane_cnt > 0) ? &best_fastlane : nullptr;
        double sim_ms = last_sim_ms;
        if (last_sim_ms <= 15.0) {
            double t_probe = elapsed_ms();
            eval_policy(best_pol, &best_mult, &best_pref_gpu, fl_ptr);
            sim_ms = max(0.06, elapsed_ms() - t_probe);
        }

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
        vector<int> multi_elig_ids;
        if (K > 1) {
            for (int id : rem_ids) {
                if (inst->tasks[id].elig_K >= 2) multi_elig_ids.push_back(id);
            }
        }
        bool useful_pgpu = !multi_elig_ids.empty() && (het_gpus || best_pol.ws_oversub > 0.0 || !best_pol.allow_split);

        // Phase 3-EDF-First: Try Iterative Fixed-Point Global Latest-Start EDF FIRST!
        // If FP-EDF beats best_V, dedicate remaining SA budget directly to D-SA; otherwise fall back to full task_mult SA!
        bool edf_won = false;
        vector<long long> best_D;
        double best_alpha = 1.0;
        double edf_sim_ms = sim_ms;
        if (use_edf_inst && !best_decs.empty() && process_cpu_ms() < hard_cpu_cap &&
            elapsed_ms() + sim_ms * 1.05 < budget_ms * 0.975) {
            auto extract_C = [&](const vector<Decision>& decs, vector<long long>& outC) {
                outC.assign(N + 1, 0);
                for (const auto& d : decs) {
                    long long en = d.start_t + inst->tasks[d.id].tau[d.v] - 1;
                    if (en > outC[d.id]) outC[d.id] = en;
                }
                for (int id = 1; id <= N; ++id) {
                    if (outC[id] == 0) outC[id] = max(start_launch_t, inst->tasks[id].arrival + inst->tasks[id].cp_len);
                }
            };
            vector<long long> cur_D;
            extract_C(best_decs, cur_D);
            best_D = cur_D;
            double edf_end = budget_ms * 0.975;

            auto eval_edf = [&](const Policy& p, const vector<long long>& D_in, double al,
                                const vector<int>* pg, long long cut) -> long long {
                double ts0 = elapsed_ms();
                sim.copy_from(base_state);
                long long V = sim.simulate_edf(start_launch_t, p, D_in, al, cur_decs, pg, cut, hard_cpu_cap);
                if (V <= cut && V < numeric_limits<long long>::max()) {
                    edf_sim_ms = max(0.06, elapsed_ms() - ts0);
                }
                return V;
            };

            // Step 1: Initial Global Latest-Start EDF pass (alpha = 1.0) + Fixed-Point Iteration
            {
                long long V = eval_edf(best_pol, cur_D, 1.0, &best_pref_gpu, numeric_limits<long long>::max());
                if (V < numeric_limits<long long>::max()) {
                    vector<long long> nxtC;
                    extract_C(cur_decs, nxtC);
                    if (V < best_V) {
                        best_V = V; best_sumD = sim.cur_sum_D; best_maxC = sim.cur_max_C; best_maxF = sim.cur_max_F;
                        best_argC = sim.argmax_C; best_argF = sim.argmax_F;
                        best_D = nxtC; best_alpha = 1.0; edf_won = true;
                        best_decs.swap(cur_decs);
                    }
                    vector<long long> fp_D = nxtC;
                    int stale_fp = 0;
                    for (int r = 0; r < 6; ++r) {
                        if (elapsed_ms() + edf_sim_ms * 1.10 > edf_end || process_cpu_ms() >= hard_cpu_cap) break;
                        long long fV = eval_edf(best_pol, fp_D, best_alpha, &best_pref_gpu, numeric_limits<long long>::max());
                        if (fV == numeric_limits<long long>::max()) break;
                        vector<long long> c2;
                        extract_C(cur_decs, c2);
                        if (fV < best_V) {
                            best_V = fV; best_sumD = sim.cur_sum_D; best_maxC = sim.cur_max_C; best_maxF = sim.cur_max_F;
                            best_argC = sim.argmax_C; best_argF = sim.argmax_F;
                            best_D = c2; edf_won = true; stale_fp = 0;
                            best_decs.swap(cur_decs);
                        } else {
                            stale_fp++;
                        }
                        if (c2 == fp_D || stale_fp >= 2) break;
                        fp_D.swap(c2);
                    }
                }
            }
            // Step 1B: Check second_pol under EDF if diverse runner-up is close!
            if (has_second && (double)second_V < (double)best_V * 1.06 &&
                elapsed_ms() + edf_sim_ms * 3.0 < edf_end && process_cpu_ms() < hard_cpu_cap) {
                Policy sp = second_pol;
                if (best_pol.f_cap > 0) { sp.f_cap = best_pol.f_cap; sp.f_mem_cap = best_pol.f_mem_cap; }
                long long sV = eval_edf(sp, best_D, best_alpha, &best_pref_gpu, best_V - 1);
                if (sV < best_V) {
                    best_V = sV; best_sumD = sim.cur_sum_D; best_maxC = sim.cur_max_C; best_maxF = sim.cur_max_F;
                    best_argC = sim.argmax_C; best_argF = sim.argmax_F;
                    best_pol = sp; extract_C(cur_decs, best_D); edf_won = true;
                    best_decs.swap(cur_decs);
                }
            }
            // Step 2: Quick alpha sweep {0.90, 1.12, 0.75} + 8% compression kick fixed-point!
            if (elapsed_ms() + edf_sim_ms * 4.5 < edf_end && process_cpu_ms() < hard_cpu_cap) {
                for (double al : {0.90, 1.12, 0.75}) {
                    if (elapsed_ms() + edf_sim_ms * 1.15 > edf_end || process_cpu_ms() >= hard_cpu_cap) break;
                    long long V = eval_edf(best_pol, best_D, al, &best_pref_gpu, best_V - 1);
                    if (V < best_V) {
                        best_V = V; best_sumD = sim.cur_sum_D; best_maxC = sim.cur_max_C; best_maxF = sim.cur_max_F;
                        best_argC = sim.argmax_C; best_argF = sim.argmax_F;
                        extract_C(cur_decs, best_D); best_alpha = al; edf_won = true;
                        best_decs.swap(cur_decs);
                        if (elapsed_ms() + edf_sim_ms * 1.2 < edf_end) {
                            long long fV = eval_edf(best_pol, best_D, best_alpha, &best_pref_gpu, best_V - 1);
                            if (fV < best_V) {
                                best_V = fV; best_sumD = sim.cur_sum_D; best_maxC = sim.cur_max_C; best_maxF = sim.cur_max_F;
                                best_argC = sim.argmax_C; best_argF = sim.argmax_F;
                                extract_C(cur_decs, best_D);
                                best_decs.swap(cur_decs);
                            }
                        }
                    }
                }
            }
            if (edf_won && elapsed_ms() + edf_sim_ms * 4.0 < edf_end && process_cpu_ms() < hard_cpu_cap) {
                vector<long long> kc(N + 1, 0);
                for (int id = 1; id <= N; ++id) {
                    long long lb = inst->tasks[id].arrival + inst->tasks[id].cp_len;
                    kc[id] = max(lb, best_D[id] - (long long)(0.08 * (double)max(0LL, best_D[id] - lb)));
                }
                for (int r = 0; r < 3; ++r) {
                    if (elapsed_ms() + edf_sim_ms * 1.15 > edf_end || process_cpu_ms() >= hard_cpu_cap) break;
                    long long fV = eval_edf(best_pol, kc, best_alpha, &best_pref_gpu, numeric_limits<long long>::max());
                    if (fV == numeric_limits<long long>::max()) break;
                    vector<long long> c2;
                    extract_C(cur_decs, c2);
                    if (fV < best_V) {
                        best_V = fV; best_sumD = sim.cur_sum_D; best_maxC = sim.cur_max_C; best_maxF = sim.cur_max_F;
                        best_argC = sim.argmax_C; best_argF = sim.argmax_F;
                        best_D = c2; best_decs.swap(cur_decs);
                    }
                    if (c2 == kc) break;
                    kc.swap(c2);
                }
            }
            // Step 3: If EDF won -> Direct Deadline-Vector SA (D-SA) for the ENTIRE remaining budget!
            if (edf_won && elapsed_ms() + edf_sim_ms * 2.0 < edf_end && process_cpu_ms() < hard_cpu_cap) {
                double dsa_t0 = elapsed_ms();
                double dsa_span = max(1.0, edf_end - dsa_t0);
                vector<long long> curD = best_D;
                vector<int> curP = best_pref_gpu;
                Policy curPol = best_pol;
                double curAl = best_alpha;
                long long curV = best_V;
                long long curMF = best_maxF;
                int curAC = best_argC;
                vector<int> dord = rem_ids;
                sort(dord.begin(), dord.end(), [&](int a, int b) { return curD[a] < curD[b]; });
                double dT0 = max(1.0, (double)best_V * min(0.0032, max(0.0005, 0.045 / (double)max<size_t>(10, rem_ids.size()))));
                double dT1 = max(0.1, dT0 * 0.03);
                int d_acc = 0, d_noimp = 0;

                for (int it = 0; it < 12000; ++it) {
                    double el_now = elapsed_ms();
                    if (el_now + edf_sim_ms * 1.15 > edf_end || process_cpu_ms() >= hard_cpu_cap) break;
                    if (d_noimp >= 90 && curV > best_V) {
                        curD = best_D; curP = best_pref_gpu; curPol = best_pol; curAl = best_alpha;
                        curV = best_V; curMF = best_maxF; curAC = best_argC;
                        d_noimp = 0; d_acc = 16;
                    }
                    if (d_acc >= 16) {
                        sort(dord.begin(), dord.end(), [&](int a, int b) { return curD[a] < curD[b]; });
                        d_acc = 0;
                    }
                    double frac = min(1.0, max(0.0, (el_now - dsa_t0) / dsa_span));
                    double temp = dT0 * pow(dT1 / dT0, frac);

                    vector<long long> candD = curD;
                    vector<int> candP = curP;
                    Policy candPol = curPol;
                    double candAl = curAl;

                    uint64_t r = next_u64() % 100;
                    if (r < 34 && dord.size() >= 2) {
                        size_t idx = next_u64() % (dord.size() - 1);
                        size_t span = dord.size() - 1 - idx;
                        size_t max_d = (r < 22) ? 6 : min<size_t>(24, span);
                        size_t dist = 1 + (next_u64() % min<size_t>(max_d, span));
                        swap(candD[dord[idx]], candD[dord[idx + dist]]);
                    } else if (r < 56 && dord.size() >= 3) {
                        size_t ia = next_u64() % dord.size();
                        size_t max_st = (r < 46) ? min<size_t>(10, dord.size() - 1) : (dord.size() - 1);
                        size_t stp = 1 + (next_u64() % max_st);
                        bool gl = (next_u64() & 1) != 0;
                        size_t ib = gl ? (ia >= stp ? ia - stp : min(dord.size() - 1, ia + stp))
                                       : (ia + stp < dord.size() ? ia + stp : (ia >= stp ? ia - stp : 0));
                        if (ia == ib) ib = (ia + 1) % dord.size();
                        int a = dord[ia], b = dord[ib];
                        long long lb = inst->tasks[a].arrival + inst->tasks[a].cp_len;
                        candD[a] = max(lb, candD[b] + (ia > ib ? -2LL : 2LL));
                    } else if (r < 70 && curAC >= 1 && curAC <= N) {
                        long long lb = inst->tasks[curAC].arrival + inst->tasks[curAC].cp_len;
                        double cf = 0.06 + 0.24 * rand_01();
                        candD[curAC] = max(lb, candD[curAC] - (long long)(cf * (double)max(0LL, candD[curAC] - lb)));
                    } else if (r < 80 && dord.size() >= 2) {
                        if (r < 76) {
                            int id = dord[dord.size() / 2 + (next_u64() % (dord.size() - dord.size() / 2))];
                            long long lb = inst->tasks[id].arrival + inst->tasks[id].cp_len;
                            double cf = 0.04 + 0.16 * rand_01();
                            candD[id] = max(lb, candD[id] - (long long)(cf * (double)max(0LL, candD[id] - lb)));
                        } else {
                            static const double als[] = {0.75, 0.85, 0.92, 1.00, 1.08, 1.16};
                            candAl = als[next_u64() % 6];
                        }
                    } else if (r < 90 && useful_pgpu) {
                        int id = (r == 89 && curAC >= 1 && curAC <= N && inst->tasks[curAC].elig_K >= 2)
                                 ? curAC : multi_elig_ids[next_u64() % multi_elig_ids.size()];
                        int ek = inst->tasks[id].elig_K;
                        candP[id] = (candP[id] + 1 + (int)(next_u64() % ek)) % (ek + 1);
                    } else if (r < 95 && curMF > 15 && (double)curMF > 0.005 * (double)curV) {
                        long long ref_f = (candPol.f_cap > 0) ? candPol.f_cap : curMF;
                        double mul = (candPol.f_cap > 0) ? exp((rand_01() - 0.5) * 0.45) : (0.35 + 0.55 * rand_01());
                        long long nf = max(1LL, (long long)(mul * (double)ref_f));
                        if (nf > base_state.cur_max_F) { candPol.f_cap = nf; candPol.f_mem_cap = 0.85; }
                    } else {
                        int km = 1 + (int)(next_u64() % min<size_t>(3, rem_ids.size()));
                        for (int m = 0; m < km; ++m) {
                            int id = rem_ids[next_u64() % rem_ids.size()];
                            long long lb = inst->tasks[id].arrival + inst->tasks[id].cp_len;
                            candD[id] = max(lb, (long long)((0.90 + 0.20 * rand_01()) * (double)candD[id]));
                        }
                    }

                    double u_acc = rand_01();
                    long long acc_lim = curV + (long long)floor(-temp * log(max(1e-12, u_acc)));
                    long long cut_lim = max(best_V - 1, acc_lim);
                    long long V = eval_edf(candPol, candD, candAl, &candP, cut_lim);
                    if (V <= acc_lim) {
                        curV = V; curP.swap(candP); curPol = candPol; curAl = candAl;
                        curMF = sim.cur_max_F; curAC = sim.argmax_C;
                        d_acc++;
                        if (V < best_V) {
                            best_V = V; best_sumD = sim.cur_sum_D; best_maxC = sim.cur_max_C; best_maxF = sim.cur_max_F;
                            best_argC = sim.argmax_C; best_argF = sim.argmax_F;
                            best_pol = curPol; best_pref_gpu = curP; best_alpha = curAl;
                            extract_C(cur_decs, curD);
                            best_D = curD;
                            best_decs.swap(cur_decs);
                            d_noimp = 0;
                        } else {
                            curD.swap(candD);
                            d_noimp++;
                        }
                    } else {
                        d_noimp++;
                    }
                }
            }
        }

        // Fallback: If EDF was not used OR did not beat best_V, run full task_mult SA (Phase 3A + 3B)!
        if (!edf_won && elapsed_ms() + sim_ms * 1.10 < budget_ms * 0.955) {
        double sa_t0 = elapsed_ms();
        double sa_tot_end = budget_ms * 0.955;
        double sa_rem_ms = max(0.0, sa_tot_end - sa_t0);
        bool run_second = has_second && (double)second_V < (double)best_V * 1.045 &&
                          (sa_rem_ms >= sim_ms * 10.0) &&
                          (second_pol.pri_mode != best_pol.pri_mode || second_pol.allow_split != best_pol.allow_split);
        double sa1_end_ms = run_second ? (sa_t0 + sa_rem_ms * 0.65) : sa_tot_end;
        int max_iters = 20000;
        double sa_span = max(1.0, sa1_end_ms - sa_t0);
        vector<int> ranked = rem_ids;
        sort(ranked.begin(), ranked.end(), [&](int a, int b) {
            return base_state.task_priority(a, best_pol, &best_mult, fl_ptr) <
                   base_state.task_priority(b, best_pol, &best_mult, fl_ptr);
        });

        vector<double> cur_mult = best_mult;
        vector<int> cur_pref = best_pref_gpu;
        Policy cur_pol = best_pol;
        long long cur_V = best_V;
        long long cur_maxF_sa = best_maxF;
        int cur_argC = best_argC;
        int cur_argF = best_argF;

        double t_scale = min(0.004, max(0.0005, 0.05 / (double)max<size_t>(10, rem_ids.size())));
        double T0 = max(1.0, (double)best_V * t_scale);
        double T1 = max(0.1, T0 * 0.03);
        int accepted_since_sort = 0;
        int no_imp = 0;

        for (int iter = 0; iter < max_iters; ++iter) {
            double el_now = elapsed_ms();
            if (el_now + sim_ms * 1.10 > sa1_end_ms || process_cpu_ms() >= hard_cpu_cap) break;
            if (no_imp >= 100 && cur_V > best_V) {
                cur_mult = best_mult;
                cur_pref = best_pref_gpu;
                cur_pol = best_pol;
                cur_V = best_V;
                cur_maxF_sa = best_maxF;
                cur_argC = best_argC;
                cur_argF = best_argF;
                no_imp = 0;
                accepted_since_sort = 32;
            }
            if (accepted_since_sort >= 32) {
                sort(ranked.begin(), ranked.end(), [&](int a, int b) {
                    return base_state.task_priority(a, best_pol, &cur_mult, fl_ptr) <
                           base_state.task_priority(b, best_pol, &cur_mult, fl_ptr);
                });
                accepted_since_sort = 0;
            }
            double frac = min(1.0, max(0.0, (el_now - sa_t0) / sa_span));
            double temp = T0 * pow(T1 / T0, frac);

            vector<double> cand_mult = cur_mult;
            vector<int> cand_pref = cur_pref;
            Policy cand_pol = cur_pol;

            uint64_t r = next_u64() % 100;
            if (r < 34 && ranked.size() >= 2) {
                // Local, medium, or long-range priority swap
                size_t idx = next_u64() % (ranked.size() - 1);
                size_t rem_span = ranked.size() - 1 - idx;
                size_t max_d = (r < 22) ? 6 : (r < 30 ? min<size_t>(24, rem_span) : rem_span);
                size_t dist = 1 + (next_u64() % min<size_t>(max_d, rem_span));
                int a = ranked[idx];
                int b = ranked[idx + dist];
                double pa = base_state.task_priority(a, best_pol, &cand_mult, fl_ptr);
                double pb = base_state.task_priority(b, best_pol, &cand_mult, fl_ptr);
                if (pa > 1e-9 && pb > 1e-9) {
                    double ratio = pb / pa;
                    cand_mult[a] = max(0.002, min(50.0, cand_mult[a] * ratio * 1.04));
                    cand_mult[b] = max(0.002, min(50.0, cand_mult[b] / ratio * 0.96));
                }
            } else if (r < 54 && ranked.size() >= 3) {
                // Local/medium single-task insertion move: move task a right before/after nearby task b!
                size_t ia = next_u64() % ranked.size();
                size_t max_step = (r < 48) ? min<size_t>(10, ranked.size() - 1) : (ranked.size() - 1);
                size_t step = 1 + (next_u64() % max_step);
                bool go_left = (next_u64() & 1) != 0;
                size_t ib = go_left ? (ia >= step ? ia - step : min(ranked.size() - 1, ia + step))
                                    : (ia + step < ranked.size() ? ia + step : (ia >= step ? ia - step : 0));
                if (ia == ib) ib = (ia + 1) % ranked.size();
                int a = ranked[ia], b = ranked[ib];
                double pa = base_state.task_priority(a, best_pol, &cand_mult, fl_ptr);
                double pb = base_state.task_priority(b, best_pol, &cand_mult, fl_ptr);
                if (pa > 1e-9 && pb > 1e-9) {
                    double jit = (ia > ib) ? 0.96 : 1.04;
                    cand_mult[a] = max(0.002, min(50.0, cand_mult[a] * (pb / pa) * jit));
                }
            } else if (r < 68 && cur_argC >= 1 && cur_argC <= N) {
                double f = 0.15 + 0.65 * rand_01();
                cand_mult[cur_argC] = max(0.001, cand_mult[cur_argC] * f);
            } else if (r < 70 && cur_argF >= 1 && cur_argF <= N) {
                double f = 0.25 + 0.55 * rand_01();
                cand_mult[cur_argF] = max(0.002, cand_mult[cur_argF] * f);
            } else if (r < 76 && cur_maxF_sa > 15 && (double)cur_maxF_sa > 0.005 * (double)cur_V) {
                uint64_t fm_r = next_u64() % 10;
                if (fm_r == 0) {
                    cand_pol.f_cap = 0;
                } else {
                    long long ref_f = (cand_pol.f_cap > 0 && fm_r < 6) ? cand_pol.f_cap : cur_maxF_sa;
                    double mul = (cand_pol.f_cap > 0 && fm_r < 6) ? exp((rand_01() - 0.5) * 0.45) : (0.35 + 0.60 * rand_01());
                    long long nf = max(1LL, (long long)(mul * (double)ref_f));
                    if (nf > base_state.cur_max_F) {
                        cand_pol.f_cap = nf;
                        cand_pol.f_mem_cap = 0.85;
                    }
                }
            } else if (r < 86 && useful_pgpu) {
                int id = (r == 85 && cur_argC >= 1 && cur_argC <= N && inst->tasks[cur_argC].elig_K >= 2)
                         ? cur_argC : multi_elig_ids[next_u64() % multi_elig_ids.size()];
                int ek = inst->tasks[id].elig_K;
                int old_p = cand_pref[id];
                cand_pref[id] = (old_p + 1 + (int)(next_u64() % ek)) % (ek + 1);
            } else if (r < 86 && ranked.size() >= 2) {
                size_t idx = next_u64() % (ranked.size() - 1);
                size_t dist = 1 + (next_u64() % min<size_t>(3, ranked.size() - 1 - idx));
                int a = ranked[idx], b = ranked[idx + dist];
                double pa = base_state.task_priority(a, best_pol, &cand_mult, fl_ptr);
                double pb = base_state.task_priority(b, best_pol, &cand_mult, fl_ptr);
                if (pa > 1e-9 && pb > 1e-9) {
                    double ratio = pb / pa;
                    cand_mult[a] = max(0.002, min(50.0, cand_mult[a] * ratio * 1.03));
                    cand_mult[b] = max(0.002, min(50.0, cand_mult[b] / ratio * 0.97));
                }
            } else {
                int km = 1 + (int)(next_u64() % min<size_t>(4, rem_ids.size()));
                for (int m = 0; m < km; ++m) {
                    int id = rem_ids[next_u64() % rem_ids.size()];
                    double f = exp((rand_01() - 0.5) * 0.90);
                    cand_mult[id] = max(0.002, min(50.0, cand_mult[id] * f));
                }
            }

            double u_acc = rand_01();
            long long acc_lim = cur_V + (long long)floor(-temp * log(max(1e-12, u_acc)));
            long long cut_lim = max(best_V - 1, acc_lim);
            long long V = eval_policy(cand_pol, &cand_mult, &cand_pref, fl_ptr, cut_lim);
            if (V <= acc_lim) {
                cur_V = V;
                cur_mult.swap(cand_mult);
                cur_pref.swap(cand_pref);
                cur_pol = cand_pol;
                cur_maxF_sa = sim.cur_max_F;
                cur_argC = sim.argmax_C;
                cur_argF = sim.argmax_F;
                accepted_since_sort++;
                if (V < best_V) {
                    best_V = V;
                    best_sumD = sim.cur_sum_D;
                    best_maxC = sim.cur_max_C;
                    best_maxF = sim.cur_max_F;
                    best_argC = sim.argmax_C;
                    best_argF = sim.argmax_F;
                    best_pol = cur_pol;
                    best_mult = cur_mult;
                    best_pref_gpu = cur_pref;
                    best_decs.swap(cur_decs);
                    no_imp = 0;
                } else {
                    no_imp++;
                }
            } else {
                no_imp++;
            }
        }

        // Phase 3B: Secondary diverse-policy mini-SA if runner-up policy is close (within 4.5%)!
        if (run_second && elapsed_ms() < budget_ms * 0.94) {
            Policy sp = second_pol;
            if (best_pol.f_cap > 0) { sp.f_cap = best_pol.f_cap; sp.f_mem_cap = best_pol.f_mem_cap; }
            vector<double> smult(N + 1, 1.0);
            vector<int> spref(N + 1, 0);
            long long sV = eval_policy(sp, &smult, &spref);
            if (sV < best_V) {
                best_V = sV; best_sumD = sim.cur_sum_D; best_maxC = sim.cur_max_C; best_maxF = sim.cur_max_F;
                best_pol = sp; best_mult = smult; best_pref_gpu = spref; best_decs.swap(cur_decs);
                fl_ptr = nullptr;
            }
            vector<int> sranked = rem_ids;
            sort(sranked.begin(), sranked.end(), [&](int a, int b) {
                return base_state.task_priority(a, sp, &smult) < base_state.task_priority(b, sp, &smult);
            });
            int s_argC = sim.argmax_C, s_argF = sim.argmax_F;
            double sT0 = max(1.0, (double)sV * min(0.003, max(0.0005, 0.04 / (double)max<size_t>(10, rem_ids.size()))));
            double sT1 = max(0.1, sT0 * 0.03);
            int siters = 3000;
            double s_t0 = elapsed_ms();
            double sa2_end = min(budget_ms * 0.96, budget_ms * 0.985 - sim_ms * 2.2);
            double s_span = max(1.0, sa2_end - s_t0);
            int sacc_sort = 0;
            int sno_imp = 0;
            long long sbest_V = sV;
            vector<double> sbest_m = smult;
            vector<int> sbest_p = spref;
            for (int iter = 0; iter < siters; ++iter) {
                double sel = elapsed_ms();
                if (sel + sim_ms * 1.10 > sa2_end) break;
                if (sno_imp >= 90 && sV > sbest_V) {
                    sV = sbest_V;
                    smult = sbest_m;
                    spref = sbest_p;
                    sno_imp = 0;
                    sacc_sort = 32;
                }
                if (sacc_sort >= 32) {
                    sort(sranked.begin(), sranked.end(), [&](int a, int b) {
                        return base_state.task_priority(a, sp, &smult) < base_state.task_priority(b, sp, &smult);
                    });
                    sacc_sort = 0;
                }
                double sfrac = min(1.0, max(0.0, (sel - s_t0) / s_span));
                double temp = sT0 * pow(sT1 / sT0, sfrac);
                vector<double> cm = smult;
                vector<int> cp = spref;
                uint64_t r = next_u64() % 100;
                if (r < 34 && sranked.size() >= 2) {
                    size_t idx = next_u64() % (sranked.size() - 1);
                    size_t span = sranked.size() - 1 - idx;
                    size_t dist = 1 + (next_u64() % min<size_t>(r < 22 ? 6 : 20, span));
                    int a = sranked[idx], b = sranked[idx + dist];
                    double pa = base_state.task_priority(a, sp, &cm);
                    double pb = base_state.task_priority(b, sp, &cm);
                    if (pa > 1e-9 && pb > 1e-9) {
                        double ratio = pb / pa;
                        cm[a] = max(0.002, min(50.0, cm[a] * ratio * 1.04));
                        cm[b] = max(0.002, min(50.0, cm[b] / ratio * 0.96));
                    }
                } else if (r < 54 && sranked.size() >= 3) {
                    size_t ia = next_u64() % sranked.size();
                    size_t max_step = (r < 48) ? min<size_t>(10, sranked.size() - 1) : (sranked.size() - 1);
                    size_t step = 1 + (next_u64() % max_step);
                    bool go_left = (next_u64() & 1) != 0;
                    size_t ib = go_left ? (ia >= step ? ia - step : min(sranked.size() - 1, ia + step))
                                        : (ia + step < sranked.size() ? ia + step : (ia >= step ? ia - step : 0));
                    if (ia == ib) ib = (ia + 1) % sranked.size();
                    int a = sranked[ia], b = sranked[ib];
                    double pa = base_state.task_priority(a, sp, &cm);
                    double pb = base_state.task_priority(b, sp, &cm);
                    if (pa > 1e-9 && pb > 1e-9) {
                        double jit = (ia > ib) ? 0.96 : 1.04;
                        cm[a] = max(0.002, min(50.0, cm[a] * (pb / pa) * jit));
                    }
                } else if (r < 68 && s_argC >= 1 && s_argC <= N) {
                    cm[s_argC] = max(0.001, cm[s_argC] * (0.20 + 0.60 * rand_01()));
                } else if (r < 78 && s_argF >= 1 && s_argF <= N) {
                    cm[s_argF] = max(0.002, cm[s_argF] * (0.25 + 0.55 * rand_01()));
                } else if (r < 90 && useful_pgpu) {
                    int id = (r == 87 && s_argC >= 1 && s_argC <= N && inst->tasks[s_argC].elig_K >= 2)
                             ? s_argC : multi_elig_ids[next_u64() % multi_elig_ids.size()];
                    int ek = inst->tasks[id].elig_K;
                    int old_p = cp[id];
                    cp[id] = (old_p + 1 + (int)(next_u64() % ek)) % (ek + 1);
                } else if (r < 90 && sranked.size() >= 2) {
                    size_t idx = next_u64() % (sranked.size() - 1);
                    size_t dist = 1 + (next_u64() % min<size_t>(3, sranked.size() - 1 - idx));
                    int a = sranked[idx], b = sranked[idx + dist];
                    double pa = base_state.task_priority(a, sp, &cm);
                    double pb = base_state.task_priority(b, sp, &cm);
                    if (pa > 1e-9 && pb > 1e-9) {
                        double ratio = pb / pa;
                        cm[a] = max(0.002, min(50.0, cm[a] * ratio * 1.03));
                        cm[b] = max(0.002, min(50.0, cm[b] / ratio * 0.97));
                    }
                } else {
                    int id = rem_ids[next_u64() % rem_ids.size()];
                    cm[id] = max(0.002, min(50.0, cm[id] * exp((rand_01() - 0.5) * 0.85)));
                }
                double u_acc = rand_01();
                long long acc_lim = sV + (long long)floor(-temp * log(max(1e-12, u_acc)));
                long long cut_lim = max(best_V - 1, acc_lim);
                long long V = eval_policy(sp, &cm, &cp, nullptr, cut_lim);
                if (V <= acc_lim) {
                    sV = V; smult.swap(cm); spref.swap(cp);
                    s_argC = sim.argmax_C; s_argF = sim.argmax_F;
                    sacc_sort++;
                    if (V < sbest_V) {
                        sbest_V = V; sbest_m = smult; sbest_p = spref; sno_imp = 0;
                    } else {
                        sno_imp++;
                    }
                    if (V < best_V) {
                        best_V = V; best_sumD = sim.cur_sum_D; best_maxC = sim.cur_max_C; best_maxF = sim.cur_max_F;
                        best_pol = sp; best_mult = smult; best_pref_gpu = spref; best_decs.swap(cur_decs);
                        fl_ptr = nullptr;
                    }
                } else {
                    sno_imp++;
                }
            }
        }

        }

        // Phase 4A: Post-SA quick ws_oversub polish on final task ordering (both standard & EDF)!
        double p4_sim_ms = edf_won ? edf_sim_ms : sim_ms;
        if (best_pol.ws_oversub > 0.0 && elapsed_ms() + p4_sim_ms * 1.05 < budget_ms * 0.985) {
            double bw = best_pol.ws_oversub;
            for (double mul : {0.92, 1.08}) {
                if (elapsed_ms() + p4_sim_ms * 1.05 > budget_ms * 0.99) break;
                Policy p = best_pol;
                p.ws_oversub = max(0.85, bw * mul);
                long long V;
                if (edf_won) {
                    sim.copy_from(base_state);
                    V = sim.simulate_edf(start_launch_t, p, best_D, best_alpha, cur_decs, &best_pref_gpu, best_V - 1, hard_cpu_cap);
                } else {
                    V = eval_policy(p, &best_mult, &best_pref_gpu, fl_ptr, best_V - 1);
                }
                if (V < best_V) {
                    best_V = V; best_sumD = sim.cur_sum_D; best_maxC = sim.cur_max_C; best_maxF = sim.cur_max_F;
                    best_pol = p; best_decs.swap(cur_decs);
                }
            }
        }
        // Phase 4: Post-SA F_cap polish on the final optimized ordering (supports both standard and EDF schedules)!
        if (best_maxF > 15 && (double)best_maxF > 0.005 * (double)best_V && elapsed_ms() < budget_ms * 0.985) {
            long long orig_f = best_maxF;
            vector<double> p4_fracs = (p2b_evals <= 2) ? vector<double>{0.30, 0.55, 0.78} : vector<double>{0.86, 0.72, 0.58};
            for (double fr : p4_fracs) {
                if (elapsed_ms() + p4_sim_ms * 1.05 > budget_ms) break;
                long long cf = max(1LL, (long long)(fr * (double)orig_f));
                if (cf <= base_state.cur_max_F) continue;
                Policy p = best_pol;
                p.f_cap = cf;
                p.f_mem_cap = 0.85;
                long long V;
                if (edf_won) {
                    sim.copy_from(base_state);
                    V = sim.simulate_edf(start_launch_t, p, best_D, best_alpha, cur_decs, &best_pref_gpu, best_V - 1, hard_cpu_cap);
                } else {
                    V = eval_policy(p, &best_mult, &best_pref_gpu, fl_ptr, best_V - 1);
                }
                if (V < best_V) {
                    best_V = V;
                    best_sumD = sim.cur_sum_D;
                    best_maxC = sim.cur_max_C;
                    best_maxF = sim.cur_max_F;
                    best_pol = p;
                    best_decs.swap(cur_decs);
                }
            }
        }
    }

    if (mem_dom && budget_ms >= 30.0 && process_cpu_ms() < min(740.0, hard_cpu_cap)) {
        compact_calendar_pass1(base_state, start_launch_t, best_decs, best_V, 16.0, min(770.0, hard_cpu_cap + 18.0));
    }
    (void)best_sumD;
    (void)best_argF;
    return best_decs;
}

// ============================================================================
// Online Self-Calibrating Mini-Lookahead (discovers best policy for live workload!)
// ============================================================================
static Policy calibrate_online_policy(const SchedulerState& state, long long launch_t,
                                      const Policy& cur_pol, bool het_gpus, double budget_ms) {
    auto t0 = chrono::steady_clock::now();
    auto elapsed_ms = [&]() -> double {
        return chrono::duration<double, milli>(chrono::steady_clock::now() - t0).count();
    };
    const Instance* inst = state.inst;
    double tc = (double)inst->sum_work_arrived * inst->inv_KB;
    double tm = (double)inst->sum_mem_area_arrived * inst->inv_sum_M;
    double ratio = tm / max(1e-6, tc);

    vector<Policy> cands;
    cands.push_back(cur_pol);
    {
        Policy pcl = cur_pol;
        pcl.edf_beta = (cur_pol.edf_beta > 0.0) ? 0.0 : 1.10;
        cands.push_back(pcl);
    }
    if (ratio > 1.05) {
        cands.push_back({2, 1.0, 1.0, 0.05, 0.0, 0.30, 1.35, 0, false, 2.2, cur_pol.f_cap, cur_pol.f_mem_cap, 0, 4, 0.62, true, false, true, het_gpus, 0.0, 1.0, false, false, 0.0, 0, 0.5});
        {
            Policy p7 = {7, 0.05, 1.0, 0.0, 0.25, 0.40, 1.35, 0, false, 2.2, cur_pol.f_cap, cur_pol.f_mem_cap, 0, 4, 0.60, true, true, true, false, 0.0, 12.0, false, true, 0.0, 0, 0.5};
            p7.lam_mem = 0.75;
            p7.lp_exec_mode = inst->all_trees ? 0 : 2;
            p7.use_lp_ws = !inst->all_trees;
            cands.push_back(p7);
        }
        cands.push_back({4, 0.05, 1.0, 0.02, 0.55, 0.20, 1.15, 0, false, 2.2, cur_pol.f_cap, cur_pol.f_mem_cap, 3, 4, 0.60, true, true, true, false, 0.0, 0.0, false, true});
        cands.push_back({0, 0.05, 1.0, 0.02, 0.05, 0.20, 1.00, 0, false, 2.2, cur_pol.f_cap, cur_pol.f_mem_cap, 3, 1, 0.60, false, true, true, false, 0.0, 0.0, false, true});
        cands.push_back({0, 0.05, 1.0, 0.02, 0.05, 0.20, 1.15, 0, false, 2.2, cur_pol.f_cap, cur_pol.f_mem_cap, 0, 4, 0.60, true, true, true, false, 0.0, 0.0, false, false});
        cands.push_back({0, 0.05, 1.0, 0.02, 0.05, 0.20, 0.95, 0, false, 2.2, cur_pol.f_cap, cur_pol.f_mem_cap, 3, 2, 0.55, false, true, false, false, 0.0, 0.0, false, false});
    } else {
        cands.push_back({1, 1.0, 0.0, 0.08, 0.0, 0.85, 2.00, 0, false, 2.2, cur_pol.f_cap, cur_pol.f_mem_cap, 0, 0, 0.72, true, false, false, het_gpus, 0.0, 0.0, false, false});
        {
            Policy pcl1 = {1, 1.0, 0.0, 0.08, 0.0, 0.85, 2.00, 0, false, 2.2, cur_pol.f_cap, cur_pol.f_mem_cap, 0, 0, 0.72, true, false, false, het_gpus, 0.0, 0.0, false, false};
            pcl1.edf_beta = 1.10;
            cands.push_back(pcl1);
        }
        cands.push_back({1, 1.0, 0.0, 0.08, 0.0, 0.92, 2.00, 0, false, 2.2, cur_pol.f_cap, cur_pol.f_mem_cap, 0, 0, 0.72, true, false, false, het_gpus, 0.0, 1.8, false, false});
        cands.push_back({3, 1.0, 0.0, 0.65, 0.0, 0.85, 1.80, 0, false, 2.2, cur_pol.f_cap, cur_pol.f_mem_cap, 0, 0, 0.72, true, false, false, het_gpus, 0.0, 1.8, false, false});
        cands.push_back({1, 1.0, 0.0, 0.08, 0.0, 0.30, 1.60, 0, false, 2.2, cur_pol.f_cap, cur_pol.f_mem_cap, 1, 0, 0.72, true, false, false, het_gpus, 0.0, 1.2, false, false});
        cands.push_back({2, 1.0, 1.0, 0.08, 0.0, 0.45, 1.60, 0, false, 2.2, cur_pol.f_cap, cur_pol.f_mem_cap, 0, 0, 0.70, true, false, false, het_gpus, 0.0, 1.2, false, false});
        if (ratio > 0.70) {
            cands.push_back({0, 0.15, 1.0, 0.05, 0.20, 0.22, 1.15, 0, false, 2.2, cur_pol.f_cap, cur_pol.f_mem_cap, 3, 4, 0.60, true, true, true, het_gpus, 0.0, 0.0, false, false});
        }
    }

    static SchedulerState sim;
    static vector<Decision> tmp_decs;
    bool use_full_V = (inst->N <= 35);
    // Controllable future-cost baseline (removes irreversible sunk historical flow time!)
    long long sunk_D = state.cur_sum_D + (long long)state.rem_unfinished_cnt * launch_t - state.sum_unfinished_A;
    long long base_obj = numeric_limits<long long>::max();
    long long best_obj = numeric_limits<long long>::max();
    Policy best_p = cur_pol;
    double cal_hard_cpu = min(620.0, process_cpu_ms() + budget_ms + 8.0);
    for (size_t i = 0; i < cands.size(); ++i) {
        if (i > 0 && (elapsed_ms() > budget_ms || process_cpu_ms() >= cal_hard_cpu)) break;
        sim.copy_from(state);
        long long V = sim.simulate_to_completion(launch_t, cands[i], tmp_decs, nullptr, nullptr, nullptr,
                                                 numeric_limits<long long>::max(), cal_hard_cpu);
        if (V == numeric_limits<long long>::max()) break;
        long long fut_D = max(1LL, sim.cur_sum_D - sunk_D);
        long long obj = use_full_V
            ? (fut_D + max(0LL, sim.cur_max_C - state.cur_max_C) + max(0LL, sim.cur_max_F - state.cur_max_F))
            : fut_D;
        if (i == 0) {
            base_obj = obj;
            best_obj = obj;
            best_p = cands[0];
        } else if (obj < best_obj && (double)obj < (double)base_obj * 0.993) {
            best_obj = obj;
            best_p = cands[i];
        }
    }
    return best_p;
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
    inst.inv_M.resize(inst.K + 1);
    inst.sum_M = 0;
    for (int k = 1; k <= inst.K; ++k) {
        io.read_int(inst.M[k]);
        inst.sum_M += inst.M[k];
        inst.inv_M[k] = 1.0 / (double)max(1LL, inst.M[k]);
    }
    inst.inv_M1 = inst.inv_M[1];
    inst.inv_B = 1.0 / (double)max(1, inst.B);
    inst.inv_KB = 1.0 / (double)max(1, inst.K * inst.B);
    inst.inv_sum_M = 1.0 / (double)max(1LL, inst.sum_M);
    inst.inv_avg_M = (double)inst.K / (double)max(1LL, inst.sum_M);
    inst.tasks.resize(inst.N + 1);

    SchedulerState state;
    state.init(&inst);

    bool het_gpus = (inst.K > 1 && inst.M[inst.K] < inst.M[1] * 7 / 10);

    Policy online_pol;
    online_pol.pri_mode = 1;
    online_pol.w_comp = 1.0;
    online_pol.w_mem = 1.0;
    online_pol.w_cp = 0.12;
    online_pol.w_peak_cp = 0.15;
    online_pol.active_bonus = 0.72;
    online_pol.ws_oversub = 2.00;
    online_pol.max_active = 0;
    online_pol.holdback_slow = false;
    online_pol.holdback_ratio = 2.0;
    online_pol.f_cap = 0;
    online_pol.f_mem_cap = 0.40;
    online_pol.gpu_fit_mode = 0;
    online_pol.kernel_mode = 0;
    online_pol.mem_tight_thr = 0.72;
    online_pol.allow_split = true;
    online_pol.aggressive_pin = false;
    online_pol.allow_small_home = het_gpus;
    online_pol.avg_mem_blend = 0.0;
    online_pol.slack_weight = 1.1;
    online_pol.jit_mem = false;

    if (inst.B == 1) {
        online_pol.max_active = 0;
        online_pol.active_bonus = 1.00;
        online_pol.w_cp = 0.05;
        online_pol.holdback_slow = false;
        online_pol.slack_weight = 1.2;
        online_pol.inflight_w = 0.5;
    }

    vector<Decision> step_decs;
    step_decs.reserve(256);

    long long t;
    int n_in;
    long long next_ev = numeric_limits<long long>::max();
    bool has_pending_work = false;
    bool online_calibrated = false;
    bool online_lp_enabled = false;
    int cal_stage = 0;
    int cal_t1 = max(8, min(35, inst.N / 5));
    int cal_t2 = max(25, inst.N / 2);
    double online_cal_ms = 0.0;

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
            if (online_lp_enabled && !tg.is_tree && n <= 160 && inst.arrived_tasks + 1 < inst.N) {
                tg.ensure_lp();
            }
            if (!tg.is_tree) inst.all_trees = false;
            long long em = 0;
            tg.elig_K = 1;
            for (int k = 1; k <= inst.K; ++k) {
                if (inst.M[k] >= tg.seq_peak) { em += inst.M[k]; tg.elig_K = k; }
            }
            if (em == 0) em = inst.M[1];
            tg.elig_frac = (double)em * inst.inv_sum_M;
            if (tg.elig_frac < inst.min_elig_frac) inst.min_elig_frac = tg.elig_frac;
            tg.node_off = (int)inst.total_kernels_arrived;
            tg.n_blks = (n >= 64 && n <= 1024) ? ((n + 15) >> 4) : 0;
            if (tg.n_blks > 0) {
                tg.blk_node_off = inst.total_blk_nodes_arrived;
                inst.total_blk_nodes_arrived += n;
                tg.blk_off = inst.total_blks_arrived;
                inst.total_blks_arrived += tg.n_blks;
            }
            inst.arrived_tasks++;
            inst.total_kernels_arrived += n;
            inst.sum_work_arrived += tg.total_work;
            inst.sum_mem_area_arrived += (double)tg.mem_area;
            inst.sum_cp_arrived += tg.cp_len;
            inst.sum_peak_arrived += tg.seq_peak;
            state.add_arrived_task(id);
            has_pending_work = true;
        }

        // All N tasks arrived -> full offline multi-strategy + F_cap + CP fast-lane + SA optimization!
        if (inst.arrived_tasks == inst.N) {
            long long rem_k = inst.total_kernels_arrived - state.scheduled_total;
            double cpu_used_ms = process_cpu_ms();
            double budget_ms = min(560.0, max(0.0, 620.0 - cpu_used_ms));
            if (cpu_used_ms < 580.0) budget_ms = max(budget_ms, min(45.0, 620.0 - cpu_used_ms));
            if (t > 200000) budget_ms = min(budget_ms, 45.0);
            else if (t > 20000) budget_ms = min(budget_ms, 250.0);
            else if (t > 0) budget_ms = min(min(budget_ms, 520.0), max(0.0, 580.0 - cpu_used_ms));
            if (rem_k <= 30) budget_ms = min(budget_ms, 20.0);
            if (cpu_used_ms >= 700.0) budget_ms = 0.0;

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

        // Physics-based online regime auto-adaptation (until self-calibrated on live backlog!)
        if (!online_calibrated && inst.arrived_tasks >= 3 && inst.B > 1) {
            double tc = (double)inst.sum_work_arrived * inst.inv_KB;
            double tm = (double)inst.sum_mem_area_arrived * inst.inv_sum_M;
            double ratio = tm / max(1e-6, tc);
            if (ratio > 1.25) {
                online_pol.pri_mode = 7;
                online_pol.lam_mem = 0.75;
                online_pol.w_comp = 0.05;
                online_pol.w_mem = 1.0;
                online_pol.w_cp = 0.0;
                online_pol.w_peak_cp = 0.25;
                online_pol.active_bonus = 0.40;
                online_pol.ws_oversub = 1.35;
                online_pol.gpu_fit_mode = 0;
                online_pol.kernel_mode = 4;
                online_pol.aggressive_pin = true;
                online_pol.use_par_peak = true;
                online_pol.dyn_par_ws = true;
                online_pol.allow_small_home = false;
                online_pol.avg_mem_blend = 0.0;
                online_pol.slack_weight = 12.0;
                online_pol.jit_mem = false;
                online_pol.inflight_w = 0.5;
                online_pol.lp_exec_mode = inst.all_trees ? 0 : 2;
                online_pol.use_lp_ws = !inst.all_trees;
                if (!online_lp_enabled && !inst.all_trees) {
                    online_lp_enabled = true;
                    for (int id : state.waiting_tasks) {
                        if (inst.tasks[id].n <= 160) inst.tasks[id].ensure_lp();
                    }
                    for (int id : state.live_tasks) {
                        if (inst.tasks[id].n <= 160) inst.tasks[id].ensure_lp();
                    }
                    state.online_idx_valid = false;
                }
            } else if (ratio > 0.65) {
                online_pol.pri_mode = 2;
                online_pol.w_comp = 1.0;
                online_pol.w_mem = 1.0;
                online_pol.w_cp = 0.12;
                online_pol.active_bonus = 0.45;
                online_pol.ws_oversub = 1.65;
                online_pol.gpu_fit_mode = 0;
                online_pol.kernel_mode = 0;
                online_pol.aggressive_pin = false;
                online_pol.use_par_peak = false;
                online_pol.dyn_par_ws = false;
                online_pol.allow_small_home = het_gpus;
                online_pol.avg_mem_blend = 0.0;
                online_pol.slack_weight = 1.1;
                online_pol.jit_mem = false;
                online_pol.inflight_w = 0.5;
            } else {
                online_pol.pri_mode = 6;
                online_pol.w_comp = 1.0;
                online_pol.w_mem = 0.0;
                online_pol.w_cp = 0.35;
                online_pol.active_bonus = 0.85;
                online_pol.ws_oversub = 1.65;
                online_pol.gpu_fit_mode = 0;
                online_pol.kernel_mode = 0;
                online_pol.aggressive_pin = false;
                online_pol.use_par_peak = false;
                online_pol.dyn_par_ws = false;
                online_pol.allow_small_home = het_gpus;
                online_pol.avg_mem_blend = 0.0;
                online_pol.slack_weight = 2.5;
                online_pol.jit_mem = false;
                online_pol.inflight_w = 1.0;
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
            if (inst.B == 1 && inst.N > 40) {
                online_pol.f_cap = 0;
            }
        }

        // Online self-calibrating mini-lookahead on real backlog (strict <= 28ms total budget!)
        if (online_cal_ms < 25.0) {
            size_t backlog = state.waiting_tasks.size() + state.live_tasks.size();
            double tc = (double)inst.sum_work_arrived * inst.inv_KB;
            double tm = (double)inst.sum_mem_area_arrived * inst.inv_sum_M;
            double ratio = tm / max(1e-6, tc);
            size_t min_bl = (inst.N <= 35) ? 4 : (ratio > 1.05 ? 6 : 12);
            bool trigger = (cal_stage == 0 && inst.arrived_tasks >= cal_t1 && backlog >= min_bl) ||
                           (cal_stage == 1 && inst.arrived_tasks >= cal_t2 && backlog >= min_bl + 4);
            if (trigger && process_cpu_ms() < 520.0) {
                auto ct0 = chrono::steady_clock::now();
                double rem_b = min(14.0, 28.0 - online_cal_ms);
                online_pol = calibrate_online_policy(state, t + 1, online_pol, het_gpus, rem_b);
                online_cal_ms += chrono::duration<double, milli>(chrono::steady_clock::now() - ct0).count();
                online_calibrated = true;
                cal_stage++;
            }
        }
        state.track_par_ws = online_pol.use_par_peak;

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

        next_ev = min(state.next_event_time(), state.next_online_f_wake(launch_t, online_pol));
        has_pending_work = false;
    }

    return 0;
}

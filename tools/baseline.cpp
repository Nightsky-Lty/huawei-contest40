#include <algorithm>
#include <cstdio>
#include <queue>
#include <vector>

using namespace std;

struct Task {
    int id = 0;
    int n = 0, e = 0;
    long long s_total = 0;
    vector<int> tau;
    vector<int> in_deg;
    vector<long long> in_mem;
    vector<vector<int>> adj;
    int assigned_gpu = -1;
    bool started = false;
};

struct FinEvent {
    long long fin_t; // kernel stops at end of fin_t (fin_t = S + tau - 1)
    int id;
    int v;
    int gpu;
    bool operator>(const FinEvent& o) const { return fin_t > o.fin_t; }
};

int main() {
    int N, K, B;
    if (scanf("%d %d %d", &N, &K, &B) != 3) return 0;
    vector<long long> M(K + 1);
    for (int k = 1; k <= K; ++k) scanf("%lld", &M[k]);

    vector<Task> tasks(N + 1);
    vector<long long> reserved(K + 1, 0);
    vector<int> running(K + 1, 0);
    vector<queue<pair<int, int>>> gpu_q(K + 1);
    priority_queue<FinEvent, vector<FinEvent>, greater<FinEvent>> fin_pq;

    vector<int> waiting_tasks;
    long long total_kernels = 0;
    long long scheduled = 0;
    int arrived_tasks = 0;

    long long t;
    int n_in;
    while (scanf("%lld %d", &t, &n_in) == 2) {
        for (int i = 0; i < n_in; ++i) {
            int id, n, e;
            scanf("%d %d %d", &id, &n, &e);
            Task& tk = tasks[id];
            tk.id = id;
            tk.n = n;
            tk.e = e;
            tk.tau.resize(n + 1);
            tk.in_deg.assign(n + 1, 0);
            tk.in_mem.assign(n + 1, 0);
            tk.adj.assign(n + 1, {});
            for (int v = 1; v <= n; ++v) scanf("%d", &tk.tau[v]);
            for (int j = 0; j < e; ++j) {
                int u, v;
                long long s;
                scanf("%d %d %lld", &u, &v, &s);
                tk.adj[u].push_back(v);
                tk.in_deg[v]++;
                tk.in_mem[v] += s;
                tk.s_total += s;
            }
            waiting_tasks.push_back(id);
            total_kernels += n;
            arrived_tasks++;
        }

        // 1. Memory reservation for waiting tasks Q_t:
        // Sort non-decreasingly by s_total, tie-break by id
        sort(waiting_tasks.begin(), waiting_tasks.end(), [&](int a, int b) {
            if (tasks[a].s_total != tasks[b].s_total)
                return tasks[a].s_total < tasks[b].s_total;
            return a < b;
        });

        vector<int> next_waiting;
        next_waiting.reserve(waiting_tasks.size());
        for (int id : waiting_tasks) {
            Task& tk = tasks[id];
            int best_k = -1;
            for (int k = K; k >= 1; --k) {
                if (M[k] - reserved[k] >= tk.s_total) {
                    best_k = k;
                    break;
                }
            }
            if (best_k != -1) {
                reserved[best_k] += tk.s_total;
                tk.assigned_gpu = best_k;
                tk.started = true;
                for (int v = 1; v <= tk.n; ++v) {
                    if (tk.in_deg[v] == 0) {
                        gpu_q[best_k].push({id, v});
                    }
                }
            } else {
                next_waiting.push_back(id);
            }
        }
        waiting_tasks.swap(next_waiting);

        // 2. Process kernels stopping at time step t (i.e. fin_t == t)
        while (!fin_pq.empty() && fin_pq.top().fin_t == t) {
            FinEvent ev = fin_pq.top();
            fin_pq.pop();
            running[ev.gpu]--;
            Task& tk = tasks[ev.id];
            reserved[ev.gpu] -= tk.in_mem[ev.v];
            for (int nxt : tk.adj[ev.v]) {
                if (--tk.in_deg[nxt] == 0) {
                    gpu_q[ev.gpu].push({ev.id, nxt});
                }
            }
        }

        // 3. Launch kernels on each GPU up to parallelism limit B at t + 1
        struct Out { int id, v; long long s; int k; };
        vector<Out> outs;
        for (int k = 1; k <= K; ++k) {
            while (running[k] < B && !gpu_q[k].empty()) {
                auto [id, v] = gpu_q[k].front();
                gpu_q[k].pop();
                running[k]++;
                long long start_t = t + 1;
                outs.push_back({id, v, start_t, k});
                fin_pq.push({start_t + tasks[id].tau[v] - 1, id, v, k});
                scheduled++;
            }
        }

        printf("%zu\n", outs.size());
        for (const auto& o : outs) {
            printf("%d %d %lld %d\n", o.id, o.v, o.s, o.k);
        }
        fflush(stdout);

        if (arrived_tasks == N && scheduled == total_kernels) break;
    }
    return 0;
}

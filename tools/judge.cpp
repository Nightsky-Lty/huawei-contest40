#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using namespace std;

struct Edge {
    int u, v;
    long long s;
};

struct Task {
    int id;
    int arrival;
    int n, e;
    vector<int> tau;   // 1-indexed
    vector<Edge> edges;
};

struct TestCase {
    int N, K, B;
    vector<long long> M; // 1-indexed
    vector<Task> tasks;  // 1-indexed by id
    long long t_max;
    long long total_kernels;
};

static TestCase load_test(const string& path) {
    ifstream fin(path);
    if (!fin) {
        cerr << "Failed to open test file: " << path << "\n";
        exit(1);
    }
    TestCase tc;
    fin >> tc.N >> tc.K >> tc.B;
    tc.M.resize(tc.K + 1);
    for (int k = 1; k <= tc.K; ++k) fin >> tc.M[k];
    tc.tasks.resize(tc.N + 1);

    int loaded = 0;
    long long max_A = 0;
    long long sum_tau = 0;
    tc.total_kernels = 0;
    while (loaded < tc.N) {
        int t, cnt;
        if (!(fin >> t >> cnt)) {
            cerr << "Unexpected EOF in test file: " << path << "\n";
            exit(1);
        }
        for (int i = 0; i < cnt; ++i) {
            Task task;
            fin >> task.id >> task.n >> task.e;
            task.arrival = t;
            max_A = max<long long>(max_A, t);
            task.tau.resize(task.n + 1);
            for (int v = 1; v <= task.n; ++v) {
                fin >> task.tau[v];
                sum_tau += task.tau[v];
            }
            task.edges.resize(task.e);
            for (int j = 0; j < task.e; ++j) {
                fin >> task.edges[j].u >> task.edges[j].v >> task.edges[j].s;
            }
            tc.total_kernels += task.n;
            tc.tasks[task.id] = std::move(task);
            loaded++;
        }
    }
    tc.t_max = max_A + sum_tau;
    return tc;
}

struct EvalResult {
    bool ok = false;
    string error;
    long long V = 0;
    long long sum_D = 0;
    long long max_C = 0;
    long long max_F = 0;
    double wall_ms = 0.0;
    double cpu_ms = 0.0;
    double user_ms = 0.0;
    double sys_ms = 0.0;
    long long steps_interacted = 0;
};

static EvalResult run_interactive(const TestCase& tc, const string& exe_path, bool verbose = false) {
    EvalResult res;
    int to_child[2], from_child[2];
    if (pipe(to_child) != 0 || pipe(from_child) != 0) {
        res.error = "pipe() failed";
        return res;
    }

    auto t_start = chrono::steady_clock::now();
    pid_t pid = fork();
    if (pid < 0) {
        res.error = "fork() failed";
        return res;
    }
    if (pid == 0) {
        dup2(to_child[0], STDIN_FILENO);
        dup2(from_child[1], STDOUT_FILENO);
        close(to_child[0]);
        close(to_child[1]);
        close(from_child[0]);
        close(from_child[1]);
        execl(exe_path.c_str(), exe_path.c_str(), (char*)nullptr);
        _exit(127);
    }

    close(to_child[0]);
    close(from_child[1]);

    FILE* fout = fdopen(to_child[1], "w");
    FILE* fin = fdopen(from_child[0], "r");

    // Group tasks by arrival time
    map<int, vector<int>> arrivals;
    for (int id = 1; id <= tc.N; ++id) {
        arrivals[tc.tasks[id].arrival].push_back(id);
    }

    // Send header
    fprintf(fout, "%d %d %d\n", tc.N, tc.K, tc.B);
    for (int k = 1; k <= tc.K; ++k) {
        fprintf(fout, "%lld%c", tc.M[k], (k == tc.K ? '\n' : ' '));
    }
    fflush(fout);

    vector<vector<long long>> S(tc.N + 1);
    vector<vector<int>> G(tc.N + 1);
    for (int id = 1; id <= tc.N; ++id) {
        S[id].assign(tc.tasks[id].n + 1, -1);
        G[id].assign(tc.tasks[id].n + 1, -1);
    }

    long long scheduled_count = 0;
    auto arr_it = arrivals.begin();

    for (long long t = 0; t <= tc.t_max && scheduled_count < tc.total_kernels; ++t) {
        res.steps_interacted++;
        if (arr_it != arrivals.end() && arr_it->first == t) {
            const auto& ids = arr_it->second;
            fprintf(fout, "%lld %zu\n", t, ids.size());
            for (int id : ids) {
                const auto& task = tc.tasks[id];
                fprintf(fout, "%d %d %d\n", task.id, task.n, task.e);
                for (int v = 1; v <= task.n; ++v) {
                    fprintf(fout, "%d%c", task.tau[v], (v == task.n ? '\n' : ' '));
                }
                for (const auto& e : task.edges) {
                    fprintf(fout, "%d %d %lld\n", e.u, e.v, e.s);
                }
            }
            ++arr_it;
        } else {
            fprintf(fout, "%lld 0\n", t);
        }
        if (fflush(fout) != 0) {
            res.error = "Broken pipe writing to solution at t=" + to_string(t);
            break;
        }

        int n_out = 0;
        if (fscanf(fin, "%d", &n_out) != 1) {
            res.error = "Failed to read N_out at t=" + to_string(t) +
                        " (scheduled " + to_string(scheduled_count) + "/" + to_string(tc.total_kernels) + ")";
            break;
        }
        if (n_out < 0) {
            res.error = "Negative N_out at t=" + to_string(t);
            break;
        }

        for (int j = 0; j < n_out; ++j) {
            int id, v, k;
            long long s_t;
            if (fscanf(fin, "%d %d %lld %d", &id, &v, &s_t, &k) != 4) {
                res.error = "Failed to read scheduling entry at t=" + to_string(t);
                break;
            }
            if (id < 1 || id > tc.N) {
                res.error = "Invalid task id " + to_string(id) + " at t=" + to_string(t);
                break;
            }
            if (tc.tasks[id].arrival > t) {
                res.error = "Scheduled task " + to_string(id) + " before arrival " + to_string(tc.tasks[id].arrival) + " at t=" + to_string(t);
                break;
            }
            if (v < 1 || v > tc.tasks[id].n) {
                res.error = "Invalid kernel " + to_string(v) + " for task " + to_string(id);
                break;
            }
            if (k < 1 || k > tc.K) {
                res.error = "Invalid GPU " + to_string(k);
                break;
            }
            if (s_t <= t || s_t > tc.t_max) {
                res.error = "Invalid start time S=" + to_string(s_t) + " at t=" + to_string(t) + " (t_max=" + to_string(tc.t_max) + ")";
                break;
            }
            if (S[id][v] != -1) {
                res.error = "Duplicate scheduling for task " + to_string(id) + " kernel " + to_string(v);
                break;
            }
            S[id][v] = s_t;
            G[id][v] = k;
            scheduled_count++;
        }
        if (!res.error.empty()) break;
    }

    fclose(fout);
    fclose(fin);

    int status = 0;
    struct rusage ru;
    wait4(pid, &status, 0, &ru);
    auto t_end = chrono::steady_clock::now();
    res.wall_ms = chrono::duration<double, milli>(t_end - t_start).count();
    res.user_ms = ru.ru_utime.tv_sec * 1000.0 + ru.ru_utime.tv_usec / 1000.0;
    res.sys_ms = ru.ru_stime.tv_sec * 1000.0 + ru.ru_stime.tv_usec / 1000.0;
    res.cpu_ms = res.user_ms + res.sys_ms;

    if (!res.error.empty()) return res;

    if (scheduled_count != tc.total_kernels) {
        res.error = "Not all kernels scheduled: " + to_string(scheduled_count) + "/" + to_string(tc.total_kernels);
        return res;
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        res.error = "Solution exited abnormally (status=" + to_string(status) + ")";
        return res;
    }

    // Verify dependencies and build per-GPU sweep-line events for concurrency & memory
    vector<vector<pair<long long, int>>> conc_ev(tc.K + 1);
    vector<vector<pair<long long, long long>>> mem_ev(tc.K + 1);

    for (int id = 1; id <= tc.N; ++id) {
        const auto& task = tc.tasks[id];
        long long C_i = 0;
        long long F_i = (1LL << 60);
        for (int v = 1; v <= task.n; ++v) {
            long long sv = S[id][v];
            int kv = G[id][v];
            long long ev = sv + task.tau[v];
            C_i = max(C_i, ev - 1);
            F_i = min(F_i, sv - task.arrival);
            conc_ev[kv].push_back({sv, +1});
            conc_ev[kv].push_back({ev, -1});
        }
        res.sum_D += (C_i - task.arrival);
        res.max_C = max(res.max_C, C_i);
        res.max_F = max(res.max_F, F_i);

        for (const auto& e : task.edges) {
            long long su = S[id][e.u];
            long long eu = su + task.tau[e.u];
            int ku = G[id][e.u];
            long long sv = S[id][e.v];
            long long ev = sv + task.tau[e.v];
            int kv = G[id][e.v];
            if (eu > sv) {
                res.error = "Dependency violated in task " + to_string(id) + " edge (" +
                            to_string(e.u) + "," + to_string(e.v) + "): S_u+tau=" +
                            to_string(eu) + " > S_v=" + to_string(sv);
                return res;
            }
            if (ku == kv) {
                // Occupied on ku for t in [su, ev - 1]
                mem_ev[ku].push_back({su, +e.s});
                mem_ev[ku].push_back({ev, -e.s});
            } else {
                // Cross-GPU: at time step sv, allocation on kv happens BEFORE deallocation on ku.
                // So occupied on ku for t in [su, sv] => [su, sv + 1)
                // Occupied on kv for t in [sv, ev - 1] => [sv, ev)
                mem_ev[ku].push_back({su, +e.s});
                mem_ev[ku].push_back({sv + 1, -e.s});
                mem_ev[kv].push_back({sv, +e.s});
                mem_ev[kv].push_back({ev, -e.s});
            }
        }
    }

    // Sweep-line check concurrency
    for (int k = 1; k <= tc.K; ++k) {
        auto& ev = conc_ev[k];
        sort(ev.begin(), ev.end());
        long long cur = 0;
        size_t i = 0;
        while (i < ev.size()) {
            long long t = ev[i].first;
            while (i < ev.size() && ev[i].first == t) {
                cur += ev[i].second;
                ++i;
            }
            if (cur > tc.B) {
                res.error = "Concurrency exceeded on GPU " + to_string(k) + " at t=" +
                            to_string(t) + ": " + to_string(cur) + " > B=" + to_string(tc.B);
                return res;
            }
        }
    }

    // Sweep-line check memory
    for (int k = 1; k <= tc.K; ++k) {
        auto& ev = mem_ev[k];
        sort(ev.begin(), ev.end());
        long long cur = 0;
        long long peak = 0;
        size_t i = 0;
        while (i < ev.size()) {
            long long t = ev[i].first;
            while (i < ev.size() && ev[i].first == t) {
                cur += ev[i].second;
                ++i;
            }
            peak = max(peak, cur);
            if (cur > tc.M[k]) {
                res.error = "Memory exceeded on GPU " + to_string(k) + " at t=" +
                            to_string(t) + ": " + to_string(cur) + " > M=" + to_string(tc.M[k]);
                return res;
            }
        }
        if (verbose) {
            cerr << "  GPU " << k << " peak mem: " << peak << " / " << tc.M[k] << "\n";
        }
    }

    res.V = res.sum_D + res.max_C + res.max_F;
    res.ok = true;
    return res;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        cerr << "Usage: " << argv[0] << " <test_file> <solution_exe> [baseline_exe]\n";
        return 1;
    }
    string test_file = argv[1];
    string sol_exe = argv[2];
    string base_exe = (argc >= 4 ? argv[3] : "");

    TestCase tc = load_test(test_file);
    EvalResult sol = run_interactive(tc, sol_exe, false);

    if (!sol.ok) {
        printf("FAIL | %s | ERROR: %s | cpu=%.1fms wall=%.1fms\n",
               test_file.c_str(), sol.error.c_str(), sol.cpu_ms, sol.wall_ms);
        return 2;
    }

    if (base_exe.empty()) {
        printf("PASS | %s | V=%lld (sumD=%lld maxC=%lld maxF=%lld) | cpu=%.1fms wall=%.1fms steps=%lld\n",
               test_file.c_str(), sol.V, sol.sum_D, sol.max_C, sol.max_F,
               sol.cpu_ms, sol.wall_ms, sol.steps_interacted);
        return 0;
    }

    EvalResult base = run_interactive(tc, base_exe, false);
    if (!base.ok) {
        printf("BASE_FAIL | %s | ERROR: %s\n", test_file.c_str(), base.error.c_str());
        return 3;
    }

    // Compute infinite-resource theoretical lower bound LB_V
    long long lb_sumD = 0, lb_maxC = 0;
    for (int id = 1; id <= tc.N; ++id) {
        const auto& tk = tc.tasks[id];
        vector<long long> bl(tk.n + 1, 0);
        vector<vector<int>> adj(tk.n + 1);
        for (const auto& e : tk.edges) adj[e.u].push_back(e.v);
        long long cp = 0;
        for (int v = tk.n; v >= 1; --v) {
            long long mx = 0;
            for (int w : adj[v]) mx = max(mx, bl[w]);
            bl[v] = tk.tau[v] + mx;
            cp = max(cp, bl[v]);
        }
        lb_sumD += cp; // min D_i = (A_i + 1 + cp - 1) - A_i = cp
        lb_maxC = max(lb_maxC, (long long)tk.arrival + cp);
    }
    long long lb_V = lb_sumD + lb_maxC + 1;

    double score = max((double)(base.V - sol.V) / (double)base.V + 1.0, 0.0);
    double max_possible = max((double)(base.V - lb_V) / (double)base.V + 1.0, 0.0);
    printf("PASS | %-26s | score=%.5f (ub<=%.4f) | V=%-9lld base=%-9lld lb=%-8lld | cpu=%5.1fms (u=%4.1f s=%4.1f)\n",
           test_file.substr(test_file.find_last_of('/') + 1).c_str(),
           score, max_possible, sol.V, base.V, lb_V, sol.cpu_ms, sol.user_ms, sol.sys_ms);
    return 0;
}

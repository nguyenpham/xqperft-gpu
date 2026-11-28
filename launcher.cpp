// launcher.cpp - GPU init, TT allocation, CPU recursion above the GPU launch
// depth, CPU-only perft. Ported from perft_gpu_2026's launcher.cu.
#include <map>
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <chrono>
#include <vector>
#include <algorithm>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <intrin.h>
#else
#include <unistd.h>
#endif
#include "launcher.h"
#include "utils.h"
#include "tt.h"

void *preAllocatedBufferHost = nullptr;
uint64 g_preAllocatedMemorySize = 0;
bool g_useTT = true;
int g_deviceTTBudgetMB = 0;      // 0 = auto
int g_hostTTBudgetMB = 0;        // 0 = auto
int g_bfsBudgetMB = 0;           // 0 = auto
double g_leafTTFraction = 0.40;  // share of the device TT budget for the remaining-depth-2 (leaf) table

TTTable deviceTTs[MAX_TT_DEPTH];
LosslessTT hostLosslessTTs[MAX_TT_DEPTH];

extern double g_leafKernelSeconds;   // perft_kernels.cu
static uint64 g_oomFallbackCount = 0;
static uint64 g_gpuCallCount = 0;
static double g_gpuCallTotalTime = 0.0;
static uint64 g_hostTTHits = 0, g_hostTTMisses = 0;
static size_t g_iterPeakBfsMemory = 0;
static Timer g_iterTimer;
static double g_lastProgress = 0;

void initGPU(int gpu)
{
    if (cudaSetDevice(gpu) != cudaSuccess) { fprintf(stderr, "cudaSetDevice failed\n"); exit(1); }
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, gpu);
    size_t freeMem = 0, total = 0;
    cudaMemGetInfo(&freeMem, &total);
    printf("GPU %d: %s, %d SMs, sm_%d%d, memory total %llu MB, free %llu MB\n", gpu, prop.name,
           prop.multiProcessorCount, prop.major, prop.minor,
           (unsigned long long)(total >> 20), (unsigned long long)(freeMem >> 20));
    uint64 target;
    if (g_bfsBudgetMB > 0) target = (uint64)g_bfsBudgetMB << 20;
    else target = g_useTT ? (uint64)(total * 30 / 100) : (uint64)(freeMem * 90 / 100);
    if (target > PREALLOCATED_MEMORY_SIZE) target = PREALLOCATED_MEMORY_SIZE;
    g_preAllocatedMemorySize = target;
    if (cudaMalloc(&preAllocatedBufferHost, g_preAllocatedMemorySize) != cudaSuccess)
    {
        fprintf(stderr, "cannot allocate the BFS buffer (%llu MB)\n", (unsigned long long)(target >> 20));
        exit(1);
    }
    printf("BFS buffer: %llu MB\n", (unsigned long long)(g_preAllocatedMemorySize >> 20));
}

static uint64 floorPow2(uint64 n)
{
    if (n == 0) return 0;
    uint64 p = 1;
    while (p * 2 <= n) p *= 2;
    return p;
}

static uint64 getFreeSystemMemoryBytes()
{
#ifdef _WIN32
    MEMORYSTATUSEX st; st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) return (uint64)st.ullAvailPhys;
    return 0;
#else
    return (uint64)sysconf(_SC_AVPHYS_PAGES) * (uint64)sysconf(_SC_PAGE_SIZE);
#endif
}

// Device TTs: TT[2] (leaf, probed in the fused kernel) and TT[3..launchDepth-1]
// (BFS levels). Host TTs: lossless chained tables for depths launchDepth..maxDepth.
void initTT(int launchDepth, int maxDepth, float branchingFactor)
{
    if (!g_useTT) return;
    memset(deviceTTs, 0, sizeof(deviceTTs));
    memset(hostLosslessTTs, 0, sizeof(hostLosslessTTs));

    if (launchDepth >= 3 && preAllocatedBufferHost)
    {
        uint64 budget;
        if (g_deviceTTBudgetMB > 0) budget = (uint64)g_deviceTTBudgetMB << 20;
        else
        {
            size_t freeMem = 0, totalMem = 0;
            cudaMemGetInfo(&freeMem, &totalMem);
            budget = (uint64)(freeMem * 95 / 100);
        }
        printf("Device TT budget: %llu MB\n", (unsigned long long)(budget >> 20));
        // depths in use: 2 (leaf) if launchDepth >= 3, plus 3..launchDepth-1
        int nBfs = launchDepth - 3;              // number of BFS-level tables
        double leafShare = nBfs > 0 ? g_leafTTFraction : 1.0;
        for (int d = 2; d < launchDepth && d < MAX_TT_DEPTH; d++)
        {
            double share = (d == 2) ? leafShare : (1.0 - leafShare) / nBfs;
            uint64 entries = floorPow2((uint64)(budget * share) / sizeof(TTEntry));
            if (entries < 1024) entries = 1024;
            if (cudaMalloc(&deviceTTs[d].entries, entries * sizeof(TTEntry)) != cudaSuccess)
            {
                printf("Warning: cannot allocate device TT[%d]\n", d);
                deviceTTs[d].entries = nullptr;
                continue;
            }
            cudaMemset(deviceTTs[d].entries, 0, entries * sizeof(TTEntry));
            deviceTTs[d].mask = entries - 1;
            printf("Device TT[%d]: %llu M entries (%llu MB)\n", d, (unsigned long long)(entries >> 20),
                   (unsigned long long)((entries * sizeof(TTEntry)) >> 20));
        }
    }

    int first = launchDepth < 2 ? 2 : launchDepth;
    if (first <= maxDepth)
    {
        uint64 budget;
        if (g_hostTTBudgetMB > 0) budget = (uint64)g_hostTTBudgetMB << 20;
        else
        {
            budget = getFreeSystemMemoryBytes() / 2;   // default: half of the free RAM
            printf("Host TT budget: auto %llu MB (half of the free RAM)\n", (unsigned long long)(budget >> 20));
        }
        double weights[MAX_TT_DEPTH] = {0}, totalW = 0;
        for (int d = first; d <= maxDepth && d < MAX_TT_DEPTH; d++)
        {
            weights[d] = pow((double)branchingFactor, (double)(maxDepth - d));
            totalW += weights[d];
        }
        const uint64 bytesPerSlot = sizeof(LosslessEntry) + sizeof(int32_t);
        for (int d = first; d <= maxDepth && d < MAX_TT_DEPTH; d++)
        {
            uint64 slots = floorPow2((uint64)(budget * weights[d] / totalW) / bytesPerSlot);
            if (slots < (1 << 20)) slots = 1 << 20;
            if (slots > (1ull << 30)) slots = 1ull << 30;
            LosslessTT &t = hostLosslessTTs[d];
            t.buckets = (int32_t *)malloc(slots * sizeof(int32_t));
            t.pool = (LosslessEntry *)malloc(slots * sizeof(LosslessEntry));
            if (!t.buckets || !t.pool)
            {
                free(t.buckets); free(t.pool); memset(&t, 0, sizeof(t));
                printf("Warning: cannot allocate host TT[%d]\n", d);
                continue;
            }
            memset(t.buckets, 0xFF, slots * sizeof(int32_t));
            t.bucketMask = slots - 1;
            t.nextFree = 0;
            t.poolCapacity = (int32_t)slots;
            printf("Host TT[%d] (lossless): %llu M entries (%llu MB)\n", d, (unsigned long long)(slots >> 20),
                   (unsigned long long)((slots * bytesPerSlot) >> 20));
        }
    }
    printf("\n");
    fflush(stdout);
}

void freeTT()
{
    for (int d = 0; d < MAX_TT_DEPTH; d++)
    {
        if (deviceTTs[d].entries) cudaFree(deviceTTs[d].entries);
        deviceTTs[d].entries = nullptr;
        free(hostLosslessTTs[d].buckets);
        free(hostLosslessTTs[d].pool);
        memset(&hostLosslessTTs[d], 0, sizeof(LosslessTT));
    }
}

void resetCallStats()
{
    g_oomFallbackCount = 0;
    g_gpuCallCount = 0;
    g_gpuCallTotalTime = 0;
    g_leafKernelSeconds = 0;
    g_hostTTHits = g_hostTTMisses = 0;
    g_iterPeakBfsMemory = 0;
    g_iterTimer.start();
    g_lastProgress = 0;
}
uint64 getOomFallbackCount() { return g_oomFallbackCount; }

void readGpuStats(unsigned long long out[4], bool reset);
extern double g_leafKernelSeconds;

void printTTStats()
{
#if VERBOSE_LOGGING
    if (preAllocatedBufferHost)
    {
        unsigned long long st[4];
        readGpuStats(st, true);
        if (st[0] || st[2])
            printf("  GPU: %llu leaf threads (TT[2] hits %.1f%%), %llu BFS positions (TT hits %.1f%%)\n",
                   st[0], st[0] ? 100.0 * st[1] / st[0] : 0.0, st[2], st[2] ? 100.0 * st[3] / st[2] : 0.0);
    }
    if (g_gpuCallCount)
        printf("  GPU calls: %llu, GPU time %.2f s (leaf kernel %.2f s), peak BFS memory %llu MB, OOM fallbacks %llu\n",
               (unsigned long long)g_gpuCallCount, g_gpuCallTotalTime, g_leafKernelSeconds,
               (unsigned long long)(g_iterPeakBfsMemory >> 20), (unsigned long long)g_oomFallbackCount);
    uint64 probes = g_hostTTHits + g_hostTTMisses;
    if (probes)
        printf("  Host TT: %llu hits / %llu probes (%.1f%%)\n", (unsigned long long)g_hostTTHits,
               (unsigned long long)probes, 100.0 * g_hostTTHits / probes);
    for (int d = 0; d < MAX_TT_DEPTH; d++)
    {
        const LosslessTT &t = hostLosslessTTs[d];
        if (!t.pool) continue;
        int32_t used = t.nextFree < t.poolCapacity ? t.nextFree : t.poolCapacity;
        printf("  Host TT[%d]: %d / %d entries (%.1f%%)%s\n", d, used, t.poolCapacity,
               100.0 * used / t.poolCapacity, t.nextFree >= t.poolCapacity ? " FULL (new entries dropped)" : "");
    }
    fflush(stdout);
#endif
}

int estimateLaunchDepth(const XQPos *pos, int side, float *outBF)
{
    double p1 = (double)perft_cpu_dispatch(pos, side, 1);
    double p2 = (double)perft_cpu_dispatch(pos, side, 2);
    double p3 = (double)perft_cpu_dispatch(pos, side, 3);
    float geo = (float)sqrt((p3 / p2) * (p2 / p1));
    float ari = (float)(((p3 / p2) + (p2 / p1)) / 2);
    float bf = (geo + ari) / 2;
    if (outBF) *outBF = bf;
    if (ari / geo > 2.0f) return 5;
    // The fused 2-ply leaf removes the last level's arrays: memory ~ bf^(LD-2)
    // leaf threads of ~14 bytes (index, move, 8-byte count).
    double arena = (double)(g_preAllocatedMemorySize ? g_preAllocatedMemorySize : PREALLOCATED_MEMORY_SIZE);
    double leafThreads = arena / 2.0 / 16.0;
    int ld = (int)(log(leafThreads) / log((double)bf)) + 2;
    return ld;
}

static int g_effectiveLD = 0;
int getEffectiveLD() { return g_effectiveLD; }
void setEffectiveLD(int ld) { g_effectiveLD = ld; }

static int g_rootDepth = 0;

// -------------------------------------------------------------------------
// Root-move checkpoint (-progress <file>). A deep run (start perft 12 takes
// days) can be stopped and restarted without losing finished root moves:
// after every root move "<depth> <move> <count>" is appended to the file
// (and flushed); at start the lines of the current depth are read back and
// those root moves are not searched again. The file is plain text: delete it
// to start from scratch.
// -------------------------------------------------------------------------
std::string g_progressFile;
static std::map<std::string, uint128> g_resumed;   // "<depth> <move>" -> count

static bool parseU128(const char *s, uint128 &out)
{
    uint128 r;
    if (!*s) return false;
    for (; *s; s++)
    {
        if (*s < '0' || *s > '9') return false;
        uint128 t = r;
        for (int k = 1; k < 10; k++) r += t;   // r *= 10
        r += (uint64)(*s - '0');
    }
    out = r;
    return true;
}

static void loadProgress(int depth)
{
    g_resumed.clear();
    if (g_progressFile.empty()) return;
    FILE *f = fopen(g_progressFile.c_str(), "r");
    if (!f) return;
    char line[256];
    int n = 0;
    while (fgets(line, sizeof(line), f))
    {
        int d;
        char mv[32], num[64];
        uint128 c;
        if (sscanf(line, "%d %31s %63s", &d, mv, num) == 3 && d == depth && parseU128(num, c))
        {
            g_resumed[std::to_string(d) + " " + mv] = c;
            n++;
        }
    }
    fclose(f);
    if (n) printf("  resumed %d root moves of depth %d from %s\n", n, depth, g_progressFile.c_str());
}

static void saveProgress(int depth, const std::string &mv, const uint128 &c)
{
    if (g_progressFile.empty()) return;
    FILE *f = fopen(g_progressFile.c_str(), "a");
    if (!f) return;
    char buf[48];
    c.toDecimalString(buf, sizeof(buf));
    fprintf(f, "%d %s %s\n", depth, mv.c_str(), buf);
    fclose(f);
}

// Serial CPU recursion down to the launch depth, then one GPU BFS per node.
static uint128 perft_cpu_recurse(const XQPos *pos, int side, int depth, HashPair hash,
                                 void *gpuBuffer, size_t bufferSize)
{
    if (g_useTT && depth >= 2)
    {
        uint64 c;
        if (losslessProbe(hostLosslessTTs[depth], canon(hash), &c)) { g_hostTTHits++; return uint128(c); }
        g_hostTTMisses++;
    }
    uint128 count;
    bool cpuFallback = false;
    if (depth <= g_effectiveLD)
    {
        auto t0 = std::chrono::steady_clock::now();
        count = perft_gpu_host_bfs(pos, side, depth, gpuBuffer, bufferSize);
        if (g_lastBfsOom)
        {
            cpuFallback = true;
            g_oomFallbackCount++;
            if (g_effectiveLD > 3 && depth >= g_effectiveLD)
            {
                printf("  >> OOM at GPU depth %d, launch depth %d -> %d\n", depth, g_effectiveLD, g_effectiveLD - 1);
                g_effectiveLD--;
            }
        }
        else
        {
            g_gpuCallCount++;
            g_gpuCallTotalTime += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (g_lastBfsPeakMemory > g_iterPeakBfsMemory) g_iterPeakBfsMemory = g_lastBfsPeakMemory;
        }
    }
    if (depth > g_effectiveLD || cpuFallback)
    {
        XQWork w;
        loadWork(*pos, w);
        CMove moves[MAX_MOVES];
        int n = generateMovesC(w, side, moves);
        count = 0;
        for (int i = 0; i < n; i++)
        {
            XQWork c = w;
            int from = slotSq(w.w, side * 16 + moves[i].slot());
            int cap = makeMoveC(c, side, moves[i]);
            HashPair ch = g_useTT ? updateHashPair(hash, side, moves[i].slot(), from, moves[i].to(), cap) : HashPair{};
            XQPos cp;
            storeWork(c, cp);
            uint128 sub;
            bool atRoot = (depth == g_rootDepth);
            std::string mvName = atRoot ? moveName(*pos, side, moves[i]) : std::string();
            auto it = atRoot ? g_resumed.find(std::to_string(depth) + " " + mvName) : g_resumed.end();
            if (it != g_resumed.end())
            {
                sub = it->second;   // checkpointed: also seed the host TT for the mirror twin
                if (g_useTT && depth - 1 >= 2 && sub.hi == 0)
                    losslessStore(hostLosslessTTs[depth - 1], canon(ch), sub.lo);
            }
            else
            {
                sub = perft_cpu_recurse(&cp, side ^ 1, depth - 1, ch, gpuBuffer, bufferSize);
                if (atRoot) saveProgress(depth, mvName, sub);
            }
            count += sub;
            // progress line for long runs: every subtree just below the root
            if (atRoot && g_rootDepth >= 9)
            {
                char buf[48];
                sub.toDecimalString(buf, sizeof(buf));
                printf("  [%8.1f s] root move %2d/%d %s: %s%s\n", g_iterTimer.sinceStart(), i + 1, n,
                       mvName.c_str(), buf, it != g_resumed.end() ? " (resumed)" : "");
                fflush(stdout);
            }
        }
    }
    if (g_useTT && depth >= 2 && count.hi == 0)
        losslessStore(hostLosslessTTs[depth], canon(hash), count.lo);
    return count;
}

static void printResult(int depth, const uint128 &r, double secs)
{
    char buf[48];
    r.toDecimalString(buf, sizeof(buf));
    printf("Perft(%02d): %s, time: %.3f s", depth, buf, secs);
    if (secs > 0)
    {
        double nps = r.toDouble() / secs;
        if (nps >= 1e12) printf(", %.1f T nodes/s", nps / 1e12);
        else if (nps >= 1e9) printf(", %.1f G nodes/s", nps / 1e9);
        else printf(", %.1f M nodes/s", nps / 1e6);
    }
    printf("\n");
    fflush(stdout);
}

void perftLauncher(const XQPos *pos, int side, int depth, int launchDepth, bool divide)
{
    (void)launchDepth;
    HashPair rootHash = g_useTT ? computeHashPair(*pos, side) : HashPair{};
    g_rootDepth = depth;
    loadProgress(depth);
    Timer timer;
    timer.start();
    uint128 result;
    if (divide && depth >= 2)
    {
        XQWork w;
        loadWork(*pos, w);
        CMove moves[MAX_MOVES];
        int n = generateMovesC(w, side, moves);
        std::vector<std::pair<std::string, uint128>> lines;
        g_rootDepth = 0;   // no extra progress lines
        for (int i = 0; i < n; i++)
        {
            XQWork c = w;
            int from = slotSq(w.w, side * 16 + moves[i].slot());
            int cap = makeMoveC(c, side, moves[i]);
            HashPair ch = g_useTT ? updateHashPair(rootHash, side, moves[i].slot(), from, moves[i].to(), cap) : HashPair{};
            XQPos cp;
            storeWork(c, cp);
            uint128 sub = perft_cpu_recurse(&cp, side ^ 1, depth - 1, ch, preAllocatedBufferHost, g_preAllocatedMemorySize);
            lines.push_back({moveName(*pos, side, moves[i]), sub});
            result += sub;
        }
        std::sort(lines.begin(), lines.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
        for (auto &l : lines)
        {
            char buf[48];
            l.second.toDecimalString(buf, sizeof(buf));
            printf("%s: %s\n", l.first.c_str(), buf);
        }
    }
    else
        result = perft_cpu_recurse(pos, side, depth, rootHash, preAllocatedBufferHost, g_preAllocatedMemorySize);
    timer.stop();
    printResult(depth, result, timer.elapsed());
}

// -------------------------------------------------------------------------
// CPU-only perft (-cpu): same move generator, host lossless TTs for depth >= 2
// -------------------------------------------------------------------------
template <int side>
static uint64 perft_cpu(const XQWork &w, int depth, HashPair hash)
{
    if (depth == 1) return (uint64)countLegal<side>(w);
    if (g_useTT && hostLosslessTTs[depth].buckets)
    {
        uint64 c;
        if (losslessProbe(hostLosslessTTs[depth], canon(hash), &c)) return c;
    }
    CMove moves[MAX_MOVES];
    int n = generateMoves<side>(w, moves);
    uint64 count = 0;
    for (int i = 0; i < n; i++)
    {
        XQWork c = w;
        int from = slotSq(w.w, side * 16 + moves[i].slot());
        int cap = makeMove<side>(c, moves[i].slot(), moves[i].to());
        HashPair ch = g_useTT ? updateHashPair(hash, side, moves[i].slot(), from, moves[i].to(), cap) : HashPair{};
        count += perft_cpu<side ^ 1>(c, depth - 1, ch);
    }
    if (g_useTT && hostLosslessTTs[depth].buckets) losslessStore(hostLosslessTTs[depth], canon(hash), count);
    return count;
}

uint64 perft_cpu_dispatch(const XQPos *pos, int side, int depth)
{
    if (depth == 0) return 1;
    XQWork w;
    loadWork(*pos, w);
    HashPair h = g_useTT ? computeHashPair(*pos, side) : HashPair{};
    return side == RED ? perft_cpu<RED>(w, depth, h) : perft_cpu<BLACK>(w, depth, h);
}

void perftCPU(const XQPos *pos, int side, int depth, bool divide)
{
    Timer t;
    t.start();
    uint128 total;
    if (divide && depth >= 2)
    {
        XQWork w;
        loadWork(*pos, w);
        CMove moves[MAX_MOVES];
        int n = generateMovesC(w, side, moves);
        std::vector<std::pair<std::string, uint64>> lines;
        for (int i = 0; i < n; i++)
        {
            XQWork c = w;
            makeMoveC(c, side, moves[i]);
            XQPos cp;
            storeWork(c, cp);
            uint64 sub = perft_cpu_dispatch(&cp, side ^ 1, depth - 1);
            lines.push_back({moveName(*pos, side, moves[i]), sub});
            total += sub;
        }
        std::sort(lines.begin(), lines.end());
        for (auto &l : lines) printf("%s: %llu\n", l.first.c_str(), (unsigned long long)l.second);
    }
    else
        total = perft_cpu_dispatch(pos, side, depth);
    t.stop();
    printResult(depth, total, t.elapsed());
}

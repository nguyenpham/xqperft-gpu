// perft_kernels.cu - GPU kernels and the host-driven breadth-first perft.
//
// Structure taken from perft_gpu_2026 (Ankan Banerjee, MIT): per BFS level
//   1. make each move, count the child's legal moves (and hash + probe TT),
//   2. dedup identical positions of the level (TT mode),
//   3. prefix sum of the counts (CUB),
//   4. merge-path interval expand (child index -> parent index, load balanced),
//   5. generate the child moves (staged through shared memory),
// then a fused 2-ply leaf kernel for the last two plies, and in TT mode an
// upsweep that sums counts back to the root and stores every level in the
// device TT of its remaining depth. The chess move generator is replaced by
// the xiangqi one of xq.h; positions are 32-byte piece lists (XQPos), there is
// no GameState (no castling / en passant in xiangqi).
#define XQ_DEFINE_DEVICE_TABLES
#include <cub/cub.cuh>
#include "launcher.h"
#include "tt.h"

#define ALIGN_UP(addr, align)   (((addr) + (align) - 1) & (~((align) - 1)))
#define MEM_ALIGNMENT 32

__device__ __forceinline__ XQPos loadPos(const XQPos *p)
{
    XQPos r;
    const uint4 *q = (const uint4 *)p;
    uint4 a = q[0], b = q[1];
    r.w[0] = a.x; r.w[1] = a.y; r.w[2] = a.z; r.w[3] = a.w;
    r.w[4] = b.x; r.w[5] = b.y; r.w[6] = b.z; r.w[7] = b.w;
    return r;
}
__device__ __forceinline__ void storePos(XQPos *p, const XQWork &w)
{
    uint4 *q = (uint4 *)p;
    q[0] = make_uint4(w.w[0], w.w[1], w.w[2], w.w[3]);
    q[1] = make_uint4(w.w[4], w.w[5], w.w[6], w.w[7]);
}

__device__ __forceinline__ void warpReduce(int &x)
{
    x = __reduce_add_sync(0xFFFFFFFF, x);
}

// statistics (VERBOSE_LOGGING): [0] leaf threads, [1] leaf TT hits,
// [2] BFS positions made, [3] BFS TT hits
__device__ unsigned long long g_stats[4];
__device__ __forceinline__ void statAdd(int i, int v)
{
#if VERBOSE_LOGGING
    int s = __reduce_add_sync(__activemask(), v);
    if ((threadIdx.x & 31) == (__ffs(__activemask()) - 1)) atomicAdd(&g_stats[i], (unsigned long long)s);
#endif
}

// -------------------------------------------------------------------------
// Merge-path interval expand (unchanged from perft_gpu_2026)
// -------------------------------------------------------------------------
#define IE_VT 7
#define IE_NV (BLOCK_SIZE * IE_VT)
__global__ void merge_path_partitions(const int *inclPrefixSums, int aCount, int bCount,
                                      int numPartitions, int *partitions)
{
    int partition = blockIdx.x * blockDim.x + threadIdx.x;
    if (partition >= numPartitions) return;
    long long diag_ll = (long long)partition * IE_NV;
    long long total_ll = (long long)aCount + bCount;
    int diag = (int)(diag_ll < total_ll ? diag_ll : total_ll);
    int lo = (diag - bCount) > 0 ? (diag - bCount) : 0;
    int hi = diag < aCount ? diag : aCount;
    while (lo < hi)
    {
        int mid = (lo + hi) / 2;
        int b_idx = diag - 1 - mid;
        if (b_idx < 0 || mid < inclPrefixSums[b_idx]) lo = mid + 1;
        else hi = mid;
    }
    partitions[partition] = lo;
}
__global__ void mp_interval_expand_kernel(int *output, const int *inclPrefixSums, int aCount,
                                          int bCount, const int *partitions)
{
    __shared__ int shared[BLOCK_SIZE * (IE_VT + 1)];
    int block = blockIdx.x;
    int tid = threadIdx.x;
    int a0 = partitions[block];
    int a1 = partitions[block + 1];
    long long d0_ll = (long long)block * IE_NV;
    long long d1_ll = (long long)(block + 1) * IE_NV;
    long long total_ll = (long long)aCount + bCount;
    int diag0 = (int)(d0_ll < total_ll ? d0_ll : total_ll);
    int diag1 = (int)(d1_ll < total_ll ? d1_ll : total_ll);
    int b0 = diag0 - a0;
    int b1 = diag1 - a1;
    int aCount_cta = a1 - a0;
    int bCount_cta = b1 - b0;
    int *s_output = shared;
    int *s_prefix = shared + aCount_cta;
    for (int i = tid; i < bCount_cta; i += BLOCK_SIZE)
        s_prefix[i] = inclPrefixSums[b0 + i];
    __syncthreads();
    int merge_total = aCount_cta + bCount_cta;
    int diag_local_raw = IE_VT * tid;
    int diag_local = diag_local_raw < merge_total ? diag_local_raw : merge_total;
    int lo = (diag_local - bCount_cta) > 0 ? (diag_local - bCount_cta) : 0;
    int hi = diag_local < aCount_cta ? diag_local : aCount_cta;
    while (lo < hi)
    {
        int mid = (lo + hi) / 2;
        int b_idx = diag_local - 1 - mid;
        if (b_idx < 0 || (a0 + mid) < s_prefix[b_idx]) lo = mid + 1;
        else hi = mid;
    }
    int a_cur = lo;
    int b_cur = diag_local - a_cur;
    int b_val = (b_cur < bCount_cta) ? s_prefix[b_cur] : INT_MAX;
#pragma unroll
    for (int i = 0; i < IE_VT; i++)
    {
        bool consumeA = (a_cur < aCount_cta) && ((b_cur >= bCount_cta) || ((a0 + a_cur) < b_val));
        if (consumeA) { s_output[a_cur] = b0 + b_cur; a_cur++; }
        else if (b_cur < bCount_cta)
        {
            b_cur++;
            b_val = (b_cur < bCount_cta) ? s_prefix[b_cur] : INT_MAX;
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < IE_VT; i++)
    {
        int index = BLOCK_SIZE * i + tid;
        if (index < aCount_cta) output[a0 + index] = s_output[index];
    }
}

struct GpuBumpAllocator
{
    void *base; size_t offset, capacity, peakOffset;
    GpuBumpAllocator(void *buf, size_t cap) : base(buf), offset(0), capacity(cap), peakOffset(0) {}
    template <typename T> T *alloc(size_t count)
    {
        size_t bytes = ALIGN_UP(count * sizeof(T), MEM_ALIGNMENT);
        if (offset + bytes > capacity) return nullptr;
        T *ptr = (T *)((uint8 *)base + offset);
        offset += bytes;
        if (offset > peakOffset) peakOffset = offset;
        return ptr;
    }
};

// -------------------------------------------------------------------------
// BFS kernels
// -------------------------------------------------------------------------
// make move on parent, store child, count child's moves (TT: hash + probe)
template <int side, bool useTT>
__launch_bounds__(BLOCK_SIZE, MIN_BLOCKS_PER_MP)
__global__ void makemove_and_count_moves_kernel(const XQPos *parentBoards, const HashPair *parentHashes,
                                                const int *indices, const CMove *moves,
                                                XQPos *outPositions, HashPair *outHashes,
                                                int *moveCounts, uint64 *ttHitCounts,
                                                TTTable deviceTT, int nThreads)
{
    uint32 index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= nThreads) return;
    int parentIndex = indices[index];
    XQPos p = loadPos(&parentBoards[parentIndex]);
    XQWork w;
    loadWork(p, w);
    CMove m = moves[index];
    int from = slotSq(w.w, side * 16 + m.slot());
    int cap = makeMove<side>(w, m.slot(), m.to());
    int nMoves;
    if (useTT)
    {
        HashPair h = updateHashPair(parentHashes[parentIndex], side, m.slot(), from, m.to(), cap);
        uint64 ttCount;
        bool hit = ttProbe(deviceTT, canon(h), &ttCount);
        statAdd(2, 1);
        statAdd(3, hit ? 1 : 0);
        if (hit)
        {
            ttHitCounts[index] = ttCount;
            nMoves = 0;
        }
        else
        {
            ttHitCounts[index] = 0;
            nMoves = countLegal<side ^ 1>(w);
        }
        outHashes[index] = h;
    }
    else
        nMoves = countLegal<side ^ 1>(w);
    storePos(&outPositions[index], w);
    moveCounts[index] = nMoves;
}

// generate moves of every position (offsets from the inclusive prefix sums),
// staged in shared memory for coalesced global writes
#define SMEM_MOVES_CAPACITY (BLOCK_SIZE * 48)
template <int side>
__launch_bounds__(BLOCK_SIZE, MIN_BLOCKS_PER_MP)
__global__ void generate_moves_kernel(const XQPos *positions, CMove *generatedMovesBase,
                                      const int *inclPrefixSums, int nThreads)
{
    __shared__ CMove smemMoves[SMEM_MOVES_CAPACITY];
    uint32 index = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    int firstIndex = blockIdx.x * blockDim.x;
    int lastIndex = firstIndex + blockDim.x - 1;
    if (lastIndex >= nThreads) lastIndex = nThreads - 1;
    int blockGlobalStart = (firstIndex == 0) ? 0 : inclPrefixSums[firstIndex - 1];
    int totalBlockMoves = inclPrefixSums[lastIndex] - blockGlobalStart;
    int localOffset = 0, myMoveCount = 0;
    XQWork w;
    if (index < nThreads)
    {
        loadWork(loadPos(&positions[index]), w);
        int myGlobalStart = (index == 0) ? 0 : inclPrefixSums[index - 1];
        myMoveCount = inclPrefixSums[index] - myGlobalStart;
        localOffset = myGlobalStart - blockGlobalStart;
    }
    if (totalBlockMoves <= SMEM_MOVES_CAPACITY)
    {
        if (index < nThreads && myMoveCount > 0)
            generateMoves<side>(w, &smemMoves[localOffset]);
        __syncthreads();
        for (int i = tid; i < totalBlockMoves; i += blockDim.x)
            generatedMovesBase[blockGlobalStart + i] = smemMoves[i];
    }
    else if (index < nThreads && myMoveCount > 0)
        generateMoves<side>(w, &generatedMovesBase[blockGlobalStart + localOffset]);
}

// count of the two last plies below w (w = position with `childSide` to move)
template <int childSide>
__device__ __forceinline__ int fusedCountChildren(const XQWork &w)
{
#if USE_NULL_LEAF
    return perft2Null<childSide>(w);
#endif
    CMove childMoves[MAX_MOVES];
    int n = generateMoves<childSide>(w, childMoves);
    __builtin_assume(n >= 0 && n <= MAX_MOVES);
    int total = 0;
    for (int i = 0; i < n; i++)
    {
        XQWork c = w;
        makeMove<childSide>(c, childMoves[i].slot(), childMoves[i].to());
        total += countLegal<childSide ^ 1>(c);
    }
    return total;
}

// Fused 2-level leaf: each thread makes its move (remaining depth 3 -> 2),
// then counts perft(2) of the child: generate, make each, count.
template <int side, bool useTT>
__launch_bounds__(BLOCK_SIZE, MIN_BLOCKS_PER_MP)
__global__ void fused_2level_leaf_kernel(const XQPos *__restrict__ positions,
                                         const HashPair *__restrict__ hashes,
                                         const int *__restrict__ indices,
                                         const CMove *__restrict__ moves,
                                         uint64 *__restrict__ globalPerftCounter,
                                         uint64 *__restrict__ perThreadCounts,
                                         TTTable leafTT, int nThreads)
{
    uint32 index = blockIdx.x * blockDim.x + threadIdx.x;
    int totalCount = 0;
    if (index < nThreads)
    {
        uint32 boardIndex = indices[index];
        XQWork w;
        loadWork(loadPos(&positions[boardIndex]), w);
        CMove m = moves[index];
        if (useTT)
        {
            int from = slotSq(w.w, side * 16 + m.slot());
            int cap = makeMove<side>(w, m.slot(), m.to());
            Hash128 h = canon(updateHashPair(hashes[boardIndex], side, m.slot(), from, m.to(), cap));
            uint64 ttCount;
            bool hit = HASH_IN_LEAF_KERNEL && ttProbe(leafTT, h, &ttCount);
            statAdd(0, 1);
            statAdd(1, hit ? 1 : 0);
            if (hit)
                totalCount = (int)ttCount;
            else
            {
                totalCount = fusedCountChildren<side ^ 1>(w);
                if (HASH_IN_LEAF_KERNEL) ttStore(leafTT, h, (uint64)totalCount);
            }
            if (perThreadCounts) perThreadCounts[index] = (uint64)totalCount;
        }
        else
        {
            makeMove<side>(w, m.slot(), m.to());
            totalCount = fusedCountChildren<side ^ 1>(w);
        }
    }
    if (useTT && perThreadCounts) return;   // launch-uniform
    warpReduce(totalCount);
    if ((threadIdx.x & 31) == 0) atomicAdd(globalPerftCounter, (uint64)totalCount);
}

// leaf for shallow calls (depth 2-3): make move, count
template <int side, bool useTT>
__launch_bounds__(BLOCK_SIZE, MIN_BLOCKS_PER_MP)
__global__ void makeMove_and_perft_leaf_kernel(const XQPos *positions, const int *indices,
                                               const CMove *moves, uint64 *globalPerftCounter,
                                               uint64 *perThreadCounts, int nThreads)
{
    uint32 index = blockIdx.x * blockDim.x + threadIdx.x;
    int nMoves = 0;
    if (index < nThreads)
    {
        XQWork w;
        loadWork(loadPos(&positions[indices[index]]), w);
        CMove m = moves[index];
        makeMove<side>(w, m.slot(), m.to());
        nMoves = countLegal<side ^ 1>(w);
        if (useTT && perThreadCounts) perThreadCounts[index] = (uint64)nMoves;
    }
    if (useTT && perThreadCounts) return;
    warpReduce(nMoves);
    if ((threadIdx.x & 31) == 0) atomicAdd(globalPerftCounter, (uint64)nMoves);
}

// -------------------------------------------------------------------------
// BFS-level dedup + upsweep (unchanged from perft_gpu_2026)
// -------------------------------------------------------------------------
struct DedupEntry
{
    uint64 hashHi;
    uint64 index1;   // [63:32] generation, [31:0] 1-based position index
};
__global__ void write_dedup_table(const HashPair *hashes, DedupEntry *dedupTable, uint64 dedupMask, int n, uint32 generation)
{
    uint32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    Hash128 h = canon(hashes[idx]);
    DedupEntry *ptr = &dedupTable[h.lo & dedupMask];
    uint64 hi = h.hi;
    uint64 idx1 = ((uint64)generation << 32) | (uint64)(idx + 1);
    asm volatile("st.global.v2.u64 [%0], {%1,%2};" ::"l"(ptr), "l"(hi), "l"(idx1));
}
__global__ void check_duplicates(const HashPair *hashes, DedupEntry *dedupTable, uint64 dedupMask,
                                 int *moveCounts, uint64 *ttHitCounts, int *redirects, int n, uint32 generation)
{
    uint32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    Hash128 h = canon(hashes[idx]);
    uint64 storedHi, storedIdx1;
    const DedupEntry *ptr = &dedupTable[h.lo & dedupMask];
    asm volatile("ld.global.v2.u64 {%0,%1}, [%2];" : "=l"(storedHi), "=l"(storedIdx1) : "l"(ptr));
    if ((storedIdx1 >> 32) == generation)
    {
        uint32 origIdx = (uint32)(storedIdx1 & 0xFFFFFFFF) - 1;
        if (storedHi == h.hi && origIdx != idx)
        {
            moveCounts[idx] = 0;
            if (ttHitCounts) ttHitCounts[idx] = 0;
            redirects[idx] = (int)origIdx;
            return;
        }
    }
    redirects[idx] = -1;
}
__global__ void apply_redirects(uint64 *positionCounts, const int *redirects, int n)
{
    uint32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    int redir = redirects[idx];
    if (redir >= 0) positionCounts[idx] = positionCounts[redir];
}
__global__ void reduce_by_parent(const uint64 *childCounts, const int *childToParent,
                                 uint64 *parentCounts, int numChildren)
{
    uint32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numChildren) return;
    uint64 c = childCounts[idx];
    if (c > 0) atomicAdd(&parentCounts[childToParent[idx]], c);
}
__global__ void add_tt_hits_and_store(uint64 *positionCounts, const uint64 *ttHitCounts,
                                      const HashPair *posHashes, TTTable tt,
                                      const int *redirects, int numPositions)
{
    uint32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPositions) return;
    uint64 total = positionCounts[idx] + ttHitCounts[idx];
    positionCounts[idx] = total;
    if (!redirects || redirects[idx] < 0) ttStore(tt, canon(posHashes[idx]), total);
}
__global__ void reduce_sum_uint64(const uint64 *values, uint64 *globalSum, int n)
{
    uint32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint64 val = (idx < n) ? values[idx] : 0;
    for (int mask = 16; mask > 0; mask >>= 1) val += __shfl_xor_sync(0xFFFFFFFF, val, mask);
    if ((threadIdx.x & 31) == 0) atomicAdd(globalSum, val);
}

struct BFSLevelSave
{
    int *indicesToParent;
    HashPair *hashes;
    uint64 *ttHitCounts;
    int *redirects;
    int count;
    int remainingDepth;
};

static uint32 dedupGeneration = 1;
// debug switches (main.cpp: -nodedup, -noleaftt, -nobfstt)
bool g_dbgNoDedup = false, g_dbgNoLeafTT = false, g_dbgNoBfsTT = false;
size_t g_lastBfsPeakMemory = 0;
bool g_lastBfsOom = false;
int g_lastLeafCount = 0;
double g_leafKernelSeconds = 0;     // VERBOSE: time spent in the leaf kernels
static cudaEvent_t g_ev0, g_ev1;
static bool g_evInit = false;

// colour-dispatching launch helpers
#define LAUNCH2(kernel, useTT, side, grid, ...) \
    do { if (side == RED) kernel<RED, useTT><<<grid, BLOCK_SIZE>>>(__VA_ARGS__); \
         else kernel<BLACK, useTT><<<grid, BLOCK_SIZE>>>(__VA_ARGS__); } while (0)

uint64 perft_gpu_host_bfs(const XQPos *pos, int rootSide, int depth, void *gpuBuffer, size_t bufferSize)
{
    g_lastBfsOom = false;
    XQWork rw;
    loadWork(*pos, rw);
    if (depth <= 0) return 1;
    if (depth == 1) return countLegalC(rw, rootSide);

    GpuBumpAllocator alloc(gpuBuffer, bufferSize);
#define BFS_OOM() do { cudaDeviceSynchronize(); g_lastBfsOom = true; g_lastBfsPeakMemory = alloc.peakOffset; return 0; } while (0)

    void *d_cubTemp = nullptr;
    size_t cubTempBytes = 0;
    cub::DeviceScan::InclusiveSum(d_cubTemp, cubTempBytes, (int *)nullptr, (int *)nullptr, 512 * 1024 * 1024);
    d_cubTemp = alloc.alloc<uint8>(cubTempBytes);

    XQPos *d_rootPos = alloc.alloc<XQPos>(1);
    cudaMemcpy(d_rootPos, pos, sizeof(XQPos), cudaMemcpyHostToDevice);
    HashPair *d_rootHash = nullptr;
    if (g_useTT)
    {
        HashPair rootHash = computeHashPair(*pos, rootSide);
        d_rootHash = alloc.alloc<HashPair>(1);
        cudaMemcpy(d_rootHash, &rootHash, sizeof(HashPair), cudaMemcpyHostToDevice);
    }
    CMove rootMoves[MAX_MOVES];
    int rootMoveCount = generateMovesC(rw, rootSide, rootMoves);
    if (rootMoveCount == 0) return 0;
    CMove *d_moves = alloc.alloc<CMove>(rootMoveCount);
    cudaMemcpy(d_moves, rootMoves, sizeof(CMove) * rootMoveCount, cudaMemcpyHostToDevice);
    int *d_indices = alloc.alloc<int>(rootMoveCount);
    cudaMemset(d_indices, 0, sizeof(int) * rootMoveCount);
    uint64 *d_perftCounter = alloc.alloc<uint64>(1);
    cudaMemset(d_perftCounter, 0, sizeof(uint64));

    XQPos *d_prevBoards = d_rootPos;
    HashPair *d_prevHashes = d_rootHash;
    int currentCount = rootMoveCount;
    bool use2LevelLeaf = depth >= 3;
    int bfsMinLevel = use2LevelLeaf ? 3 : 2;
    int levelSide = rootSide;
    const int MAX_BFS_LEVELS = 24;
    BFSLevelSave levelSaves[MAX_BFS_LEVELS];
    int numLevels = 0;

    for (int level = depth - 1; level >= bfsMinLevel; level--)
    {
        int remainingDepth = level;
        XQPos *d_curBoards = alloc.alloc<XQPos>(currentCount);
        HashPair *d_curHashes = g_useTT ? alloc.alloc<HashPair>(currentCount) : nullptr;
        int *d_moveCounts = alloc.alloc<int>(currentCount);
        uint64 *d_ttHitCounts = g_useTT ? alloc.alloc<uint64>(currentCount) : nullptr;
        if (!d_curBoards || !d_moveCounts || (g_useTT && (!d_curHashes || !d_ttHitCounts))) BFS_OOM();

        int nBlocks = (currentCount - 1) / BLOCK_SIZE + 1;
        TTTable curTT = {nullptr, 0};
        if (g_useTT && !g_dbgNoBfsTT && remainingDepth >= 3 && remainingDepth < MAX_TT_DEPTH) curTT = deviceTTs[remainingDepth];
        if (g_useTT)
            LAUNCH2(makemove_and_count_moves_kernel, true, levelSide, nBlocks,
                    d_prevBoards, d_prevHashes, d_indices, d_moves, d_curBoards, d_curHashes,
                    d_moveCounts, d_ttHitCounts, curTT, currentCount);
        else
            LAUNCH2(makemove_and_count_moves_kernel, false, levelSide, nBlocks,
                    d_prevBoards, nullptr, d_indices, d_moves, d_curBoards, nullptr,
                    d_moveCounts, nullptr, curTT, currentCount);

        int *d_redirects = nullptr;
        if (g_useTT && !g_dbgNoDedup && currentCount > 1)
        {
            uint64 dedupSize = 1;
            while (dedupSize < (uint64)currentCount * 2) dedupSize <<= 1;
            DedupEntry *d_dedupTable = alloc.alloc<DedupEntry>(dedupSize);
            d_redirects = alloc.alloc<int>(currentCount);
            if (d_dedupTable && d_redirects)
            {
                uint64 dedupMask = dedupSize - 1;
                write_dedup_table<<<nBlocks, BLOCK_SIZE>>>(d_curHashes, d_dedupTable, dedupMask, currentCount, dedupGeneration);
                check_duplicates<<<nBlocks, BLOCK_SIZE>>>(d_curHashes, d_dedupTable, dedupMask,
                                                          d_moveCounts, d_ttHitCounts, d_redirects, currentCount, dedupGeneration);
                dedupGeneration++;
            }
            else
                d_redirects = nullptr;
        }
        if (g_useTT)
        {
            if (numLevels >= MAX_BFS_LEVELS) BFS_OOM();
            levelSaves[numLevels++] = {d_indices, d_curHashes, d_ttHitCounts, d_redirects, currentCount, remainingDepth};
        }
        levelSide ^= 1;

        cub::DeviceScan::InclusiveSum(d_cubTemp, cubTempBytes, d_moveCounts, d_moveCounts, currentCount);
        int nextLevelCount = 0;
        cudaMemcpy(&nextLevelCount, d_moveCounts + currentCount - 1, sizeof(int), cudaMemcpyDeviceToHost);
        if (nextLevelCount < 0) BFS_OOM();     // int overflow guard (> 2^31 children)
        if (nextLevelCount == 0) { currentCount = 0; break; }

        int *d_newIndices = alloc.alloc<int>(nextLevelCount);
        CMove *d_newMoves = alloc.alloc<CMove>(nextLevelCount);
        if (!d_newIndices || !d_newMoves) BFS_OOM();
        int mergeItems = nextLevelCount + currentCount;
        int numExpandCTAs = (mergeItems + IE_NV - 1) / IE_NV;
        int numPartitions = numExpandCTAs + 1;
        int *d_partitions = alloc.alloc<int>(numPartitions);
        if (!d_partitions) BFS_OOM();
        merge_path_partitions<<<(numPartitions + 127) / 128, 128>>>(d_moveCounts, nextLevelCount, currentCount,
                                                                     numPartitions, d_partitions);
        mp_interval_expand_kernel<<<numExpandCTAs, BLOCK_SIZE>>>(d_newIndices, d_moveCounts,
                                                                 nextLevelCount, currentCount, d_partitions);
        if (levelSide == RED)
            generate_moves_kernel<RED><<<nBlocks, BLOCK_SIZE>>>(d_curBoards, d_newMoves, d_moveCounts, currentCount);
        else
            generate_moves_kernel<BLACK><<<nBlocks, BLOCK_SIZE>>>(d_curBoards, d_newMoves, d_moveCounts, currentCount);

        d_prevBoards = d_curBoards;
        d_prevHashes = d_curHashes;
        d_indices = d_newIndices;
        d_moves = d_newMoves;
        currentCount = nextLevelCount;
    }
    g_lastLeafCount = currentCount;

    uint64 *d_leafCounts = nullptr;
    // TT mode: the upsweep must run even when the last level is empty
    // (every position of a level was a TT hit or a duplicate): the result is
    // then the sum of the TT hits, not the (zero) leaf counter.
    if (g_useTT && numLevels > 0)
    {
        d_leafCounts = alloc.alloc<uint64>(currentCount > 0 ? currentCount : 1);
        if (!d_leafCounts) BFS_OOM();
    }
    int leafRemDepth = bfsMinLevel - 1;
    TTTable leafTT = {nullptr, 0};
    if (g_useTT && !g_dbgNoLeafTT && HASH_IN_LEAF_KERNEL && use2LevelLeaf && leafRemDepth >= 2 && leafRemDepth < MAX_TT_DEPTH)
        leafTT = deviceTTs[leafRemDepth];

#if VERBOSE_LOGGING
    if (!g_evInit) { cudaEventCreate(&g_ev0); cudaEventCreate(&g_ev1); g_evInit = true; }
    cudaEventRecord(g_ev0);
#endif
    if (currentCount > 0)
    {
        int nBlocks = (currentCount - 1) / BLOCK_SIZE + 1;
        if (use2LevelLeaf)
        {
            if (g_useTT)
                LAUNCH2(fused_2level_leaf_kernel, true, levelSide, nBlocks,
                        d_prevBoards, d_prevHashes, d_indices, d_moves, d_perftCounter, d_leafCounts, leafTT, currentCount);
            else
                LAUNCH2(fused_2level_leaf_kernel, false, levelSide, nBlocks,
                        d_prevBoards, nullptr, d_indices, d_moves, d_perftCounter, nullptr, leafTT, currentCount);
        }
        else
        {
            if (g_useTT)
                LAUNCH2(makeMove_and_perft_leaf_kernel, true, levelSide, nBlocks,
                        d_prevBoards, d_indices, d_moves, d_perftCounter, d_leafCounts, currentCount);
            else
                LAUNCH2(makeMove_and_perft_leaf_kernel, false, levelSide, nBlocks,
                        d_prevBoards, d_indices, d_moves, d_perftCounter, nullptr, currentCount);
        }
    }
#if VERBOSE_LOGGING
    cudaEventRecord(g_ev1);
#endif
    cudaError_t kerr = cudaDeviceSynchronize();
#if VERBOSE_LOGGING
    {
        float ms = 0;
        cudaEventElapsedTime(&ms, g_ev0, g_ev1);
        g_leafKernelSeconds += ms / 1000.0;
    }
#endif
    if (kerr != cudaSuccess)
    {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(kerr));
        exit(2);
    }

    uint64 result = 0;
    if (g_useTT && numLevels > 0 && d_leafCounts)
    {
        uint64 *currentChildCounts = d_leafCounts;
        int currentChildCount = currentCount;
        int *currentChildIndices = d_indices;
        for (int lvl = numLevels - 1; lvl >= 0; lvl--)
        {
            int parentCount = levelSaves[lvl].count;
            uint64 *d_parentCounts = alloc.alloc<uint64>(parentCount);
            if (!d_parentCounts) BFS_OOM();
            cudaMemset(d_parentCounts, 0, parentCount * sizeof(uint64));
            int nBlk = (currentChildCount - 1) / BLOCK_SIZE + 1;
            if (currentChildCount > 0)
                reduce_by_parent<<<nBlk, BLOCK_SIZE>>>(currentChildCounts, currentChildIndices, d_parentCounts, currentChildCount);
            int rd = levelSaves[lvl].remainingDepth;
            nBlk = (parentCount - 1) / BLOCK_SIZE + 1;
            TTTable upTT = {nullptr, 0};
            if (!g_dbgNoBfsTT && rd >= 3 && rd < MAX_TT_DEPTH) upTT = deviceTTs[rd];
            add_tt_hits_and_store<<<nBlk, BLOCK_SIZE>>>(d_parentCounts, levelSaves[lvl].ttHitCounts,
                                                        levelSaves[lvl].hashes, upTT,
                                                        levelSaves[lvl].redirects, parentCount);
            if (levelSaves[lvl].redirects)
                apply_redirects<<<nBlk, BLOCK_SIZE>>>(d_parentCounts, levelSaves[lvl].redirects, parentCount);
            currentChildCounts = d_parentCounts;
            currentChildCount = parentCount;
            currentChildIndices = levelSaves[lvl].indicesToParent;
        }
        cudaMemset(d_perftCounter, 0, sizeof(uint64));
        int nBlk = (currentChildCount - 1) / BLOCK_SIZE + 1;
        reduce_sum_uint64<<<nBlk, BLOCK_SIZE>>>(currentChildCounts, d_perftCounter, currentChildCount);
        cudaMemcpy(&result, d_perftCounter, sizeof(uint64), cudaMemcpyDeviceToHost);
    }
    else
        cudaMemcpy(&result, d_perftCounter, sizeof(uint64), cudaMemcpyDeviceToHost);
    g_lastBfsPeakMemory = alloc.peakOffset;
    return result;
#undef BFS_OOM
}

// -------------------------------------------------------------------------
// Tables to the device (must be in this translation unit: g_tables, g_zob)
// -------------------------------------------------------------------------
void initMoveGen()
{
    initTables();
    initZobrist();
    cudaError_t e1 = cudaMemcpyToSymbol(g_tables, &h_tables, sizeof(XQTables));
    cudaError_t e2 = cudaMemcpyToSymbol(g_zob, h_zob, sizeof(h_zob));
    if (e1 != cudaSuccess || e2 != cudaSuccess)
    {
        fprintf(stderr, "copying tables to the GPU failed: %s / %s\n", cudaGetErrorString(e1), cudaGetErrorString(e2));
        exit(1);
    }
}

void readGpuStats(unsigned long long out[4], bool reset)
{
    cudaMemcpyFromSymbol(out, g_stats, sizeof(unsigned long long) * 4);
    if (reset)
    {
        unsigned long long z[4] = {0, 0, 0, 0};
        cudaMemcpyToSymbol(g_stats, z, sizeof(z));
    }
}

// host-only init for -cpu mode (no GPU needed)
void initMoveGenHost()
{
    initTables();
    initZobrist();
}

#pragma once
// launcher.h - GPU init, GPU BFS perft, CPU recursion, TT management.
#include "xq.h"
#include "switches.h"
#include "zobrist.h"
#include "uint128.h"

extern void *preAllocatedBufferHost;     // GPU BFS arena
extern uint64 g_preAllocatedMemorySize;
extern bool g_useTT;                     // -nott turns it off
extern int g_deviceTTBudgetMB;           // -dtt
extern int g_hostTTBudgetMB;             // -htt
extern int g_bfsBudgetMB;                // -bfs
extern double g_leafTTFraction;          // -leaftt

void initGPU(int gpu);
void initMoveGen();                      // host tables + Zobrist + copies to the GPU

// one GPU breadth-first perft of `depth` plies below pos (side to move = side)
uint64 perft_gpu_host_bfs(const XQPos *pos, int side, int depth, void *gpuBuffer, size_t bufferSize);
extern bool g_lastBfsOom;
extern size_t g_lastBfsPeakMemory;
extern int g_lastLeafCount;

// launch depth estimate
int estimateLaunchDepth(const XQPos *pos, int side, float *outBranchingFactor);

// top-level drivers
void perftLauncher(const XQPos *pos, int side, int depth, int launchDepth, bool divide);
void perftCPU(const XQPos *pos, int side, int depth, bool divide);
uint64 perft_cpu_dispatch(const XQPos *pos, int side, int depth);

void initTT(int launchDepth, int maxDepth, float branchingFactor);
void freeTT();
void printTTStats();
void resetCallStats();
uint64 getOomFallbackCount();
int getEffectiveLD();
void setEffectiveLD(int ld);

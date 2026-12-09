// main.cpp - command line of xqperft-gpu.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include "launcher.h"
#include "utils.h"
#include "tt.h"

void initMoveGenHost();
extern bool g_dbgNoDedup, g_dbgNoLeafTT, g_dbgNoBfsTT;

#ifdef JIEQI
// every man but the generals covered, full bags
static const char *START_FEN = "xxxxkxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXKXXXX w - - 0 1";
#else
static const char *START_FEN = "rheakaehr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RHEAKAEHR w - - 0 1";
#endif

static void usage()
{
    printf(
        "Usage: xqperft_gpu [<fen>|startpos] <depth> [options]\n"
        "  -from <d>     first depth to compute (default 1; depths from..depth are printed)\n"
        "  -progress <f> checkpoint file: every finished root move and every finished reply to a root move\n"
        "                (plies 1 and 2, see -ckply) is appended, and read back on restart\n"
        "  -ckply <n>    checkpoint plies (default 2: about 2,000 units in the start position)\n"
        "  -stop <f>     if this file exists the run exits cleanly at the next checkpoint (resume later)\n"
        "  -tree <k>     count every unique position at ply k once (exact board, mirrors merged) and\n"
        "                multiply by its paths; -progress then checkpoints per unique position\n"
        "  -seed <n>     other Zobrist keys (default 0 = the original ones): verify a result with another hash\n"
        "  -divide       print the count of every root move at the last depth\n"
        "  -nott         no transposition tables (raw move generation speed)\n"
        "  -dtt <MB>     device TT budget (default: 95%% of the free VRAM after the BFS buffer)\n"
        "  -htt <MB>     host TT budget (default: half of the free RAM)\n"
        "  -bfs <MB>     GPU BFS buffer (default: 30%% of VRAM with TT, 90%% without)\n"
        "  -leaftt <f>   share of the device TT budget for the leaf table TT[2] (default 0.40)\n"
        "  -ld <n>       launch depth: GPU BFS for subtrees of n plies (default: auto)\n"
        "  -cpu          CPU only (no GPU)\n");
}

extern std::string g_progressFile, g_stopFile, g_progressFen;
extern int g_ckptPlies, g_treePlies;

int main(int argc, char **argv)
{
    bool cpuMode = false, divide = false;
    int ldOverride = 0, fromDepth = 1;
    std::string fen = START_FEN;
    int maxDepth = -1;
    int positional = 0;
    for (int i = 1; i < argc; i++)
    {
        std::string a = argv[i];
        auto next = [&](void) -> const char * {
            if (i + 1 >= argc) { usage(); exit(1); }
            return argv[++i];
        };
        if (a == "-cpu") cpuMode = true;
        else if (a == "-nott") g_useTT = false;
        else if (a == "-divide") divide = true;
        else if (a == "-ld") ldOverride = atoi(next());
        else if (a == "-from") fromDepth = atoi(next());
        else if (a == "-progress") g_progressFile = next();
        else if (a == "-stop") g_stopFile = next();
        else if (a == "-ckply") g_ckptPlies = atoi(next());
        else if (a == "-tree") g_treePlies = atoi(next());
        else if (a == "-seed") g_zobristSeed = strtoull(next(), nullptr, 0);
        else if (a == "-dtt") g_deviceTTBudgetMB = atoi(next());
        else if (a == "-htt") g_hostTTBudgetMB = atoi(next());
        else if (a == "-bfs") g_bfsBudgetMB = atoi(next());
        else if (a == "-leaftt") g_leafTTFraction = atof(next());
        else if (a == "-nodedup") g_dbgNoDedup = true;
        else if (a == "-noleaftt") g_dbgNoLeafTT = true;
        else if (a == "-nobfstt") g_dbgNoBfsTT = true;
        else if (a == "-h" || a == "--help") { usage(); return 0; }
        else if (positional == 0 && a != "startpos" && a.find('/') != std::string::npos) { fen = a; positional++; }
        else if (positional == 0 && a == "startpos") positional++;
        else { maxDepth = atoi(a.c_str()); positional = 2; }
    }
    if (maxDepth < 1) { usage(); return 1; }

    XQPos pos;
    int side;
    std::string err;
    if (!readFEN(fen.c_str(), &pos, &side, &err)) { fprintf(stderr, "FEN error: %s\n", err.c_str()); return 1; }
    printf("xqperft-gpu (%s)  FEN: %s\n", GAME_NAME, fen.c_str());
    g_progressFen = fen;
    if (g_zobristSeed) printf("Zobrist seed %llu (not the default keys)\n", (unsigned long long)g_zobristSeed);
    printBoard(pos, side);

    if (cpuMode)
    {
        initMoveGenHost();
        printf("CPU mode, TT %s\n", g_useTT ? "on" : "off");
        initTT(2, maxDepth, 40.0f);
        for (int d = fromDepth; d <= maxDepth; d++)
            perftCPU(&pos, side, d, divide && d == maxDepth);
        freeTT();
        return 0;
    }

    int nGPU = 0;
    cudaGetDeviceCount(&nGPU);
    if (nGPU == 0) { printf("No CUDA GPU found\n"); return 1; }
    initGPU(0);
    initMoveGen();

    float bf = 40.0f;
    int ld = estimateLaunchDepth(&pos, side, &bf);
    if (ldOverride > 0) ld = ldOverride;
    if (ld > maxDepth) ld = maxDepth;
    if (ld < 2) ld = 2;
    printf("Branching factor %.1f, launch depth %d, TT %s\n", bf, ld, g_useTT ? "on" : "off");
    initTT(ld, maxDepth, bf);

    int currentLD = ld;
    for (int d = fromDepth; d <= maxDepth; d++)
    {
        resetCallStats();
        setEffectiveLD(currentLD < d ? currentLD : d);
        perftLauncher(&pos, side, d, currentLD, divide && d == maxDepth);
        printTTStats();
        if (getOomFallbackCount() > 0 && getEffectiveLD() < currentLD && d >= currentLD)
        {
            printf("  >> launch depth lowered: %d -> %d\n", currentLD, getEffectiveLD());
            currentLD = getEffectiveLD();
        }
    }
    freeTT();
    cudaFree(preAllocatedBufferHost);
    cudaDeviceReset();
    return 0;
}

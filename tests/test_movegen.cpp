// test_movegen.cpp - CPU check of xq.h against the CPW xiangqi perft results.
// Build: g++ -O2 -std=c++17 -I.. test_movegen.cpp ../tables.cpp ../util.cpp -o test_movegen
#include "../utils.h"
#include <stdio.h>
#include <stdlib.h>

static bool g_null = false;
template <int side>
static uint64 perft(const XQWork &w, int depth)
{
    if (depth == 2 && g_null) return (uint64)perft2Null<side>(w);
    if (depth == 1) {
        int n = countLegal<side>(w);
        CMove ml[MAX_MOVES];
        int m = generateMoves<side>(w, ml);
        if (n != m) { printf("count %d != gen %d\n", n, m); exit(1); }
        return n;
    }
    CMove ml[MAX_MOVES];
    int n = generateMoves<side>(w, ml);
    uint64 t = 0;
    for (int i = 0; i < n; i++) {
        XQWork c = w;
        makeMove<side>(c, ml[i].slot(), ml[i].to());
        if (inCheck<side>(c)) { printf("illegal move generated\n"); exit(1); }
        t += perft<side ^ 1>(c, depth - 1);
    }
    return t;
}

struct T { const char *fen; uint64 n[6]; };
static const T tests[] = {
 {"rheakaehr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RHEAKAEHR w - - 0 1", {44,1920,79666,3290240,133312995,5392831844ULL}},
 {"r1ea1a3/4kh3/2h1e4/pHp1p1p1p/4c4/6P2/P1P2R2P/1CcC5/9/2EAKAE2 w - - 0 1", {38,1128,43929,1339047,53112976,1663640378ULL}},
 {"1ceak4/9/h2a5/2p1p3p/5cp2/2h2H3/6PCP/3AE4/2C6/3A1K1H1 w - - 0 1", {7,281,8620,326201,10369923,380156340ULL}},
 {"5a3/3k5/3aR4/9/5r3/5h3/9/3A1A3/5K3/2EC2E2 w - - 0 1", {25,424,9850,202884,4739553,100055401ULL}},
 {"CRH1k1e2/3ca4/4ea3/9/2hr5/9/9/4E4/4A4/4KA3 w - - 0 1", {28,516,14808,395483,11842230,367168327ULL}},
 {"R1H1k1e2/9/3aea3/9/2hr5/2E6/9/4E4/4A4/4KA3 w - - 0 1", {21,364,7626,162837,3500505,81195154ULL}},
 {"C1hHk4/9/9/9/9/9/h1pp5/E3C4/9/3A1K3 w - - 0 1", {28,222,6241,64971,1914306,23496493ULL}},
 {"4ka3/4a4/9/9/4H4/p8/9/4C3c/7h1/2EK5 w - - 0 1", {23,345,8124,149272,3513104,71287903ULL}},
 {"2e1ka3/9/e3H4/4h4/9/9/9/4C4/2p6/2EK5 w - - 0 1", {21,195,3883,48060,933096,12250386ULL}},
 {"1C2ka3/9/C1Hae1h2/p3p3p/6p2/9/P3P3P/3AE4/3p2c2/c1EAK4 w - - 0 1", {30,830,22787,649866,17920736,517687990ULL}},
 {"ChH1k1e2/c3a4/4ea3/9/2hr5/9/9/4C4/4A4/4KA3 w - - 0 1", {19,583,11714,376467,8148177,270587571ULL}},
};

int main(int argc, char **argv)
{
    int maxD = argc > 1 ? atoi(argv[1]) : 5;
    g_null = argc > 2 && argv[2][0] == 'n';
    initTables();
    int bad = 0;
    for (auto &t : tests) {
        XQPos p; int side; std::string err;
        if (!readFEN(t.fen, &p, &side, &err)) { printf("FEN error %s\n", err.c_str()); return 1; }
        XQWork w; loadWork(p, w);
        for (int d = 1; d <= maxD; d++) {
            uint64 n = side == RED ? perft<RED>(w, d) : perft<BLACK>(w, d);
            bool ok = n == t.n[d - 1];
            if (!ok) bad++;
            printf("%s d%d %llu %s\n", t.fen, d, n, ok ? "ok" : "WRONG");
        }
    }
    printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
    return bad != 0;
}

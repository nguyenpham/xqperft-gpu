// test_jieqi.cpp - CPU checks of the jieqi move generator (jq.h).
//
//  1. perft of the jieqi start position against MinhTri / BanksiaBK (MinhTri docs/30 §5):
//     259, 66,462, 13,862,869, 2,873,631,606 (depths 1-4);
//  2. random games: at every position, the fast generator (analyzeKing shortcuts, popcount
//     counting) against a brute-force one written here from the rules on a 90-square array
//     (pseudo moves of every man, make the move, scan every enemy man for an attack on the
//     general), and the incrementally updated hash pair against one computed from scratch.
//
// Build (MSVC, from build-tests.cmd or by hand):
//   cl /O2 /EHsc /std:c++17 /DJIEQI /I.. test_jieqi.cpp ..\tables.cpp ..\util.cpp ..\zobrist.cpp
// Run: test_jieqi [perft depth, default 3] [random games, default 2000]
#include "../utils.h"
#include "../zobrist.h"
#include <stdio.h>
#include <stdlib.h>
#include <vector>

// ---------------------------------------------------------------- brute force
struct Man { int side, type; bool covered; };
struct Board
{
    int sq[90];          // -1 empty, else index into men
    Man men[32];
    int side;
};

static void toBoard(const XQPos &p, int side, Board &b)
{
    for (int i = 0; i < 90; i++) b.sq[i] = -1;
    for (int i = 0; i < 32; i++)
    {
        int s = slotSq(p.w, i);
        int code = slotCode(p.ty[i >> 4], i & 15);
        b.men[i].side = i >> 4;
        b.men[i].covered = code == COVERED && (i & 15) != 0;
        b.men[i].type = (i & 15) == 0 ? KING : (code == COVERED ? h_tables.fakeType[s == SQ_NONE ? 0 : s] : code);
        if (s != SQ_NONE) b.sq[s] = i;
    }
    b.side = side;
}

static bool on(int r, int c) { return r >= 0 && r < 10 && c >= 0 && c < 9; }
static bool palace(int side, int r, int c) { return c >= 3 && c <= 5 && (side == RED ? r <= 2 : r >= 7); }

// pseudo moves of the man on s (targets not holding an own man)
static void pseudo(const Board &b, int s, std::vector<int> &to)
{
    const Man &m = b.men[b.sq[s]];
    int r = s / 9, c = s % 9;
    auto add = [&](int rr, int cc) {
        if (!on(rr, cc)) return;
        int q = rr * 9 + cc;
        if (b.sq[q] >= 0 && b.men[b.sq[q]].side == m.side) return;
        to.push_back(q);
    };
    auto empty = [&](int rr, int cc) { return on(rr, cc) && b.sq[rr * 9 + cc] < 0; };
    const int D4[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    const int X4[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    switch (m.type)
    {
    case KING:
        for (auto &d : D4) if (palace(m.side, r + d[0], c + d[1])) add(r + d[0], c + d[1]);
        break;
    case ADVISOR:
        for (auto &d : X4)
            if (!m.covered || palace(m.side, r + d[0], c + d[1])) add(r + d[0], c + d[1]);
        break;
    case ELEPHANT:
        for (auto &d : X4) if (empty(r + d[0], c + d[1])) add(r + 2 * d[0], c + 2 * d[1]);
        break;
    case HORSE:
        for (auto &d : D4)
        {
            if (!empty(r + d[0], c + d[1])) continue;
            if (d[0]) { add(r + 2 * d[0], c + 1); add(r + 2 * d[0], c - 1); }
            else      { add(r + 1, c + 2 * d[1]); add(r - 1, c + 2 * d[1]); }
        }
        break;
    case ROOK:
        for (auto &d : D4)
            for (int rr = r + d[0], cc = c + d[1]; on(rr, cc); rr += d[0], cc += d[1])
            {
                add(rr, cc);
                if (b.sq[rr * 9 + cc] >= 0) break;
            }
        break;
    case CANNON:
        for (auto &d : D4)
        {
            int rr = r + d[0], cc = c + d[1];
            for (; on(rr, cc) && b.sq[rr * 9 + cc] < 0; rr += d[0], cc += d[1]) add(rr, cc);
            for (rr += d[0], cc += d[1]; on(rr, cc); rr += d[0], cc += d[1])
                if (b.sq[rr * 9 + cc] >= 0) { add(rr, cc); break; }
        }
        break;
    default:   // pawn
    {
        int f = m.side == RED ? 1 : -1;
        add(r + f, c);
        bool crossed = m.side == RED ? r >= 5 : r <= 4;
        if (crossed) { add(r, c - 1); add(r, c + 1); }
    }
    }
}

// does `side`'s general stand attacked (including facing generals)?
static bool attacked(const Board &b, int side)
{
    int k = -1;
    for (int s = 0; s < 90; s++)
        if (b.sq[s] >= 0 && b.men[b.sq[s]].side == side && b.men[b.sq[s]].type == KING) k = s;
    for (int s = 0; s < 90; s++)
    {
        if (b.sq[s] < 0 || b.men[b.sq[s]].side == side) continue;
        const Man &m = b.men[b.sq[s]];
        if (m.type == KING)
        {
            // flying general: same file, nothing between
            if (s % 9 != k % 9) continue;
            int lo = s < k ? s : k, hi = s < k ? k : s;
            bool clear = true;
            for (int q = lo + 9; q < hi; q += 9) if (b.sq[q] >= 0) clear = false;
            if (clear) return true;
            continue;
        }
        std::vector<int> to;
        Board bb = b;
        bb.men[bb.sq[s]].covered = false;   // attack geometry of a covered advisor never reaches a general
        pseudo(bb, s, to);
        for (int q : to) if (q == k) return true;
    }
    return false;
}

static int bagTypesOf(const XQPos &p, int side) { return bagTypes(p.ty[side]); }

// brute-force number of children (covered man's move x bag types)
static int bruteCount(const XQPos &p, int side)
{
    Board b;
    toBoard(p, side, b);
    int nb = bagTypesOf(p, side), n = 0;
    for (int s = 0; s < 90; s++)
    {
        if (b.sq[s] < 0 || b.men[b.sq[s]].side != side) continue;
        std::vector<int> to;
        pseudo(b, s, to);
        for (int q : to)
        {
            Board c = b;
            c.sq[q] = c.sq[s];
            c.sq[s] = -1;
            if (attacked(c, side)) continue;
            n += b.men[b.sq[s]].covered ? nb : 1;
        }
    }
    return n;
}

// ---------------------------------------------------------------- fast perft
static bool g_leaf2 = false;   // use perft2J (the GPU leaf, with the revealZone shortcut) at depth 2
template <int side>
static uint64 perft(const XQWork &w, int depth)
{
    if (depth == 2 && g_leaf2) return (uint64)perft2J<side>(w);
    if (depth == 1) return (uint64)countLegal<side>(w);
    CMove ml[MAX_MOVES];
    int n = generateMoves<side>(w, ml);
    uint64 t = 0;
    for (int i = 0; i < n; i++)
    {
        XQWork c = w;
        makeMove<side>(c, ml[i].slot(), ml[i].to(), ml[i].rev());
        t += perft<side ^ 1>(c, depth - 1);
    }
    return t;
}

static bool sameHash(const HashPair &a, const HashPair &b)
{
    return a.n.lo == b.n.lo && a.n.hi == b.n.hi && a.m.lo == b.m.lo && a.m.hi == b.m.hi;
}

int main(int argc, char **argv)
{
    int maxD = argc > 1 ? atoi(argv[1]) : 3;
    int games = argc > 2 ? atoi(argv[2]) : 2000;
    g_leaf2 = argc > 3 && argv[3][0] == 'l';
    initTables();
    initZobrist();
    const char *START = "xxxxkxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXKXXXX w - - 0 1";
    const uint64 ref[] = {259, 66462, 13862869, 2873631606ULL, 484683489113ULL};
    XQPos p; int side; std::string err;
    if (!readFEN(START, &p, &side, &err)) { printf("FEN error %s\n", err.c_str()); return 1; }
    int bad = 0;
    XQWork w; loadWork(p, w);
    for (int d = 1; d <= maxD; d++)
    {
        uint64 n = perft<RED>(w, d);
        bool ok = n == ref[d - 1];
        bad += !ok;
        printf("start perft %d = %llu %s\n", d, (unsigned long long)n, ok ? "ok (= MinhTri)" : "WRONG");
        fflush(stdout);
    }

    // random games
    uint64 rng = 12345, positions = 0;
    auto rnd = [&]() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
    for (int g = 0; g < games && bad < 10; g++)
    {
        XQPos q = p; int sd = RED;
        HashPair h = computeHashPair(q, sd);
        for (int ply = 0; ply < 200; ply++)
        {
            XQWork x; loadWork(q, x);
            CMove ml[MAX_MOVES];
            int n = generateMovesC(x, sd, ml);
            int c = countLegalC(x, sd);
            int bc = bruteCount(q, sd);
            positions++;
            HashPair full = computeHashPair(q, sd);
            // the leaf shortcut: perft2J (revealZone) against making every child
            uint64 p2 = 0;
            for (int i = 0; i < n; i++)
            {
                XQWork y = x;
                makeMoveC(y, sd, ml[i]);
                p2 += (uint64)countLegalC(y, sd ^ 1);
            }
            uint64 p2j = sd == RED ? (uint64)perft2J<RED>(x) : (uint64)perft2J<BLACK>(x);
            if (p2 != p2j) { bad++; printf("MISMATCH perft2J %llu != %llu game %d ply %d\n", (unsigned long long)p2j, (unsigned long long)p2, g, ply); printBoard(q, sd); break; }
            if (n != c || n != bc || !sameHash(h, full))
            {
                bad++;
                printf("MISMATCH game %d ply %d: list %d count %d brute %d hash %s\n", g, ply, n, c, bc,
                       sameHash(h, full) ? "ok" : "DIFFERS");
                printBoard(q, sd);
                break;
            }
            if (n == 0) break;
            CMove m = ml[rnd() % n];
            playMoveC(x, sd, m, &h);
            storeWork(x, q);
            sd ^= 1;
        }
    }
    printf("random games: %llu positions checked against the brute-force generator and full hashes\n",
           (unsigned long long)positions);
    printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
    return bad != 0;
}

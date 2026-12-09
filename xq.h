// xq.h - Xiangqi (Chinese chess) board, tables and legal move generation for
// xqperft-gpu. All functions are __host__ __device__ so the same code runs in
// the CUDA kernels and in the CPU recursion / -cpu mode.
//
// Design (see docs/design.md for the full story):
//
//  * Board squares: s = row * 9 + col, row 0 = Red's back rank (the LAST rank
//    of a FEN), row 9 = Black's back rank, col 0 = file 'a'. 90 squares.
//
//  * Stored position (XQPos, 32 bytes): a piece list. Byte i holds the square
//    of piece slot i, or 0xFF when that piece has been captured. Slots 0-15
//    are Red, 16-31 Black; inside a side the slot fixes the piece type:
//        0 King | 1-2 Advisors | 3-4 Elephants | 5-6 Horses
//        7-8 Rooks | 9-10 Cannons | 11-15 Pawns
//    Xiangqi has no promotion, so a slot never changes type. 32 bytes is a
//    power of two (coalesced loads in the BFS arrays), half of what a
//    bitboard set for 90 squares would take.
//
//  * Working position (XQWork, registers only): the piece list plus four
//    90-bit bitboards, each as two uint64:
//        occupancy and Red pieces, row-major    (rows 0-4 in .lo bits 0-44,
//                                                rows 5-9 in .hi bits 0-44)
//        occupancy and Red pieces, column-major (index col*10+row; cols 0-4 in
//                                                .lo bits 0-49, cols 5-8 in .hi)
//    Splitting at the river keeps every rank inside one word; the transposed
//    copy keeps every file inside one word. Rook and cannon moves then come
//    from tiny "line" tables indexed by a 9-bit rank or a 10-bit file
//    occupancy (no magics needed, 58 KB of tables in total).
//
//  * Legal move counting (the hot path: the last ply of every perft) avoids
//    make/unmake for almost every move. When the side to move is not in
//    check, a move can only be illegal if
//      (a) it is a king move,
//      (b) the moving piece is "sensitive": the only blocker between our king
//          and an enemy rook or the enemy king (flying general), one of the
//          two pieces between our king and an enemy cannon, or the blocker of
//          an enemy horse's leg next to our king, or
//      (c) it lands between our king and an enemy cannon that has nothing
//          in between (it would become the cannon's screen).
//    (b) gets an exact test, (c) is a square mask; every other move is
//    counted with popcount. King moves (a) are checked against a bitboard of
//    the enemy attacks on our palace, computed once with our king removed from
//    the occupancy (KingInfo::p). In check, every pseudo-legal non-king move
//    gets the exact test.
//
// Perft counts legal moves (no repetition / perpetual-check rules, as in
// every published xiangqi perft). Facing kings ("flying general") is illegal.

#pragma once

#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
#define XQ_HD __host__ __device__
#else
#define XQ_HD
#endif

#ifndef FI
#ifdef __CUDACC__
#define FI __forceinline__
#elif defined(_MSC_VER)
#define FI __forceinline
#else
#define FI inline __attribute__((always_inline))
#endif
#endif

typedef unsigned char      uint8;
typedef unsigned short     uint16;
typedef unsigned int       uint32;
typedef unsigned long long uint64;

#define RED   0
#define BLACK 1

// piece types (Zobrist index; also used by the FEN reader / printer)
#define KING     0
#define ADVISOR  1
#define ELEPHANT 2
#define HORSE    3
#define ROOK     4
#define CANNON   5
#define PAWN     6
#define NUM_TYPES 7

#define SQ_NONE  0xFF
#define SQ_DUMMY 90      // off-board sentinel: always reads as an empty square

// slot -> type (inside one side)
XQ_HD FI int slotType(int slot)
{
    // 0 K, 1-2 A, 3-4 E, 5-6 H, 7-8 R, 9-10 C, 11-15 P
    return slot == 0 ? KING : slot <= 2 ? ADVISOR : slot <= 4 ? ELEPHANT :
           slot <= 6 ? HORSE : slot <= 8 ? ROOK : slot <= 10 ? CANNON : PAWN;
}

#ifndef JIEQI   // jieqi (-DJIEQI) has its own position, move and working types: jq.h
struct alignas(16) XQPos
{
    uint32 w[8];    // byte i = square of slot i (0xFF = captured)
};
static_assert(sizeof(XQPos) == 32, "XQPos must be 32 bytes");

// Move: bits 0-6 destination square, bits 7-10 slot (0-15) of the moving piece
// inside the side to move. The from-square is read from the board.
struct CMove
{
    uint16 m;
    CMove() = default;
    XQ_HD FI CMove(int slot, int to) : m((uint16)((slot << 7) | to)) {}
    XQ_HD FI int to()   const { return m & 0x7F; }
    XQ_HD FI int slot() const { return m >> 7; }
};
static_assert(sizeof(CMove) == 2, "CMove must be 2 bytes");

// Upper bound of pseudo-legal moves: 2x17 rook + 2x17 cannon + 2x8 horse +
// 2x4 elephant + 2x4 advisor + 4 king + 5x3 pawn = 119.
#define MAX_MOVES 128

#endif
struct alignas(16) BB { uint64 lo, hi; };   // 16-byte aligned: loaded as one vector on the GPU

#ifndef JIEQI
struct XQWork
{
    uint32 w[8];
    uint64 occLo, occHi;        // row-major occupancy
    uint64 occCLo, occCHi;      // column-major occupancy
    uint64 redLo, redHi;        // row-major red pieces
    uint64 redCLo, redCHi;      // column-major red pieces
};
#endif

// -------------------------------------------------------------------------
// Tables. Host copies are defined in tables.cpp; device copies live in
// perft_kernels.cu (the only translation unit with kernels) and are filled
// by initTables() -> copyTablesToDevice().
// -------------------------------------------------------------------------
struct XQTables
{
    uint16 rookRank[9][512];      // [col][9-bit rank occupancy] -> reachable cols (incl. first blocker)
    uint16 cannonRank[9][512];    // [col][occ] -> quiet cols (empty, before screen) | capture col (after screen)
    uint16 rookFile[10][1024];    // [row][10-bit file occupancy] -> reachable rows
    uint16 cannonFile[10][1024];
    uint16 cannonAtkRank[9][512]; // [col][occ] -> squares a cannon attacks: after the screen up to and incl. the next piece
    uint16 cannonAtkFile[10][1024];
    uint16 between9[9][9];        // cols strictly between a and b
    uint16 between10[10][10];     // rows strictly between a and b
    BB     spreadFile[1024];      // 10-bit row mask -> row-major bitboard of file a
    BB     spreadRankC[512];      // 9-bit col mask -> column-major bitboard of rank 0
    BB     kingT[90];
    BB     advisorT[90];
    BB     pawnT[2][90];
    BB     horseT[90][4];         // targets through leg d (0 up,1 down,2 right,3 left)
    BB     elephantT[90][4];      // target through eye d (0 up-right,1 up-left,2 down-right,3 down-left)
    uint8  horseLeg[90][4];       // leg square for horseT[s][d], SQ_DUMMY if no target
    uint8  elephantEye[90][4];    // eye square for elephantT[s][d], SQ_DUMMY if no target
    uint8  horseLegFor[90][90];   // [horse][king]: leg square if the horse can reach king, else SQ_NONE
    // king zone tables for the null-move reuse of the fused leaf (perft2Null), per king square k:
    BB     zone[90];              // k and the squares the king can step to
    BB     zoneLines[90];         // full ranks and files through the zone squares
    BB     horseZone[90];         // squares from which a horse can reach a zone square (legs ignored)
    BB     pawnZone[2][90];       // [pawn side][k]: squares from which that side's pawn attacks a zone square
    uint16 zoneRows[90];          // 10-bit mask of the zone's ranks
    uint16 zoneCols[90];          // 9-bit mask of the zone's files
    // jieqi (jq.h): a revealed advisor or elephant is not confined to its palace / half
    BB     advisorAnyT[90];       // one diagonal step, anywhere on the board
    BB     elephantAnyT[90][4];   // two diagonal steps through eye d, river crossing allowed
    uint8  elephantAnyEye[90][4]; // eye square for elephantAnyT[s][d], SQ_DUMMY if no target
    uint8  elephantEyeFor[90][90];// [elephant][king]: eye square if it can reach king, else SQ_NONE
    uint8  fakeType[90];          // type of the piece whose start square s is (a covered man moves as it)
    BB     revealZone[2][90];     // [X][k]: squares where a man of side X, whatever its type, could change
                                  // the legal replies of the general on k (attack k or a square k steps to,
                                  // pin on k's lines): a covered man revealed elsewhere gives equal counts
};

extern XQTables h_tables;                 // host copy
void initTables();                        // fills h_tables (host)

#if defined(__CUDACC__)
// Device copy, defined (static) in perft_kernels.cu which includes this header
// with XQ_DEFINE_DEVICE_TABLES.
#ifdef XQ_DEFINE_DEVICE_TABLES
__device__ XQTables g_tables;
#else
extern __device__ XQTables g_tables;
#endif
#endif

#if defined(__CUDA_ARCH__)
#define T16(expr) __ldg(&g_tables.expr)
#define T8(expr)  __ldg(&g_tables.expr)
XQ_HD FI BB TBB_load(const BB *p)
{
    ulonglong2 v = __ldg((const ulonglong2 *)p);
    BB r; r.lo = v.x; r.hi = v.y; return r;
}
#define TBB(expr) TBB_load(&g_tables.expr)
#else
#define T16(expr) (h_tables.expr)
#define T8(expr)  (h_tables.expr)
#define TBB(expr) (h_tables.expr)
#endif

// -------------------------------------------------------------------------
// Bit helpers
// -------------------------------------------------------------------------
XQ_HD FI int popc64(uint64 x)
{
#if defined(__CUDA_ARCH__)
    return __popcll(x);
#elif defined(_MSC_VER)
    return (int)__popcnt64(x);
#else
    return __builtin_popcountll(x);
#endif
}
XQ_HD FI int popc32(uint32 x)
{
#if defined(__CUDA_ARCH__)
    return __popc(x);
#elif defined(_MSC_VER)
    return (int)__popcnt(x);
#else
    return __builtin_popcount(x);
#endif
}
XQ_HD FI int lsb64(uint64 x)
{
#if defined(__CUDA_ARCH__)
    return __ffsll((long long)x) - 1;
#elif defined(_MSC_VER)
    unsigned long i; _BitScanForward64(&i, x); return (int)i;
#else
    return __builtin_ctzll(x);
#endif
}
XQ_HD FI int lsb32(uint32 x)
{
#if defined(__CUDA_ARCH__)
    return __ffs((int)x) - 1;
#elif defined(_MSC_VER)
    unsigned long i; _BitScanForward(&i, x); return (int)i;
#else
    return __builtin_ctz(x);
#endif
}

XQ_HD FI int sqRow(int s) { return (s * 57) >> 9; }   // == s / 9 for 0 <= s < 90 (checked)

// square of slot i (0..31); i should be a compile-time constant in hot code
XQ_HD FI int slotSq(const uint32 *w, int i) { return (w[i >> 2] >> ((i & 3) * 8)) & 0xFF; }

// row-major bit test of square s (s may be SQ_DUMMY = 90 -> hi bit 45, always 0)
XQ_HD FI uint32 rmTest(uint64 lo, uint64 hi, int s)
{
    bool h = s >= 45;
    uint64 x = h ? hi : lo;
    int b = h ? s - 45 : s;
    return (uint32)(x >> b) & 1;
}
// 9-bit occupancy of rank r from a row-major bitboard
XQ_HD FI uint32 rankBits(uint64 lo, uint64 hi, int r)
{
    bool h = r >= 5;
    uint64 x = h ? hi : lo;
    int sh = (h ? r - 5 : r) * 9;
    return (uint32)(x >> sh) & 511;
}
// 10-bit occupancy of file c from a column-major bitboard
XQ_HD FI uint32 fileBits(uint64 lo, uint64 hi, int c)
{
    bool h = c >= 5;
    uint64 x = h ? hi : lo;
    int sh = (h ? c - 5 : c) * 10;
    return (uint32)(x >> sh) & 1023;
}
// row-major single bit
XQ_HD FI void rmBit(int s, uint64 &lo, uint64 &hi)
{
    bool h = s >= 45;
    uint64 b = 1ULL << (h ? s - 45 : s);
    lo = h ? 0 : b;
    hi = h ? b : 0;
}
// column-major single bit of square (r, c)
XQ_HD FI void cmBit(int r, int c, uint64 &lo, uint64 &hi)
{
    bool h = c >= 5;
    uint64 b = 1ULL << ((h ? c - 5 : c) * 10 + r);
    lo = h ? 0 : b;
    hi = h ? b : 0;
}

#ifndef JIEQI   // ---- xiangqi move generation (jieqi: jq.h, included at the end) ----
// -------------------------------------------------------------------------
// Position conversion
// -------------------------------------------------------------------------
XQ_HD FI void loadWork(const XQPos &p, XQWork &w)
{
#pragma unroll
    for (int i = 0; i < 8; i++) w.w[i] = p.w[i];
    w.occLo = w.occHi = w.occCLo = w.occCHi = 0;
    w.redLo = w.redHi = w.redCLo = w.redCHi = 0;
#pragma unroll
    for (int i = 0; i < 32; i++)
    {
        int s = slotSq(p.w, i);
        if (s != SQ_NONE)
        {
            int r = sqRow(s), c = s - 9 * r;
            uint64 lo, hi, clo, chi;
            rmBit(s, lo, hi);
            cmBit(r, c, clo, chi);
            w.occLo |= lo; w.occHi |= hi; w.occCLo |= clo; w.occCHi |= chi;
            if (i < 16) { w.redLo |= lo; w.redHi |= hi; w.redCLo |= clo; w.redCHi |= chi; }
        }
    }
}
XQ_HD FI void storeWork(const XQWork &w, XQPos &p)
{
#pragma unroll
    for (int i = 0; i < 8; i++) p.w[i] = w.w[i];
}

// byte-wise equality mask (0xFF in each byte where a == b)
XQ_HD FI uint32 bytesEq(uint32 a, uint32 b)
{
#if defined(__CUDA_ARCH__)
    return __vcmpeq4(a, b);
#else
    uint32 x = a ^ b, m = 0;
    for (int i = 0; i < 4; i++)
        if (((x >> (8 * i)) & 0xFF) == 0) m |= 0xFFu << (8 * i);
    return m;
#endif
}

// -------------------------------------------------------------------------
// makeMove: plays move (slot, to) for `side` on w. Returns the captured
// enemy slot (0..15 inside the enemy side) or -1.
// The captured enemy piece is removed branch-free: the byte-equality mask of
// its square is OR-ed into its word, turning that byte into 0xFF.
// -------------------------------------------------------------------------
template <int side>
XQ_HD FI int makeMove(XQWork &w, int slot, int to)
{
    constexpr int OWN = side * 4, ENEMY = (side ^ 1) * 4;
    // from square of the mover (select over the 4 words of our side: no dynamic register indexing)
    uint32 ww = w.w[OWN + 0];
    int widx = slot >> 2;
    ww = (widx == 1) ? w.w[OWN + 1] : ww;
    ww = (widx == 2) ? w.w[OWN + 2] : ww;
    ww = (widx == 3) ? w.w[OWN + 3] : ww;
    int sh = (slot & 3) * 8;
    int from = (ww >> sh) & 0xFF;
    uint32 nw = (ww & ~(0xFFu << sh)) | ((uint32)to << sh);
#pragma unroll
    for (int j = 0; j < 4; j++)
        if (j == widx) w.w[OWN + j] = nw;

    // capture
    uint32 splat = (uint32)to * 0x01010101u;
    int captured = -1;
#pragma unroll
    for (int j = 0; j < 4; j++)
    {
        uint32 eq = bytesEq(w.w[ENEMY + j], splat);
        if (eq) captured = j * 4 + (lsb32(eq) >> 3);
        w.w[ENEMY + j] |= eq;
    }

    int fr = sqRow(from), fc = from - 9 * fr;
    int tr = sqRow(to), tc = to - 9 * tr;
    uint64 flo, fhi, tlo, thi, fclo, fchi, tclo, tchi;
    rmBit(from, flo, fhi); rmBit(to, tlo, thi);
    cmBit(fr, fc, fclo, fchi); cmBit(tr, tc, tclo, tchi);
    w.occLo = (w.occLo & ~flo) | tlo;
    w.occHi = (w.occHi & ~fhi) | thi;
    w.occCLo = (w.occCLo & ~fclo) | tclo;
    w.occCHi = (w.occCHi & ~fchi) | tchi;
    if (side == RED)
    {
        w.redLo = (w.redLo & ~flo) | tlo;
        w.redHi = (w.redHi & ~fhi) | thi;
        w.redCLo = (w.redCLo & ~fclo) | tclo;
        w.redCHi = (w.redCHi & ~fchi) | tchi;
    }
    else
    {
        // a captured red piece leaves the red bitboards
        w.redLo &= ~tlo; w.redHi &= ~thi;
        w.redCLo &= ~tclo; w.redCHi &= ~tchi;
    }
    return captured;
}

// -------------------------------------------------------------------------
// Attack test: is square k (our king) attacked by the enemy of `side`,
// given an occupancy (row- and column-major) and a square `capSq` whose
// enemy piece must be ignored (just captured; SQ_NONE if none).
// -------------------------------------------------------------------------
template <int side>
XQ_HD FI bool kingAttacked(const uint32 *pw, int k,
                           uint64 occLo, uint64 occHi, uint64 occCLo, uint64 occCHi,
                           int capSq)
{
    constexpr int E = (side ^ 1) * 16;
    int kr = sqRow(k), kc = k - 9 * kr;
    uint32 rowOcc = rankBits(occLo, occHi, kr);
    uint32 colOcc = fileBits(occCLo, occCHi, kc);
    uint32 rF = T16(rookFile[kr][colOcc]);

    // flying general: enemy king on our file with nothing between
    {
        int s = slotSq(pw, E + 0);
        int r = sqRow(s), c = s - 9 * r;
        if (c == kc && ((rF >> r) & 1)) return true;
    }
    uint32 rR = T16(rookRank[kc][rowOcc]);
#pragma unroll
    for (int i = 7; i <= 8; i++)
    {
        int s = slotSq(pw, E + i);
        if (s != SQ_NONE && s != capSq)
        {
            int r = sqRow(s), c = s - 9 * r;
            if ((r == kr && ((rR >> c) & 1)) || (c == kc && ((rF >> r) & 1))) return true;
        }
    }
    uint32 cR = T16(cannonRank[kc][rowOcc]);
    uint32 cF = T16(cannonFile[kr][colOcc]);
#pragma unroll
    for (int i = 9; i <= 10; i++)
    {
        int s = slotSq(pw, E + i);
        if (s != SQ_NONE && s != capSq)
        {
            int r = sqRow(s), c = s - 9 * r;
            if ((r == kr && ((cR >> c) & 1)) || (c == kc && ((cF >> r) & 1))) return true;
        }
    }
#pragma unroll
    for (int i = 5; i <= 6; i++)
    {
        int s = slotSq(pw, E + i);
        if (s != SQ_NONE && s != capSq)
        {
            int leg = T8(horseLegFor[s][k]);
            if (leg != SQ_NONE && !rmTest(occLo, occHi, leg)) return true;
        }
    }
    // pawns: a black pawn attacks the red king from k+9 or k+-1 (the red
    // palace is past the river for black); a red pawn from k-9 or k+-1.
    const int fwd = (side == RED) ? k + 9 : k - 9;
#pragma unroll
    for (int i = 11; i <= 15; i++)
    {
        int s = slotSq(pw, E + i);
        if (s != capSq && (s == fwd || s == k + 1 || s == k - 1)) return true;
    }
    return false;
}

template <int side>
XQ_HD FI bool inCheck(const XQWork &w)
{
    int k = slotSq(w.w, side * 16);
    return kingAttacked<side>(w.w, k, w.occLo, w.occHi, w.occCLo, w.occCHi, SQ_NONE);
}

// Exact legality of move from->to by our piece (king if isKing), without
// copying the position: occupancy after the move, captured enemy ignored.
template <int side>
XQ_HD FI bool legalExact(const XQWork &w, int from, int to, bool isKing)
{
    int fr = sqRow(from), fc = from - 9 * fr;
    int tr = sqRow(to), tc = to - 9 * tr;
    uint64 flo, fhi, tlo, thi, fclo, fchi, tclo, tchi;
    rmBit(from, flo, fhi); rmBit(to, tlo, thi);
    cmBit(fr, fc, fclo, fchi); cmBit(tr, tc, tclo, tchi);
    uint64 oLo = (w.occLo & ~flo) | tlo, oHi = (w.occHi & ~fhi) | thi;
    uint64 cLo = (w.occCLo & ~fclo) | tclo, cHi = (w.occCHi & ~fchi) | tchi;
    int k = isKing ? to : slotSq(w.w, side * 16);
    return !kingAttacked<side>(w.w, k, oLo, oHi, cLo, cHi, to);
}

// -------------------------------------------------------------------------
// King-safety analysis for the side to move: check flag, sensitive pieces
// (S, row-major), forbidden destinations (F, row- and column-major).
// -------------------------------------------------------------------------
struct KingInfo
{
    bool check;
    uint64 sLo, sHi;            // sensitive from-squares
    uint64 fLo, fHi;            // forbidden to-squares (row-major)
    uint64 fCLo, fCHi;          // forbidden to-squares (column-major)
    uint64 pLo, pHi;            // enemy attacks on our palace, our king removed (row-major)
};

XQ_HD FI void addRankMask(uint32 m9, int r, uint64 &lo, uint64 &hi)
{
    uint64 x = (uint64)m9 << ((r >= 5 ? r - 5 : r) * 9);
    if (r >= 5) hi |= x; else lo |= x;
}
XQ_HD FI void addFileMaskC(uint32 m10, int c, uint64 &lo, uint64 &hi)
{
    uint64 x = (uint64)m10 << ((c >= 5 ? c - 5 : c) * 10);
    if (c >= 5) hi |= x; else lo |= x;
}
XQ_HD FI void addFileMaskR(uint32 m10, int c, uint64 &lo, uint64 &hi)
{
    BB b = TBB(spreadFile[m10]);
    lo |= b.lo << c; hi |= b.hi << c;
}
XQ_HD FI void addRankMaskC(uint32 m9, int r, uint64 &lo, uint64 &hi)
{
    BB b = TBB(spreadRankC[m9]);
    lo |= b.lo << r; hi |= b.hi << r;
}

template <int side>
XQ_HD FI void analyzeKing(const XQWork &w, KingInfo &ki)
{
    constexpr int E = (side ^ 1) * 16;
    ki.check = false;
    ki.sLo = ki.sHi = ki.fLo = ki.fHi = ki.fCLo = ki.fCHi = ki.pLo = ki.pHi = 0;
    int k = slotSq(w.w, side * 16);
    int kr = sqRow(k), kc = k - 9 * kr;
    // occupancy without our king: attacks on the squares our king may move to
    uint64 nkLo, nkHi, nkCLo, nkCHi;
    {
        uint64 a, b; rmBit(k, a, b); nkLo = w.occLo & ~a; nkHi = w.occHi & ~b;
        cmBit(kr, kc, a, b); nkCLo = w.occCLo & ~a; nkCHi = w.occCHi & ~b;
    }
    constexpr int PR0 = (side == RED) ? 0 : 7;     // first palace row
    uint32 rowOcc = rankBits(w.occLo, w.occHi, kr);
    uint32 colOcc = fileBits(w.occCLo, w.occCHi, kc);
    uint32 rowRed = rankBits(w.redLo, w.redHi, kr);
    uint32 colRed = fileBits(w.redCLo, w.redCHi, kc);
    uint32 rowOwn = (side == RED) ? rowRed : (rowOcc & ~rowRed);
    uint32 colOwn = (side == RED) ? colRed : (colOcc & ~colRed);

    // rook-like attackers: enemy rooks (rank + file), enemy king (file only)
#pragma unroll
    for (int i = 0; i <= 8; i++)
    {
        if (i != 0 && i != 7 && i != 8) continue;
        int s = slotSq(w.w, E + i);
        if (s == SQ_NONE) continue;
        int r = sqRow(s), c = s - 9 * r;
        if (c >= 3 && c <= 5)
            addFileMaskR(T16(rookFile[r][fileBits(nkCLo, nkCHi, c)]), c, ki.pLo, ki.pHi);
        if (i != 0 && r >= PR0 && r <= PR0 + 2)
            addRankMask(T16(rookRank[c][rankBits(nkLo, nkHi, r)]), r, ki.pLo, ki.pHi);
        if (i != 0 && r == kr)
        {
            uint32 btw = rowOcc & T16(between9[kc][c]);
            if (btw == 0) ki.check = true;
            else if ((btw & (btw - 1)) == 0 && (btw & rowOwn))
                addRankMask(btw, kr, ki.sLo, ki.sHi);
        }
        if (c == kc)
        {
            uint32 btw = colOcc & T16(between10[kr][r]);
            if (btw == 0) ki.check = true;
            else if ((btw & (btw - 1)) == 0 && (btw & colOwn))
                addFileMaskR(btw, kc, ki.sLo, ki.sHi);
        }
    }
    // cannons
#pragma unroll
    for (int i = 9; i <= 10; i++)
    {
        int s = slotSq(w.w, E + i);
        if (s == SQ_NONE) continue;
        int r = sqRow(s), c = s - 9 * r;
        if (c >= 3 && c <= 5)
            addFileMaskR(T16(cannonAtkFile[r][fileBits(nkCLo, nkCHi, c)]), c, ki.pLo, ki.pHi);
        if (r >= PR0 && r <= PR0 + 2)
            addRankMask(T16(cannonAtkRank[c][rankBits(nkLo, nkHi, r)]), r, ki.pLo, ki.pHi);
        if (r == kr)
        {
            uint32 bm = T16(between9[kc][c]);
            uint32 btw = rowOcc & bm;
            int n = popc32(btw);
            if (n == 0)
            {
                addRankMask(bm, kr, ki.fLo, ki.fHi);
                addRankMaskC(bm, kr, ki.fCLo, ki.fCHi);
            }
            else if (n == 1) ki.check = true;
            else if (n == 2) addRankMask(btw & rowOwn, kr, ki.sLo, ki.sHi);
        }
        if (c == kc)
        {
            uint32 bm = T16(between10[kr][r]);
            uint32 btw = colOcc & bm;
            int n = popc32(btw);
            if (n == 0)
            {
                addFileMaskR(bm, kc, ki.fLo, ki.fHi);
                addFileMaskC(bm, kc, ki.fCLo, ki.fCHi);
            }
            else if (n == 1) ki.check = true;
            else if (n == 2) addFileMaskR(btw & colOwn, kc, ki.sLo, ki.sHi);
        }
    }
    // horses
#pragma unroll
    for (int i = 5; i <= 6; i++)
    {
        int s = slotSq(w.w, E + i);
        if (s == SQ_NONE) continue;
        {
            int r = sqRow(s), c = s - 9 * r;
            if (r >= PR0 - 2 && r <= PR0 + 4 && c >= 1 && c <= 7)
            {
#pragma unroll
                for (int d = 0; d < 4; d++)
                {
                    int leg = T8(horseLeg[s][d]);
                    if (!rmTest(nkLo, nkHi, leg))
                    {
                        BB b = TBB(horseT[s][d]);
                        ki.pLo |= b.lo; ki.pHi |= b.hi;
                    }
                }
            }
        }
        int leg = T8(horseLegFor[s][k]);
        if (leg == SQ_NONE) continue;
        if (!rmTest(w.occLo, w.occHi, leg)) ki.check = true;
        else
        {
            uint32 isRed = rmTest(w.redLo, w.redHi, leg);
            if ((side == RED) == (isRed != 0))
            {
                uint64 lo, hi; rmBit(leg, lo, hi);
                ki.sLo |= lo; ki.sHi |= hi;
            }
        }
    }
    // pawns
    const int fwd = (side == RED) ? k + 9 : k - 9;
#pragma unroll
    for (int i = 11; i <= 15; i++)
    {
        int s = slotSq(w.w, E + i);
        if (s == fwd || s == k + 1 || s == k - 1) ki.check = true;
        if (s != SQ_NONE)
        {
            int r = sqRow(s);
            if (side == RED ? r <= 3 : r >= 6)
            {
                BB b = TBB(pawnT[side ^ 1][s]);
                ki.pLo |= b.lo; ki.pHi |= b.hi;
            }
        }
    }
}

// -------------------------------------------------------------------------
// Targets of the non-slider pieces (row-major bitboards, own pieces included)
// -------------------------------------------------------------------------
XQ_HD FI BB horseTargets(const XQWork &w, int s)
{
    BB t; t.lo = 0; t.hi = 0;
#pragma unroll
    for (int d = 0; d < 4; d++)
    {
        int leg = T8(horseLeg[s][d]);
        if (!rmTest(w.occLo, w.occHi, leg))
        {
            BB b = TBB(horseT[s][d]);
            t.lo |= b.lo; t.hi |= b.hi;
        }
    }
    return t;
}
XQ_HD FI BB elephantTargets(const XQWork &w, int s)
{
    BB t; t.lo = 0; t.hi = 0;
#pragma unroll
    for (int d = 0; d < 4; d++)
    {
        int eye = T8(elephantEye[s][d]);
        if (!rmTest(w.occLo, w.occHi, eye))
        {
            BB b = TBB(elephantT[s][d]);
            t.lo |= b.lo; t.hi |= b.hi;
        }
    }
    return t;
}

// -------------------------------------------------------------------------
// Legal move generation into a sink: sink(slot, from, to) is called once per legal
// move. Shared by move list generation (BFS, CPU) and the fused leaf kernel.
// -------------------------------------------------------------------------
template <int side, typename Sink>
XQ_HD FI void emitBB(const XQWork &w, int slot, int from, uint64 lo, uint64 hi,
                     bool exact, bool isKing, Sink &sink)
{
    while (lo)
    {
        int to = lsb64(lo);
        lo &= lo - 1;
        if (!exact || legalExact<side>(w, from, to, isKing)) sink(slot, from, to);
    }
    while (hi)
    {
        int to = lsb64(hi) + 45;
        hi &= hi - 1;
        if (!exact || legalExact<side>(w, from, to, isKing)) sink(slot, from, to);
    }
}

template <int side, typename Sink>
XQ_HD FI void emitLine(const XQWork &w, int slot, int from, int r, int c,
                       uint32 rankM, uint32 fileM, bool exact, Sink &sink)
{
    int base = r * 9;
    while (rankM)
    {
        int to = base + lsb32(rankM);
        rankM &= rankM - 1;
        if (!exact || legalExact<side>(w, from, to, false)) sink(slot, from, to);
    }
    while (fileM)
    {
        int to = lsb32(fileM) * 9 + c;
        fileM &= fileM - 1;
        if (!exact || legalExact<side>(w, from, to, false)) sink(slot, from, to);
    }
}

template <int side, typename Sink>
XQ_HD FI void generateLegal(const XQWork &w, Sink &sink)
{
    constexpr int OWN = side * 16;
    KingInfo ki;
    analyzeKing<side>(w, ki);
    const bool all = ki.check;      // in check: test every move exactly

    uint64 ownLo = (side == RED) ? w.redLo : (w.occLo & ~w.redLo);
    uint64 ownHi = (side == RED) ? w.redHi : (w.occHi & ~w.redHi);
    uint64 ownCLo = (side == RED) ? w.redCLo : (w.occCLo & ~w.redCLo);
    uint64 ownCHi = (side == RED) ? w.redCHi : (w.occCHi & ~w.redCHi);
    // allowed destinations for non-sensitive pieces
    uint64 aLo = ~ownLo & ~ki.fLo, aHi = ~ownHi & ~ki.fHi;

    // king: targets not attacked (attacks computed with our king removed)
    {
        int s = slotSq(w.w, OWN);
        BB t = TBB(kingT[s]);
        emitBB<side>(w, 0, s, t.lo & ~ownLo & ~ki.pLo, t.hi & ~ownHi & ~ki.pHi, false, true, sink);
    }
#pragma unroll
    for (int i = 1; i <= 15; i++)
    {
        int s = slotSq(w.w, OWN + i);
        if (s == SQ_NONE) continue;
        bool exact = all || rmTest(ki.sLo, ki.sHi, s);
        int type = slotType(i);
        if (type == ROOK || type == CANNON)
        {
            int r = sqRow(s), c = s - 9 * r;
            uint32 ro = rankBits(w.occLo, w.occHi, r);
            uint32 co = fileBits(w.occCLo, w.occCHi, c);
            uint32 rm, fm;
            if (type == ROOK) { rm = T16(rookRank[c][ro]); fm = T16(rookFile[r][co]); }
            else              { rm = T16(cannonRank[c][ro]); fm = T16(cannonFile[r][co]); }
            rm &= ~rankBits(ownLo, ownHi, r);
            fm &= ~fileBits(ownCLo, ownCHi, c);
            if (!exact)
            {
                rm &= ~rankBits(ki.fLo, ki.fHi, r);
                fm &= ~fileBits(ki.fCLo, ki.fCHi, c);
            }
            emitLine<side>(w, i, s, r, c, rm, fm, exact, sink);
        }
        else
        {
            BB t;
            if (type == HORSE) t = horseTargets(w, s);
            else if (type == ELEPHANT) t = elephantTargets(w, s);
            else if (type == ADVISOR) t = TBB(advisorT[s]);
            else t = TBB(pawnT[side][s]);
            uint64 lo = exact ? (t.lo & ~ownLo) : (t.lo & aLo);
            uint64 hi = exact ? (t.hi & ~ownHi) : (t.hi & aHi);
            emitBB<side>(w, i, s, lo, hi, exact, false, sink);
        }
    }
}

// Count of legal moves: like generateLegal but non-sensitive pieces are
// counted with popcount.
template <int side>
XQ_HD FI int countLegal(const XQWork &w)
{
    constexpr int OWN = side * 16;
    KingInfo ki;
    analyzeKing<side>(w, ki);
    const bool all = ki.check;

    uint64 ownLo = (side == RED) ? w.redLo : (w.occLo & ~w.redLo);
    uint64 ownHi = (side == RED) ? w.redHi : (w.occHi & ~w.redHi);
    uint64 ownCLo = (side == RED) ? w.redCLo : (w.occCLo & ~w.redCLo);
    uint64 ownCHi = (side == RED) ? w.redCHi : (w.occCHi & ~w.redCHi);
    uint64 aLo = ~ownLo & ~ki.fLo, aHi = ~ownHi & ~ki.fHi;

    int n = 0;
    struct Counter { int *n; XQ_HD FI void operator()(int, int, int) { (*n)++; } } cnt{&n};

    {
        int s = slotSq(w.w, OWN);
        BB t = TBB(kingT[s]);
        n += popc64(t.lo & ~ownLo & ~ki.pLo) + popc64(t.hi & ~ownHi & ~ki.pHi);
    }
#pragma unroll
    for (int i = 1; i <= 15; i++)
    {
        int s = slotSq(w.w, OWN + i);
        if (s == SQ_NONE) continue;
        bool exact = all || rmTest(ki.sLo, ki.sHi, s);
        int type = slotType(i);
        if (type == ROOK || type == CANNON)
        {
            int r = sqRow(s), c = s - 9 * r;
            uint32 ro = rankBits(w.occLo, w.occHi, r);
            uint32 co = fileBits(w.occCLo, w.occCHi, c);
            uint32 rm, fm;
            if (type == ROOK) { rm = T16(rookRank[c][ro]); fm = T16(rookFile[r][co]); }
            else              { rm = T16(cannonRank[c][ro]); fm = T16(cannonFile[r][co]); }
            rm &= ~rankBits(ownLo, ownHi, r);
            fm &= ~fileBits(ownCLo, ownCHi, c);
            if (exact)
                emitLine<side>(w, i, s, r, c, rm, fm, true, cnt);
            else
            {
                rm &= ~rankBits(ki.fLo, ki.fHi, r);
                fm &= ~fileBits(ki.fCLo, ki.fCHi, c);
                n += popc32(rm) + popc32(fm);
            }
        }
        else
        {
            BB t;
            if (type == HORSE) t = horseTargets(w, s);
            else if (type == ELEPHANT) t = elephantTargets(w, s);
            else if (type == ADVISOR) t = TBB(advisorT[s]);
            else t = TBB(pawnT[side][s]);
            if (exact)
                emitBB<side>(w, i, s, t.lo & ~ownLo, t.hi & ~ownHi, true, false, cnt);
            else
                n += popc64(t.lo & aLo) + popc64(t.hi & aHi);
        }
    }
    return n;
}

// Move list generation
struct ListSink
{
    CMove *out; int n;
    XQ_HD FI void operator()(int slot, int, int to) { out[n++] = CMove(slot, to); }
};
template <int side>
XQ_HD FI int generateMoves(const XQWork &w, CMove *out)
{
    ListSink s{out, 0};
    generateLegal<side>(w, s);
    return s.n;
}

// runtime-colour dispatch helpers
XQ_HD FI int countLegalC(const XQWork &w, int side)
{
    return side == RED ? countLegal<RED>(w) : countLegal<BLACK>(w);
}
XQ_HD FI int generateMovesC(const XQWork &w, int side, CMove *out)
{
    return side == RED ? generateMoves<RED>(w, out) : generateMoves<BLACK>(w, out);
}
XQ_HD FI int makeMoveC(XQWork &w, int side, CMove m)
{
    return side == RED ? makeMove<RED>(w, m.slot(), m.to()) : makeMove<BLACK>(w, m.slot(), m.to());
}

// -------------------------------------------------------------------------
// perft(2) with null-move reuse (fused leaf kernel).
//
// perft2(P) = sum over X's legal moves m of N(P+m), N = legal move count of
// Y = X^1. For a "harmless" m, N(P+m) == N(P with X passing) =: N0, so it is
// counted once and multiplied. m is harmful (counted exactly) if it
//   * captures, or is a king move;
//   * starts or ends on a square of H:
//       - a Y rook segment (its rays up to and including the first piece),
//         a Y cannon segment (rays up to and including the second piece),
//         a Y horse leg, a Y elephant eye        (Y's pseudo moves change),
//       - Y's king zone Z (king square + squares it can step to),
//       - a full rank/file through Z holding an X rook, X cannon or (file)
//         the X king                 (checks, pins, screens, king safety),
//       - the leg of an X horse aimed at a zone square;
//   * is an X horse/pawn move whose from- or to-square can attack Z, or an
//     X rook/cannon move from or to a rank/file through Z (new or lost attacks).
// Otherwise no Y pseudo move and no attack on Y's king zone changes.
// P is legal with X to move, so Y is not in check and N0 is well defined.
// -------------------------------------------------------------------------
template <int X>
XQ_HD FI int perft2Null(const XQWork &w)
{
    constexpr int Y = X ^ 1;
    constexpr int YO = Y * 16, XO = X * 16;
    const int yk = slotSq(w.w, YO);
    BB H = TBB(zone[yk]);
    const uint32 zRows = T16(zoneRows[yk]), zCols = T16(zoneCols[yk]);
    const BB Z = H;

    // Y sliders
#pragma unroll
    for (int i = 7; i <= 10; i++)
    {
        int s = slotSq(w.w, YO + i);
        if (s == SQ_NONE) continue;
        int r = sqRow(s), c = s - 9 * r;
        uint32 ro = rankBits(w.occLo, w.occHi, r);
        uint32 co = fileBits(w.occCLo, w.occCHi, c);
        uint32 rm = T16(rookRank[c][ro]), fm = T16(rookFile[r][co]);
        if (i >= 9) { rm |= T16(cannonAtkRank[c][ro]); fm |= T16(cannonAtkFile[r][co]); }
        addRankMask(rm, r, H.lo, H.hi);
        addFileMaskR(fm, c, H.lo, H.hi);
    }
    // Y horse legs, Y elephant eyes (SQ_DUMMY sets hi bit 45: never tested)
#pragma unroll
    for (int i = 3; i <= 6; i++)
    {
        int s = slotSq(w.w, YO + i);
        if (s == SQ_NONE) continue;
#pragma unroll
        for (int d = 0; d < 4; d++)
        {
            int q = (i >= 5) ? T8(horseLeg[s][d]) : T8(elephantEye[s][d]);
            uint64 lo, hi; rmBit(q, lo, hi);
            H.lo |= lo; H.hi |= hi;
        }
    }
    // X king / rooks / cannons on lines through the zone; X horse legs toward the zone
#pragma unroll
    for (int i = 0; i <= 10; i++)
    {
        if (i != 0 && i < 5) continue;
        int s = slotSq(w.w, XO + i);
        if (s == SQ_NONE) continue;
        int r = sqRow(s), c = s - 9 * r;
        if (i >= 7 || i == 0)
        {
            if ((zCols >> c) & 1) addFileMaskR(1023, c, H.lo, H.hi);
            if (i != 0 && ((zRows >> r) & 1)) addRankMask(511, r, H.lo, H.hi);
        }
        else    // horses
        {
#pragma unroll
            for (int d = 0; d < 4; d++)
            {
                BB t = TBB(horseT[s][d]);
                if ((t.lo & Z.lo) | (t.hi & Z.hi))
                {
                    uint64 lo, hi; rmBit(T8(horseLeg[s][d]), lo, hi);
                    H.lo |= lo; H.hi |= hi;
                }
            }
        }
    }

    struct NullSink
    {
        const XQWork *w;
        BB H, ZL, HZ, PZ;
        CMove *harm;
        int nHarm, nHarmless;
        XQ_HD FI void operator()(int slot, int from, int to)
        {
            int t = slotType(slot);
            bool harmful = (t == KING) || rmTest(w->occLo, w->occHi, to) ||
                           rmTest(H.lo, H.hi, from) || rmTest(H.lo, H.hi, to);
            if (t == HORSE) harmful |= (rmTest(HZ.lo, HZ.hi, from) | rmTest(HZ.lo, HZ.hi, to)) != 0;
            if (t == PAWN) harmful |= (rmTest(PZ.lo, PZ.hi, from) | rmTest(PZ.lo, PZ.hi, to)) != 0;
            if (t == ROOK || t == CANNON) harmful |= (rmTest(ZL.lo, ZL.hi, from) | rmTest(ZL.lo, ZL.hi, to)) != 0;
            if (harmful) harm[nHarm++] = CMove(slot, to);
            else nHarmless++;
        }
    };
    CMove harm[MAX_MOVES];
    NullSink sink{&w, H, TBB(zoneLines[yk]), TBB(horseZone[yk]), TBB(pawnZone[X][yk]), harm, 0, 0};
    generateLegal<X>(w, sink);
    int total = sink.nHarmless ? sink.nHarmless * countLegal<Y>(w) : 0;
    for (int i = 0; i < sink.nHarm; i++)
    {
        XQWork c = w;
        makeMove<X>(c, harm[i].slot(), harm[i].to());
        total += countLegal<Y>(c);
    }
    return total;
}


// -------------------------------------------------------------------------
// playMove: make move m for `side` and, if h is given, update its hash pair.
// The kernels and the host recursion call this in both games (jq.h has the
// jieqi one); HashPair comes from zobrist.h, which includes this file, so
// these are templates resolved at the call site.
// -------------------------------------------------------------------------
template <int side, typename HP>
XQ_HD FI void playMove(XQWork &w, CMove m, HP *h)
{
    int from = slotSq(w.w, side * 16 + m.slot());
    int cap = makeMove<side>(w, m.slot(), m.to());
    if (h) *h = updateHashPair(*h, side, m.slot(), from, m.to(), cap);
}
template <typename HP>
XQ_HD FI void playMoveC(XQWork &w, int side, CMove m, HP *h)
{
    if (side == RED) playMove<RED>(w, m, h); else playMove<BLACK>(w, m, h);
}

#define GAME_NAME "xiangqi"

#else   // JIEQI
#include "jq.h"
#endif

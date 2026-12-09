// jq.h - Jieqi (揭棋, "uncovering chess") position and legal move generation.
// Included at the end of xq.h when built with -DJIEQI (build-jieqi.cmd ->
// bin\jqperft_gpu.exe). Same API as the xiangqi part of xq.h (XQPos, XQWork,
// CMove, makeMove, generateMoves, countLegal, playMove in zobrist.h), so the
// GPU framework (perft_kernels.cu, launcher.cpp) is shared.
//
// Rules (as MinhTri / Dark Bolt, docs/27 of github.com/nguyenpham/MinhTri):
//  * Every man except the general starts covered on its xiangqi start square.
//    A covered man moves as the piece whose start square it stands on (its
//    "fake" type: a covered advisor on d0 steps only to e1, inside the palace).
//  * The move of a covered man reveals it on arrival as a type drawn from its
//    side's bag. The bag starts with 2 advisors, 2 elephants, 2 horses, 2 rooks,
//    2 cannons, 5 pawns, and loses one man of a type only when that type is
//    revealed (capturing a covered man does not change any bag).
//  * Revealed advisors and elephants are not confined (an advisor steps one
//    diagonal anywhere, an elephant crosses the river, its eye still blocks); a
//    revealed pawn moves forward from any square, sideways once across the
//    river. The generals stay in their palaces; facing generals is illegal.
//
// Perft (as MinhTri's jieqi_perft): a move of a covered man is one child per
// type still in the bag (count > 0), each revelation counted once however many
// men of the type are left. Start position: 259, 66,462, 13,862,869,
// 2,873,631,606, 484,683,489,113 (depths 1-5, MinhTri and BanksiaBK).
//
// Representation:
//  * XQPos (48 bytes): w[8] = square of slot i (as xiangqi; slots are not
//    typed: slot 0 is the general, the others take any type) and ty[2], per
//    side: bits 3i..3i+2 = code of slot i (0 king .. 6 pawn, 7 = covered, type
//    = fakeType[square]); bits 48.. = the bag: 2 bits per type for advisor,
//    elephant, horse, rook, cannon (bits 48, 50, 52, 54, 56), 3 bits for pawns
//    (bit 58).
//  * CMove (16 bits): destination (0-6), slot (7-10), revealed type (11-13,
//    0 = the man was not covered). A move of a covered man is generated once per
//    type in the bag, so a move list holds every child position.
//  * Legality: as xiangqi (xq.h), with the attack types of a jieqi board: any
//    man can attack the general once revealed (advisor, elephant through its eye,
//    pawn from any square), so the king analysis loops over the 16 enemy slots
//    with their run-time types. The type of the revealed man does not change the
//    legality of the move itself (its own general's safety does not depend on it).
#pragma once

#define COVERED   7
#define NUM_CODES 8

struct alignas(16) XQPos
{
    uint32 w[8];    // byte i = square of slot i (0xFF = captured)
    uint64 ty[2];   // [side]: slot codes (3 bits each, slots 0-15) and the bag (bits 48-60)
};
static_assert(sizeof(XQPos) == 48, "jieqi XQPos must be 48 bytes");

struct CMove
{
    uint16 m;
    CMove() = default;
    XQ_HD FI CMove(int slot, int to, int rev = 0) : m((uint16)((rev << 11) | (slot << 7) | to)) {}
    XQ_HD FI int to()   const { return m & 0x7F; }
    XQ_HD FI int slot() const { return (m >> 7) & 15; }
    XQ_HD FI int rev()  const { return m >> 11; }
};
static_assert(sizeof(CMove) == 2, "CMove must be 2 bytes");

// base (unrevealed) moves are bounded as in xiangqi plus the unconfined advisors,
// elephants and pawns; every base move expands to at most 6 revelations
#define MAX_BASE_MOVES 128
#define MAX_MOVES (MAX_BASE_MOVES * 6)

struct XQWork
{
    uint32 w[8];
    uint64 ty[2];
    uint64 occLo, occHi;        // row-major occupancy
    uint64 occCLo, occCHi;      // column-major occupancy
    uint64 redLo, redHi;        // row-major red pieces
    uint64 redCLo, redCHi;      // column-major red pieces
};

#define GAME_NAME "jieqi"

// -------------------------------------------------------------------------
// codes and the bag
// -------------------------------------------------------------------------
XQ_HD FI int bagShift(int t) { return 46 + 2 * t; }          // t = 1 (advisor) .. 6 (pawn)
XQ_HD FI int bagMask(int t) { return t == PAWN ? 7 : 3; }
XQ_HD FI int bagCount(uint64 ty, int t) { return (int)(ty >> bagShift(t)) & bagMask(t); }
XQ_HD FI int bagTypes(uint64 ty)
{
    int n = 0;
#pragma unroll
    for (int t = 1; t <= 6; t++) n += bagCount(ty, t) != 0;
    return n;
}
XQ_HD FI int slotCode(uint64 ty, int slot) { return (int)(ty >> (3 * slot)) & 7; }
XQ_HD FI int codeType(int code, int s) { return code == COVERED ? (int)T8(fakeType[s]) : code; }

// -------------------------------------------------------------------------
// Position conversion
// -------------------------------------------------------------------------
XQ_HD FI void loadWork(const XQPos &p, XQWork &w)
{
#pragma unroll
    for (int i = 0; i < 8; i++) w.w[i] = p.w[i];
    w.ty[0] = p.ty[0];
    w.ty[1] = p.ty[1];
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
    p.ty[0] = w.ty[0];
    p.ty[1] = w.ty[1];
}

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
// makeMove: plays (slot, to) for `side`, revealing the man as type `rev` if
// rev != 0. Returns what the hash update needs.
// -------------------------------------------------------------------------
struct MoveDelta
{
    int from, to;
    int oldCode, newCode;   // mover's code before / after (differ on a revelation)
    int capCode;            // code of the captured man, -1 if none
    int bagBefore;          // count of type rev in the bag before the move
};

template <int side>
XQ_HD FI MoveDelta makeMove(XQWork &w, int slot, int to, int rev)
{
    constexpr int OWN = side * 4, ENEMY = (side ^ 1) * 4;
    MoveDelta d;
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
        w.redLo &= ~tlo; w.redHi &= ~thi;
        w.redCLo &= ~tclo; w.redCHi &= ~tchi;
    }

    d.from = from;
    d.to = to;
    d.capCode = captured >= 0 ? slotCode(w.ty[side ^ 1], captured) : -1;
    d.oldCode = slotCode(w.ty[side], slot);
    d.newCode = d.oldCode;
    d.bagBefore = 0;
    if (rev)
    {
        d.bagBefore = bagCount(w.ty[side], rev);
        w.ty[side] = (w.ty[side] & ~(7ULL << (3 * slot))) | ((uint64)rev << (3 * slot));
        w.ty[side] -= 1ULL << bagShift(rev);
        d.newCode = rev;
    }
    return d;
}

// -------------------------------------------------------------------------
// Attack test: is square k (our general) attacked by the enemy of `side`,
// with the given occupancy, ignoring the enemy man on capSq (just captured)?
// -------------------------------------------------------------------------
template <int side>
XQ_HD FI bool kingAttacked(const XQWork &w, int k,
                           uint64 occLo, uint64 occHi, uint64 occCLo, uint64 occCHi, int capSq)
{
    constexpr int E = side ^ 1;
    const uint64 ety = w.ty[E];
    int kr = sqRow(k), kc = k - 9 * kr;
    uint32 rowOcc = rankBits(occLo, occHi, kr);
    uint32 colOcc = fileBits(occCLo, occCHi, kc);
    uint32 rF = T16(rookFile[kr][colOcc]);
    uint32 rR = T16(rookRank[kc][rowOcc]);
    uint32 cR = T16(cannonRank[kc][rowOcc]);
    uint32 cF = T16(cannonFile[kr][colOcc]);
#pragma unroll
    for (int i = 0; i < 16; i++)
    {
        int s = slotSq(w.w, E * 16 + i);
        if (s == SQ_NONE || s == capSq) continue;
        int t = (i == 0) ? KING : codeType(slotCode(ety, i), s);
        int r = sqRow(s), c = s - 9 * r;
        bool hit;
        switch (t)
        {
        case KING:     hit = c == kc && ((rF >> r) & 1); break;
        case ROOK:     hit = (r == kr && ((rR >> c) & 1)) || (c == kc && ((rF >> r) & 1)); break;
        case CANNON:   hit = (r == kr && ((cR >> c) & 1)) || (c == kc && ((cF >> r) & 1)); break;
        case HORSE:  { int leg = T8(horseLegFor[s][k]); hit = leg != SQ_NONE && !rmTest(occLo, occHi, leg); break; }
        case ELEPHANT: { int eye = T8(elephantEyeFor[s][k]); hit = eye != SQ_NONE && !rmTest(occLo, occHi, eye); break; }
        case ADVISOR: { BB b = TBB(advisorAnyT[s]); hit = rmTest(b.lo, b.hi, k) != 0; break; }
        default:      { BB b = TBB(pawnT[E][s]); hit = rmTest(b.lo, b.hi, k) != 0; break; }
        }
        if (hit) return true;
    }
    return false;
}

template <int side>
XQ_HD FI bool inCheck(const XQWork &w)
{
    int k = slotSq(w.w, side * 16);
    return kingAttacked<side>(w, k, w.occLo, w.occHi, w.occCLo, w.occCHi, SQ_NONE);
}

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
    return !kingAttacked<side>(w, k, oLo, oHi, cLo, cHi, to);
}

// -------------------------------------------------------------------------
// King-safety analysis (as xq.h, jieqi attackers): check flag, sensitive
// from-squares S, forbidden to-squares F (cannon screens), and P = every enemy
// attack on our palace with our general removed from the occupancy, so general
// moves need no exact test (v2, 2026-12-09; v1 tested each one with kingAttacked).
// -------------------------------------------------------------------------
struct KingInfo
{
    bool check;
    uint64 sLo, sHi;
    uint64 fLo, fHi;
    uint64 fCLo, fCHi;
    uint64 pLo, pHi;            // enemy attacks on our palace, our general removed (row-major)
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
    constexpr int E = side ^ 1;
    const uint64 ety = w.ty[E];
    ki.check = false;
    ki.sLo = ki.sHi = ki.fLo = ki.fHi = ki.fCLo = ki.fCHi = ki.pLo = ki.pHi = 0;
    int k = slotSq(w.w, side * 16);
    int kr = sqRow(k), kc = k - 9 * kr;
    // occupancy without our general: enemy attacks on the palace squares it may step to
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

#pragma unroll
    for (int i = 0; i < 16; i++)
    {
        int s = slotSq(w.w, E * 16 + i);
        if (s == SQ_NONE) continue;
        int t = (i == 0) ? KING : codeType(slotCode(ety, i), s);
        int r = sqRow(s), c = s - 9 * r;
        if (t == ROOK || t == KING)
        {
            if (c >= 3 && c <= 5)
                addFileMaskR(T16(rookFile[r][fileBits(nkCLo, nkCHi, c)]), c, ki.pLo, ki.pHi);
            if (t == ROOK && r >= PR0 && r <= PR0 + 2)
                addRankMask(T16(rookRank[c][rankBits(nkLo, nkHi, r)]), r, ki.pLo, ki.pHi);
            if (t == ROOK && r == kr)
            {
                uint32 btw = rowOcc & T16(between9[kc][c]);
                if (btw == 0) ki.check = true;
                else if ((btw & (btw - 1)) == 0 && (btw & rowOwn)) addRankMask(btw, kr, ki.sLo, ki.sHi);
            }
            if (c == kc)
            {
                uint32 btw = colOcc & T16(between10[kr][r]);
                if (btw == 0) ki.check = true;
                else if ((btw & (btw - 1)) == 0 && (btw & colOwn)) addFileMaskR(btw, kc, ki.sLo, ki.sHi);
            }
        }
        else if (t == CANNON)
        {
            if (c >= 3 && c <= 5)
                addFileMaskR(T16(cannonAtkFile[r][fileBits(nkCLo, nkCHi, c)]), c, ki.pLo, ki.pHi);
            if (r >= PR0 && r <= PR0 + 2)
                addRankMask(T16(cannonAtkRank[c][rankBits(nkLo, nkHi, r)]), r, ki.pLo, ki.pHi);
            if (r == kr)
            {
                uint32 bm = T16(between9[kc][c]);
                uint32 btw = rowOcc & bm;
                int n = popc32(btw);
                if (n == 0) { addRankMask(bm, kr, ki.fLo, ki.fHi); addRankMaskC(bm, kr, ki.fCLo, ki.fCHi); }
                else if (n == 1) ki.check = true;
                else if (n == 2) addRankMask(btw & rowOwn, kr, ki.sLo, ki.sHi);
            }
            if (c == kc)
            {
                uint32 bm = T16(between10[kr][r]);
                uint32 btw = colOcc & bm;
                int n = popc32(btw);
                if (n == 0) { addFileMaskR(bm, kc, ki.fLo, ki.fHi); addFileMaskC(bm, kc, ki.fCLo, ki.fCHi); }
                else if (n == 1) ki.check = true;
                else if (n == 2) addFileMaskR(btw & colOwn, kc, ki.sLo, ki.sHi);
            }
        }
        else if (t == HORSE || t == ELEPHANT)
        {
            // attacks on the palace (legs / eyes with our general removed), only from squares near it
            if (r >= PR0 - 2 && r <= PR0 + 4 && c >= 1 && c <= 7)
            {
#pragma unroll
                for (int d = 0; d < 4; d++)
                {
                    int q = (t == HORSE) ? T8(horseLeg[s][d]) : T8(elephantAnyEye[s][d]);
                    if (!rmTest(nkLo, nkHi, q))
                    {
                        BB b = (t == HORSE) ? TBB(horseT[s][d]) : TBB(elephantAnyT[s][d]);
                        ki.pLo |= b.lo; ki.pHi |= b.hi;
                    }
                }
            }
            int q = (t == HORSE) ? T8(horseLegFor[s][k]) : T8(elephantEyeFor[s][k]);
            if (q == SQ_NONE) continue;
            if (!rmTest(w.occLo, w.occHi, q)) ki.check = true;
            else
            {
                uint32 isRed = rmTest(w.redLo, w.redHi, q);
                if ((side == RED) == (isRed != 0))
                {
                    uint64 lo, hi; rmBit(q, lo, hi);
                    ki.sLo |= lo; ki.sHi |= hi;
                }
            }
        }
        else if (t == ADVISOR)
        {
            BB b = TBB(advisorAnyT[s]);
            if (rmTest(b.lo, b.hi, k)) ki.check = true;
            ki.pLo |= b.lo; ki.pHi |= b.hi;
        }
        else
        {
            BB b = TBB(pawnT[E][s]);
            if (rmTest(b.lo, b.hi, k)) ki.check = true;
            ki.pLo |= b.lo; ki.pHi |= b.hi;
        }
    }
}

// -------------------------------------------------------------------------
// targets of the stepping men (row-major, own men included)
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
// covered elephants stand on their start squares, where the unconfined targets are the xiangqi ones
XQ_HD FI BB elephantTargets(const XQWork &w, int s)
{
    BB t; t.lo = 0; t.hi = 0;
#pragma unroll
    for (int d = 0; d < 4; d++)
    {
        int eye = T8(elephantAnyEye[s][d]);
        if (!rmTest(w.occLo, w.occHi, eye))
        {
            BB b = TBB(elephantAnyT[s][d]);
            t.lo |= b.lo; t.hi |= b.hi;
        }
    }
    return t;
}

// -------------------------------------------------------------------------
// Legal move generation: sink(slot, from, to, covered) once per legal base move
// -------------------------------------------------------------------------
template <int side, typename Sink>
XQ_HD FI void emitBB(const XQWork &w, int slot, int from, uint64 lo, uint64 hi,
                     bool exact, bool isKing, bool dark, Sink &sink)
{
    while (lo)
    {
        int to = lsb64(lo);
        lo &= lo - 1;
        if (!exact || legalExact<side>(w, from, to, isKing)) sink(slot, from, to, dark);
    }
    while (hi)
    {
        int to = lsb64(hi) + 45;
        hi &= hi - 1;
        if (!exact || legalExact<side>(w, from, to, isKing)) sink(slot, from, to, dark);
    }
}

template <int side, typename Sink>
XQ_HD FI void emitLine(const XQWork &w, int slot, int from, int r, int c,
                       uint32 rankM, uint32 fileM, bool exact, bool dark, Sink &sink)
{
    int base = r * 9;
    while (rankM)
    {
        int to = base + lsb32(rankM);
        rankM &= rankM - 1;
        if (!exact || legalExact<side>(w, from, to, false)) sink(slot, from, to, dark);
    }
    while (fileM)
    {
        int to = lsb32(fileM) * 9 + c;
        fileM &= fileM - 1;
        if (!exact || legalExact<side>(w, from, to, false)) sink(slot, from, to, dark);
    }
}

// target squares of a non-slider of type t on s (advisor: covered ones stay in the palace)
template <int side>
XQ_HD FI BB stepTargets(const XQWork &w, int t, int s, bool dark)
{
    if (t == HORSE) return horseTargets(w, s);
    if (t == ELEPHANT) return elephantTargets(w, s);
    if (t == ADVISOR) return dark ? TBB(advisorT[s]) : TBB(advisorAnyT[s]);
    return TBB(pawnT[side][s]);
}

template <int side, typename Sink>
XQ_HD FI void generateLegal(const XQWork &w, Sink &sink)
{
    constexpr int OWN = side * 16;
    const uint64 oty = w.ty[side];
    KingInfo ki;
    analyzeKing<side>(w, ki);
    const bool all = ki.check;

    uint64 ownLo = (side == RED) ? w.redLo : (w.occLo & ~w.redLo);
    uint64 ownHi = (side == RED) ? w.redHi : (w.occHi & ~w.redHi);
    uint64 ownCLo = (side == RED) ? w.redCLo : (w.occCLo & ~w.redCLo);
    uint64 ownCHi = (side == RED) ? w.redCHi : (w.occCHi & ~w.redCHi);
    uint64 aLo = ~ownLo & ~ki.fLo, aHi = ~ownHi & ~ki.fHi;

    {
        int s = slotSq(w.w, OWN);
        BB t = TBB(kingT[s]);
        emitBB<side>(w, 0, s, t.lo & ~ownLo & ~ki.pLo, t.hi & ~ownHi & ~ki.pHi, false, true, false, sink);
    }
#pragma unroll
    for (int i = 1; i <= 15; i++)
    {
        int s = slotSq(w.w, OWN + i);
        if (s == SQ_NONE) continue;
        bool exact = all || rmTest(ki.sLo, ki.sHi, s);
        int code = slotCode(oty, i);
        bool dark = code == COVERED;
        int type = codeType(code, s);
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
            emitLine<side>(w, i, s, r, c, rm, fm, exact, dark, sink);
        }
        else
        {
            BB t = stepTargets<side>(w, type, s, dark);
            uint64 lo = exact ? (t.lo & ~ownLo) : (t.lo & aLo);
            uint64 hi = exact ? (t.hi & ~ownHi) : (t.hi & aHi);
            emitBB<side>(w, i, s, lo, hi, exact, false, dark, sink);
        }
    }
}

// Number of legal children: a covered man's move counts once per type in the bag
template <int side>
XQ_HD FI int countLegal(const XQWork &w)
{
    constexpr int OWN = side * 16;
    const uint64 oty = w.ty[side];
    const int nb = bagTypes(oty);
    KingInfo ki;
    analyzeKing<side>(w, ki);
    const bool all = ki.check;

    uint64 ownLo = (side == RED) ? w.redLo : (w.occLo & ~w.redLo);
    uint64 ownHi = (side == RED) ? w.redHi : (w.occHi & ~w.redHi);
    uint64 ownCLo = (side == RED) ? w.redCLo : (w.occCLo & ~w.redCLo);
    uint64 ownCHi = (side == RED) ? w.redCHi : (w.occCHi & ~w.redCHi);
    uint64 aLo = ~ownLo & ~ki.fLo, aHi = ~ownHi & ~ki.fHi;

    int n = 0;
    struct Counter
    {
        int *n; int nb;
        XQ_HD FI void operator()(int, int, int, bool dark) { *n += dark ? nb : 1; }
    } cnt{&n, nb};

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
        int code = slotCode(oty, i);
        bool dark = code == COVERED;
        int type = codeType(code, s);
        int wgt = dark ? nb : 1;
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
                emitLine<side>(w, i, s, r, c, rm, fm, true, dark, cnt);
            else
            {
                rm &= ~rankBits(ki.fLo, ki.fHi, r);
                fm &= ~fileBits(ki.fCLo, ki.fCHi, c);
                n += wgt * (popc32(rm) + popc32(fm));
            }
        }
        else
        {
            BB t = stepTargets<side>(w, type, s, dark);
            if (exact)
                emitBB<side>(w, i, s, t.lo & ~ownLo, t.hi & ~ownHi, true, false, dark, cnt);
            else
                n += wgt * (popc64(t.lo & aLo) + popc64(t.hi & aHi));
        }
    }
    return n;
}

// Move list: every child (a covered man's move once per type in the bag)
struct ListSink
{
    CMove *out; int n; uint64 ty;
    XQ_HD FI void operator()(int slot, int, int to, bool dark)
    {
        if (!dark) { out[n++] = CMove(slot, to, 0); return; }
#pragma unroll
        for (int t = 1; t <= 6; t++)
            if (bagCount(ty, t)) out[n++] = CMove(slot, to, t);
    }
};
template <int side>
XQ_HD FI int generateMoves(const XQWork &w, CMove *out)
{
    ListSink s{out, 0, w.ty[side]};
    generateLegal<side>(w, s);
    return s.n;
}

// JQ_REVEAL_SHORTCUT: count one revelation for all when the man lands outside revealZone. Exact
// (tests/test_jieqi.cpp checks it), but measured 8% SLOWER on the RTX 5070 (perft 6: 131 s vs 121 s,
// 2026-12-09): the extra table load and branches cost more than the saved counts. Off by default.
#ifndef JQ_REVEAL_SHORTCUT
#define JQ_REVEAL_SHORTCUT 0
#endif
// perft(2) of w (X to move) for the fused leaf kernel: collect X's base moves (one
// generateLegal instance), then make every child and count its children (one countLegal
// instance). A covered man's move gives one child per type in X's bag.
struct BaseSink
{
    CMove *out; int n;
    XQ_HD FI void operator()(int slot, int, int to, bool dark) { out[n++] = CMove(slot, to, dark ? 7 : 0); }
};
template <int X>
XQ_HD FI int perft2J(const XQWork &w)
{
    CMove base[MAX_BASE_MOVES];
    BaseSink bs{base, 0};
    generateLegal<X>(w, bs);
    const uint64 bag = w.ty[X];
    const int nb = bagTypes(bag);
    // Y's general: a man revealed outside revealZone[X][yk] changes none of Y's legal replies whatever
    // its type (it attacks no square the general stands on or steps to and pins nothing on its lines),
    // so the count of one revelation stands for all nb of them.
    const BB rz = TBB(revealZone[X][slotSq(w.w, (X ^ 1) * 16)]);
    int total = 0;
    for (int i = 0; i < bs.n; i++)
    {
        int slot = base[i].slot(), to = base[i].to();
        if (JQ_REVEAL_SHORTCUT && base[i].rev() && !rmTest(rz.lo, rz.hi, to))
        {
            int t = 1;
            while (!bagCount(bag, t)) t++;
            XQWork c = w;
            makeMove<X>(c, slot, to, t);
            total += nb * countLegal<X ^ 1>(c);
            continue;
        }
        int t = base[i].rev() ? 1 : 0;     // 7 = covered: try the bag types 1..6
        int tEnd = base[i].rev() ? 6 : 0;
        for (; t <= tEnd; t++)
        {
            if (t && !bagCount(bag, t)) continue;
            XQWork c = w;
            makeMove<X>(c, slot, to, t);
            total += countLegal<X ^ 1>(c);
        }
    }
    return total;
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
XQ_HD FI void makeMoveC(XQWork &w, int side, CMove m)
{
    if (side == RED) makeMove<RED>(w, m.slot(), m.to(), m.rev());
    else makeMove<BLACK>(w, m.slot(), m.to(), m.rev());
}

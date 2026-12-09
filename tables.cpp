// tables.cpp - builds the xiangqi lookup tables (host copy h_tables).
// perft_kernels.cu copies them to the device (g_tables).
#include "xq.h"

XQTables h_tables;

static bool onBoard(int r, int c) { return r >= 0 && r < 10 && c >= 0 && c < 9; }
static int sqOf(int r, int c) { return r * 9 + c; }
static bool inPalace(int r, int c) { return c >= 3 && c <= 5 && (r <= 2 || r >= 7); }

static void bbSet(BB &b, int s)
{
    if (s < 45) b.lo |= 1ULL << s; else b.hi |= 1ULL << (s - 45);
}

// slider line tables. len = 9 (rank) or 10 (file)
static uint16 rookLine(int len, int pos, uint32 occ)
{
    uint16 m = 0;
    for (int d = -1; d <= 1; d += 2)
        for (int x = pos + d; x >= 0 && x < len; x += d)
        {
            m |= 1 << x;
            if (occ & (1u << x)) break;
        }
    return m;
}
// squares a cannon attacks: beyond the first piece (screen), up to and including the next piece
static uint16 cannonAttackLine(int len, int pos, uint32 occ)
{
    uint16 m = 0;
    for (int d = -1; d <= 1; d += 2)
    {
        int x = pos + d;
        while (x >= 0 && x < len && !(occ & (1u << x))) x += d;
        for (x += d; x >= 0 && x < len; x += d)
        {
            m |= 1 << x;
            if (occ & (1u << x)) break;
        }
    }
    return m;
}
static uint16 cannonLine(int len, int pos, uint32 occ)
{
    uint16 m = 0;
    for (int d = -1; d <= 1; d += 2)
    {
        int x = pos + d;
        for (; x >= 0 && x < len; x += d)
        {
            if (occ & (1u << x)) break;     // screen
            m |= 1 << x;                    // quiet move
        }
        for (x += d; x >= 0 && x < len; x += d)
            if (occ & (1u << x)) { m |= 1 << x; break; }   // capture target
    }
    return m;
}

void initTables()
{
    XQTables &t = h_tables;
    memset(&t, 0, sizeof(t));

    for (int p = 0; p < 9; p++)
        for (uint32 o = 0; o < 512; o++)
        {
            t.rookRank[p][o] = rookLine(9, p, o);
            t.cannonRank[p][o] = cannonLine(9, p, o);
            t.cannonAtkRank[p][o] = cannonAttackLine(9, p, o);
        }
    for (int p = 0; p < 10; p++)
        for (uint32 o = 0; o < 1024; o++)
        {
            t.rookFile[p][o] = rookLine(10, p, o);
            t.cannonFile[p][o] = cannonLine(10, p, o);
            t.cannonAtkFile[p][o] = cannonAttackLine(10, p, o);
        }
    for (int a = 0; a < 9; a++)
        for (int b = 0; b < 9; b++)
        {
            uint16 m = 0;
            for (int x = (a < b ? a : b) + 1; x < (a < b ? b : a); x++) m |= 1 << x;
            t.between9[a][b] = m;
        }
    for (int a = 0; a < 10; a++)
        for (int b = 0; b < 10; b++)
        {
            uint16 m = 0;
            for (int x = (a < b ? a : b) + 1; x < (a < b ? b : a); x++) m |= 1 << x;
            t.between10[a][b] = m;
        }
    // spreadFile: bit r of a 10-bit mask -> square (r, 0) row-major
    for (uint32 m = 0; m < 1024; m++)
        for (int r = 0; r < 10; r++)
            if (m & (1u << r)) bbSet(t.spreadFile[m], sqOf(r, 0));
    // spreadRankC: bit c of a 9-bit mask -> square (0, c) column-major (index c*10)
    for (uint32 m = 0; m < 512; m++)
        for (int c = 0; c < 9; c++)
            if (m & (1u << c))
            {
                int idx = c < 5 ? c * 10 : (c - 5) * 10;
                if (c < 5) t.spreadRankC[m].lo |= 1ULL << idx;
                else       t.spreadRankC[m].hi |= 1ULL << idx;
            }

    memset(t.horseLegFor, SQ_NONE, sizeof(t.horseLegFor));
    for (int r = 0; r < 10; r++)
        for (int c = 0; c < 9; c++)
        {
            int s = sqOf(r, c);
            // king / advisor (palace only)
            if (inPalace(r, c))
            {
                const int kd[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
                for (auto &d : kd)
                {
                    int rr = r + d[0], cc = c + d[1];
                    if (onBoard(rr, cc) && inPalace(rr, cc) && ((rr <= 2) == (r <= 2)))
                        bbSet(t.kingT[s], sqOf(rr, cc));
                }
                const int ad[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
                for (auto &d : ad)
                {
                    int rr = r + d[0], cc = c + d[1];
                    if (onBoard(rr, cc) && inPalace(rr, cc) && ((rr <= 2) == (r <= 2)))
                        bbSet(t.advisorT[s], sqOf(rr, cc));
                }
            }
            // pawns
            if (r < 9) bbSet(t.pawnT[RED][s], sqOf(r + 1, c));
            if (r >= 5)
            {
                if (c > 0) bbSet(t.pawnT[RED][s], sqOf(r, c - 1));
                if (c < 8) bbSet(t.pawnT[RED][s], sqOf(r, c + 1));
            }
            if (r > 0) bbSet(t.pawnT[BLACK][s], sqOf(r - 1, c));
            if (r <= 4)
            {
                if (c > 0) bbSet(t.pawnT[BLACK][s], sqOf(r, c - 1));
                if (c < 8) bbSet(t.pawnT[BLACK][s], sqOf(r, c + 1));
            }
            // horses: leg d = 0 up, 1 down, 2 right, 3 left
            {
                const int legD[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
                for (int d = 0; d < 4; d++)
                {
                    int lr = r + legD[d][0], lc = c + legD[d][1];
                    t.horseLeg[s][d] = SQ_DUMMY;
                    if (!onBoard(lr, lc)) continue;
                    for (int side2 = -1; side2 <= 1; side2 += 2)
                    {
                        int tr, tc;
                        if (legD[d][0]) { tr = r + 2 * legD[d][0]; tc = c + side2; }
                        else            { tr = r + side2; tc = c + 2 * legD[d][1]; }
                        if (!onBoard(tr, tc)) continue;
                        bbSet(t.horseT[s][d], sqOf(tr, tc));
                        t.horseLeg[s][d] = (uint8)sqOf(lr, lc);
                        t.horseLegFor[s][sqOf(tr, tc)] = (uint8)sqOf(lr, lc);
                    }
                }
            }
            // elephants: eye d = 0 (+1,+1), 1 (+1,-1), 2 (-1,+1), 3 (-1,-1); no river crossing
            {
                const int ed[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
                for (int d = 0; d < 4; d++)
                {
                    int tr = r + 2 * ed[d][0], tc = c + 2 * ed[d][1];
                    t.elephantEye[s][d] = SQ_DUMMY;
                    if (!onBoard(tr, tc) || ((tr <= 4) != (r <= 4))) continue;
                    bbSet(t.elephantT[s][d], sqOf(tr, tc));
                    t.elephantEye[s][d] = (uint8)sqOf(r + ed[d][0], c + ed[d][1]);
                }
            }
        }

    // jieqi tables: unconfined advisors and elephants, start-square types
    memset(t.elephantEyeFor, SQ_NONE, sizeof(t.elephantEyeFor));
    memset(t.fakeType, KING, sizeof(t.fakeType));
    for (int r = 0; r < 10; r++)
        for (int c = 0; c < 9; c++)
        {
            int s = sqOf(r, c);
            const int ed[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
            for (int d = 0; d < 4; d++)
            {
                int ar = r + ed[d][0], ac = c + ed[d][1];
                if (onBoard(ar, ac)) bbSet(t.advisorAnyT[s], sqOf(ar, ac));
                int tr = r + 2 * ed[d][0], tc = c + 2 * ed[d][1];
                t.elephantAnyEye[s][d] = SQ_DUMMY;
                if (!onBoard(tr, tc)) continue;
                bbSet(t.elephantAnyT[s][d], sqOf(tr, tc));
                t.elephantAnyEye[s][d] = (uint8)sqOf(ar, ac);
                t.elephantEyeFor[s][sqOf(tr, tc)] = (uint8)sqOf(ar, ac);
            }
        }
    {
        // back rank R H E A K A E H R, cannons on b/h of the third rank, pawns on a c e g i of the fourth
        const int back[9] = {ROOK, HORSE, ELEPHANT, ADVISOR, KING, ADVISOR, ELEPHANT, HORSE, ROOK};
        for (int c = 0; c < 9; c++)
        {
            t.fakeType[sqOf(0, c)] = (uint8)back[c];
            t.fakeType[sqOf(9, c)] = (uint8)back[c];
        }
        for (int c = 1; c <= 7; c += 6) { t.fakeType[sqOf(2, c)] = CANNON; t.fakeType[sqOf(7, c)] = CANNON; }
        for (int c = 0; c < 9; c += 2) { t.fakeType[sqOf(3, c)] = PAWN; t.fakeType[sqOf(6, c)] = PAWN; }
    }

    // king zone tables (perft2Null)
    for (int k = 0; k < 90; k++)
    {
        BB z = t.kingT[k];
        bbSet(z, k);
        t.zone[k] = z;
        uint16 rows = 0, cols = 0;
        for (int q = 0; q < 90; q++)
        {
            bool in = q < 45 ? ((z.lo >> q) & 1) : ((z.hi >> (q - 45)) & 1);
            if (in) { rows |= 1 << (q / 9); cols |= 1 << (q % 9); }
        }
        t.zoneRows[k] = rows;
        t.zoneCols[k] = cols;
        for (int q = 0; q < 90; q++)
        {
            if (((rows >> (q / 9)) & 1) || ((cols >> (q % 9)) & 1)) bbSet(t.zoneLines[k], q);
            BB hall = {0, 0};
            for (int d = 0; d < 4; d++) { hall.lo |= t.horseT[q][d].lo; hall.hi |= t.horseT[q][d].hi; }
            if ((hall.lo & z.lo) | (hall.hi & z.hi)) bbSet(t.horseZone[k], q);
            for (int sd = 0; sd < 2; sd++)
                if ((t.pawnT[sd][q].lo & z.lo) | (t.pawnT[sd][q].hi & z.hi)) bbSet(t.pawnZone[sd][k], q);
        }
        // jieqi revealZone: lines through the zone (rook, cannon, also pins on k), horse / unconfined
        // elephant / unconfined advisor / pawn reach of a zone square
        for (int sd = 0; sd < 2; sd++)
        {
            BB rz = t.zoneLines[k];
            rz.lo |= t.horseZone[k].lo | t.pawnZone[sd][k].lo;
            rz.hi |= t.horseZone[k].hi | t.pawnZone[sd][k].hi;
            for (int q = 0; q < 90; q++)
            {
                BB e = t.advisorAnyT[q];
                for (int d = 0; d < 4; d++) { e.lo |= t.elephantAnyT[q][d].lo; e.hi |= t.elephantAnyT[q][d].hi; }
                if ((e.lo & z.lo) | (e.hi & z.hi)) bbSet(rz, q);
            }
            t.revealZone[sd][k] = rz;
        }
    }
}

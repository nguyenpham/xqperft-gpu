// util.cpp - FEN reader, printers.
#include "utils.h"
#include <stdio.h>
#include <ctype.h>

static int typeOfChar(char ch)
{
    switch (tolower(ch))
    {
    case 'k': return KING;
    case 'a': return ADVISOR;
    case 'b': case 'e': return ELEPHANT;
    case 'n': case 'h': return HORSE;
    case 'r': return ROOK;
    case 'c': return CANNON;
    case 'p': return PAWN;
    }
    return -1;
}
static const char *TYPE_CHARS = "kaehrcp";

#ifdef JIEQI
// Jieqi FEN: the xiangqi letters for revealed men, X / x for a covered man (it must stand on a
// start square of its side; it moves as the piece of that square). "startpos" = all covered.
// Optional bag field after the side, e.g. "A2E2H2R2C2P5/a2e2h2r2c2p5" (default: the full set
// minus the revealed men on the board, i.e. no revealed man has been captured). Needs the
// tables (fakeType): initTables() is called first.
bool readFEN(const char *fen, XQPos *pos, int *side, std::string *err)
{
    initTables();
    uint8 b[32];
    memset(b, SQ_NONE, sizeof(b));
    uint64 ty[2] = {0, 0};
    int next[2] = {1, 1};
    int revealed[2][7] = {};
    int row = 9, col = 0, i = 0;
    for (; fen[i] && fen[i] != ' '; i++)
    {
        char ch = fen[i];
        if (ch == '/') { row--; col = 0; if (row < 0) { *err = "too many ranks"; return false; } continue; }
        if (ch >= '1' && ch <= '9') { col += ch - '0'; continue; }
        if (col > 8) { *err = "rank too long"; return false; }
        int sd = isupper((unsigned char)ch) ? RED : BLACK;
        int sq = row * 9 + col;
        int code;
        if (tolower(ch) == 'x')
        {
            int fr = sd == RED ? row : 9 - row;
            int ft = h_tables.fakeType[sq];
            bool start = (fr == 0 && ft != KING) || (fr == 2 && ft == CANNON) || (fr == 3 && ft == PAWN);
            if (!start) { *err = "covered man not on a start square of its side"; return false; }
            code = COVERED;
        }
        else
        {
            code = typeOfChar(ch);
            if (code < 0) { *err = std::string("bad piece char ") + ch; return false; }
            if (code != KING) revealed[sd][code]++;
        }
        int slot;
        if (code == KING)
        {
            if (b[sd * 16] != SQ_NONE) { *err = "two kings"; return false; }
            slot = 0;
        }
        else
        {
            if (next[sd] > 15) { *err = "more than 16 men of a side"; return false; }
            slot = next[sd]++;
            ty[sd] |= (uint64)code << (3 * slot);
        }
        b[sd * 16 + slot] = (uint8)sq;
        col++;
    }
    if (row != 0) { *err = "need 10 ranks"; return false; }
    while (fen[i] == ' ') i++;
    *side = (fen[i] == 'b' || fen[i] == 'B') ? BLACK : RED;
    if (fen[i]) i++;
    while (fen[i] == ' ') i++;
    const int full[7] = {0, 2, 2, 2, 2, 2, 5};
    int bag[2][7];
    for (int sd = 0; sd < 2; sd++)
        for (int t = 1; t <= 6; t++)
        {
            bag[sd][t] = full[t] - revealed[sd][t];
            if (bag[sd][t] < 0) bag[sd][t] = 0;
        }
    // explicit bag field: letters with counts, e.g. A2E2H2R2C2P5/a2e2h2r2c2p5
    if (fen[i] && strchr("AEHRCPBNaehrcpbn", fen[i]) && isdigit((unsigned char)fen[i + 1]))
    {
        for (int sd = 0; sd < 2; sd++) for (int t = 1; t <= 6; t++) bag[sd][t] = 0;
        for (; fen[i] && fen[i] != ' '; i++)
        {
            if (fen[i] == '/') continue;
            int t = typeOfChar(fen[i]);
            if (t <= 0 || !isdigit((unsigned char)fen[i + 1])) { *err = "bad bag field"; return false; }
            bag[isupper((unsigned char)fen[i]) ? RED : BLACK][t] = fen[i + 1] - '0';
            i++;
        }
    }
    for (int sd = 0; sd < 2; sd++)
        for (int t = 1; t <= 6; t++)
        {
            if (bag[sd][t] > full[t]) { *err = "bag count too large"; return false; }
            ty[sd] |= (uint64)bag[sd][t] << bagShift(t);
        }
    for (int sd = 0; sd < 2; sd++)
    {
        int k = b[sd * 16];
        if (k == SQ_NONE) { *err = "missing king"; return false; }
        int r = k / 9, c = k % 9;
        bool pal = c >= 3 && c <= 5 && (sd == RED ? r <= 2 : r >= 7);
        if (!pal) { *err = "king outside its palace"; return false; }
    }
    memcpy(pos->w, b, 32);
    pos->ty[0] = ty[0];
    pos->ty[1] = ty[1];
    return true;
}
#else
bool readFEN(const char *fen, XQPos *pos, int *side, std::string *err)
{
    uint8 b[32];
    memset(b, SQ_NONE, sizeof(b));
    // first free slot per type
    const int firstSlot[NUM_TYPES] = {0, 1, 3, 5, 7, 9, 11};
    const int lastSlot[NUM_TYPES]  = {0, 2, 4, 6, 8, 10, 15};
    int next[2][NUM_TYPES];
    for (int s = 0; s < 2; s++)
        for (int t = 0; t < NUM_TYPES; t++) next[s][t] = firstSlot[t];

    int row = 9, col = 0, i = 0;
    for (; fen[i] && fen[i] != ' '; i++)
    {
        char ch = fen[i];
        if (ch == '/') { row--; col = 0; if (row < 0) { *err = "too many ranks"; return false; } continue; }
        if (ch >= '1' && ch <= '9') { col += ch - '0'; continue; }
        int t = typeOfChar(ch);
        if (t < 0) { *err = std::string("bad piece char ") + ch; return false; }
        if (col > 8) { *err = "rank too long"; return false; }
        int sd = isupper((unsigned char)ch) ? RED : BLACK;
        if (next[sd][t] > lastSlot[t]) { *err = std::string("too many pieces of type ") + ch; return false; }
        b[sd * 16 + next[sd][t]++] = (uint8)(row * 9 + col);
        col++;
    }
    if (row != 0) { *err = "need 10 ranks"; return false; }
    while (fen[i] == ' ') i++;
    *side = (fen[i] == 'b' || fen[i] == 'B') ? BLACK : RED;
    for (int sd = 0; sd < 2; sd++)
    {
        int k = b[sd * 16];
        if (k == SQ_NONE) { *err = "missing king"; return false; }
        int r = k / 9, c = k % 9;
        bool pal = c >= 3 && c <= 5 && (sd == RED ? r <= 2 : r >= 7);
        if (!pal) { *err = "king outside its palace"; return false; }
    }
    memcpy(pos->w, b, 32);
    return true;
}

#endif

std::string squareName(int s)
{
    char buf[4] = {(char)('a' + s % 9), (char)('0' + s / 9), 0};
    return buf;
}

std::string moveName(const XQPos &pos, int side, CMove m)
{
    int from = slotSq(pos.w, side * 16 + m.slot());
#ifdef JIEQI
    if (m.rev()) return squareName(from) + squareName(m.to()) + "=" + (char)toupper(TYPE_CHARS[m.rev()]);
#endif
    return squareName(from) + squareName(m.to());
}

void printBoard(const XQPos &pos, int side)
{
    char board[90];
    memset(board, '.', sizeof(board));
    for (int i = 0; i < 32; i++)
    {
        int s = slotSq(pos.w, i);
        if (s == SQ_NONE) continue;
#ifdef JIEQI
        int code = slotCode(pos.ty[i >> 4], i & 15);
        char ch = code == COVERED ? 'x' : TYPE_CHARS[code];
#else
        char ch = TYPE_CHARS[slotType(i & 15)];
#endif
        board[s] = i < 16 ? (char)toupper(ch) : ch;
    }
    for (int r = 9; r >= 0; r--)
    {
        printf("  %d ", r);
        for (int c = 0; c < 9; c++) printf(" %c", board[r * 9 + c]);
        printf("\n");
    }
    printf("     a b c d e f g h i    %s to move\n", side == RED ? "Red" : "Black");
#ifdef JIEQI
    for (int sd = 0; sd < 2; sd++)
    {
        printf("  %s bag:", sd == RED ? "Red  " : "Black");
        for (int t = 1; t <= 6; t++) printf(" %c%d", TYPE_CHARS[t], bagCount(pos.ty[sd], t));
        printf("\n");
    }
#endif
}

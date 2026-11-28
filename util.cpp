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

std::string squareName(int s)
{
    char buf[4] = {(char)('a' + s % 9), (char)('0' + s / 9), 0};
    return buf;
}

std::string moveName(const XQPos &pos, int side, CMove m)
{
    int from = slotSq(pos.w, side * 16 + m.slot());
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
        char ch = TYPE_CHARS[slotType(i & 15)];
        board[s] = i < 16 ? (char)toupper(ch) : ch;
    }
    for (int r = 9; r >= 0; r--)
    {
        printf("  %d ", r);
        for (int c = 0; c < 9; c++) printf(" %c", board[r * 9 + c]);
        printf("\n");
    }
    printf("     a b c d e f g h i    %s to move\n", side == RED ? "Red" : "Black");
}

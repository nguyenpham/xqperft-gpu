#pragma once
// utils.h - FEN reading, move / board printing, timer.
#include <chrono>
#include <string>
#include "xq.h"

// Reads a xiangqi FEN. Piece letters: K king, A advisor, B or E elephant,
// N or H horse, R rook, C cannon, P pawn (upper case Red, lower case Black).
// Side: 'w' or 'r' = Red, 'b' = Black. Returns false (with a message) if the
// FEN is malformed or cannot be held in the fixed slot layout (more than
// 1 king / 2 advisors / 2 elephants / 2 horses / 2 rooks / 2 cannons /
// 5 pawns per side) or a king is missing / outside its palace.
bool readFEN(const char *fen, XQPos *pos, int *side, std::string *err);

std::string squareName(int s);                          // "a0".."i9"
std::string moveName(const XQPos &pos, int side, CMove m);  // "h2e2"
void printBoard(const XQPos &pos, int side);

class Timer
{
public:
    void start() { mStart = std::chrono::steady_clock::now(); }
    void stop()  { mStop  = std::chrono::steady_clock::now(); }
    double elapsed() const { return std::chrono::duration<double>(mStop - mStart).count(); }
    double sinceStart() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - mStart).count(); }
private:
    std::chrono::steady_clock::time_point mStart, mStop;
};

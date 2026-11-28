// zobrist.cpp - deterministic Zobrist keys (splitmix64).
#include "zobrist.h"

ZobristKeys h_zob[2];

static uint64 splitmix64(uint64 &x)
{
    uint64 z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

void initZobrist()
{
    const uint64 seeds[2] = {0x5851F42D4C957F2DULL, 0x2545F4914F6CDD1DULL};
    for (int set = 0; set < 2; set++)
    {
        uint64 x = seeds[set];
        for (int sd = 0; sd < 2; sd++)
            for (int t = 0; t < NUM_TYPES; t++)
                for (int s = 0; s < 90; s++)
                    h_zob[set].piece[sd][t][s] = splitmix64(x);
        h_zob[set].sideToMove = splitmix64(x);
    }
}

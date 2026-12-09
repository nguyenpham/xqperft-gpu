// zobrist.cpp - deterministic Zobrist keys (splitmix64).
#include "zobrist.h"

ZobristKeys h_zob[2];
uint64 g_zobristSeed = 0;   // -seed: xored into both key-set seeds (0 = the original keys)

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
        // -seed N gives an entirely different set of keys, so the TT indexes and the 128-bit
        // verification keys differ: a run with another seed checks a result against hash collisions.
        uint64 x = seeds[set] ^ (g_zobristSeed * 0xD1B54A32D192ED03ULL);
        for (int sd = 0; sd < 2; sd++)
            for (int t = 0; t < NUM_CODES; t++)
                for (int s = 0; s < 90; s++)
                    h_zob[set].piece[sd][t][s] = splitmix64(x);
        h_zob[set].sideToMove = splitmix64(x);
#ifdef JIEQI
        for (int sd = 0; sd < 2; sd++)
            for (int t = 0; t < 7; t++)
                for (int n = 0; n < 8; n++)
                    h_zob[set].bag[sd][t][n] = splitmix64(x);
#endif
    }
}

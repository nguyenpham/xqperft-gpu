#pragma once
// switches.h - compile-time settings.

// threads per block for the move generation kernels (tuned on the RTX 5070, see docs/tuning.md)
#ifndef BLOCK_SIZE
#define BLOCK_SIZE 128
#endif
// minimum resident blocks per SM requested from the compiler (caps registers per thread)
#ifndef MIN_BLOCKS_PER_MP
#define MIN_BLOCKS_PER_MP 4
#endif

// cap of the BFS arena (positions/moves of the GPU breadth-first levels)
#define PREALLOCATED_MEMORY_SIZE (16 * 1024 * 1024 * 1024ull)

// fused leaf: perft(2) with null-move reuse for harmless moves (xq.h perft2Null)
#ifndef USE_NULL_LEAF
#define USE_NULL_LEAF 1
#endif

// TT probe/store of remaining-depth-2 positions inside the fused leaf kernel
#define HASH_IN_LEAF_KERNEL 1

// verbose diagnostics: GPU call counts/times, host TT hit rates, fill levels
#ifndef VERBOSE_LOGGING
#define VERBOSE_LOGGING 1
#endif

# xqperft-gpu: design notes

xqperft-gpu computes xiangqi (Chinese chess) perft on an NVIDIA GPU. It is a port of
Ankan Banerjee's chess program [perft_gpu_2026](https://github.com/ankan-ban/perft_gpu_2026)
(MIT): the GPU framework (host-driven breadth-first search, merge-path load balancing, fused
2-ply leaf kernel, transposition tables, BFS dedup, upsweep, lossless host tables) is kept, and
the chess board, move generator and hashing are replaced by xiangqi ones written for the GPU.
This file explains every part; the README has usage and results.

## 1. What is counted

Perft(n) = number of leaf nodes of the legal-move tree of depth n. A move is legal if afterwards
the mover's king is not attacked and the two kings do not face each other on an open file
("flying general"). No repetition, perpetual check/chase or 60-move rules: they depend on the
game history, and every published xiangqi perft (CPW, NhatMinh, Pikafish, Fairy-Stockfish)
leaves them out. Only node counts are computed (NhatMinh also counts checks, captures and mates).

## 2. Board representation

Squares `s = row * 9 + col`, row 0 = Red's back rank (the *last* rank of a FEN), col 0 = file a.

### 2.1 Stored position: `XQPos`, 32 bytes

A piece list: byte *i* is the square of piece slot *i*, `0xFF` once captured. Slots 0-15 are Red,
16-31 Black; inside a side the slot fixes the type (xiangqi has no promotion):

| slot | 0 | 1-2 | 3-4 | 5-6 | 7-8 | 9-10 | 11-15 |
|---|---|---|---|---|---|---|---|
| piece | king | advisors | elephants | horses | rooks | cannons | pawns |

32 bytes is a power of two (one aligned 2x16-byte load per position in the BFS arrays) and half
of what four 90-bit bitboards would take. FENs with more pieces of a type than slots (impossible
in a real game) are refused.

### 2.2 Working position: `XQWork`, registers only

The piece list plus four 90-bit bitboards, each two `uint64`:

* occupancy and Red pieces **row-major**: rows 0-4 in `.lo` bits 0-44, rows 5-9 in `.hi`. Splitting
  at the river keeps every rank inside one word, so a rank's 9-bit occupancy is one shift and mask;
* the same two **column-major** (index `col*10+row`; files 0-4 in `.lo`, 5-8 in `.hi`), so a file's
  10-bit occupancy is also one shift and mask.

`loadWork` builds them from the piece list once per GPU thread; `makeMove` updates them
incrementally (two bits per bitboard). The captured enemy piece is found branch-free: a byte-wise
compare (`__vcmpeq4`) of the enemy words with the destination square gives `0xFF` in the captured
slot's byte, and OR-ing that mask into the word marks the slot captured.

A move (`CMove`, 16 bits) is the destination square and the mover's slot; the from-square is read
from the board. Every hot loop over slots is fully unrolled, so slot indexes are compile-time
constants and the piece list stays in registers (dynamic indexing would push it to local memory).

## 3. Move generation (`xq.h`)

* **Rooks and cannons** use line tables indexed by position on the line and the line's occupancy:
  `rookRank[col][occ9]`, `rookFile[row][occ10]` (reachable squares including the first piece),
  `cannonRank/File` (quiet squares before the screen, plus the first piece after it), and
  `cannonAtkRank/File` (squares a cannon *attacks*: beyond the screen up to and including the next
  piece, empty or not). About 90 KB of `uint16`, no magic multiplication. Move counts of a slider
  are popcounts of the masks minus own pieces, in line space.
* **Horses / elephants**: per square and leg (eye) direction, a target bitboard and the leg (eye)
  square; a direction contributes when its leg (eye) square is empty. Elephants never cross the
  river, advisors and kings stay in the palace (tables only contain those targets).
* **Pawns**: per side and square, forward plus sideways once over the river.

### 3.1 Legality without make/unmake

`analyzeKing` looks at the side to move's king once per position:

* **check**: an enemy rook/king (file) with nothing between, a cannon with exactly one piece
  between, a horse with a free leg, a pawn next to the king;
* **sensitive pieces S**: our piece that is the only one between the king and an enemy rook or the
  enemy king (pin, flying general), either of our pieces when exactly two pieces stand between the
  king and an enemy cannon, and our piece on the leg of an enemy horse aimed at the king;
* **forbidden squares F**: the empty squares between the king and an enemy cannon with nothing in
  between (a piece moved there would become the cannon's screen);
* **palace attacks P**: every enemy attack on our palace, computed with our king *removed* from the
  occupancy (so a king stepping away along an attacker's line is still caught).

Then, not in check: a piece not in S is legal on every pseudo-legal target outside F (counted with
popcount); a piece in S gets an exact test (occupancy after the move, captured piece ignored, then
"is the king attacked?"); king moves are legal on targets outside P. In check: every non-king move
gets the exact test, king moves still use P. Captures need no special case: the captured square
stays occupied, so no line or leg changes except at the from-square.

The rules above were checked exhaustively against the CPW numbers (11 positions to depth 9 on the
GPU, depth 6 on the CPU test `tests/test_movegen.cpp`).

### 3.2 perft(2) with null-move reuse (`perft2Null`)

The fused leaf computes perft(2) of a position P (side X to move, Y replies):
perft2(P) = sum over X's moves m of N(P+m), N = Y's legal move count. For a *harmless* m,
N(P+m) = N0, the count of Y's moves in P with X passing, so all harmless moves together cost one
count. A move is harmful (counted exactly) if it captures, is a king move, starts or ends on:
a Y rook segment (rays up to and including the first piece), a Y cannon segment (rays up to and
including the second piece), a Y horse leg or elephant eye, Y's king zone (king square and the
squares it can step to), a full rank/file through the zone holding an X rook, X cannon or (file)
the X king, or the leg of an X horse aimed at the zone; or is an X horse/pawn move from or to a
square that can attack the zone, or an X rook/cannon move from or to a rank/file through the zone.
Everything else changes neither Y's pseudo-legal moves nor any attack on Y's king zone. The idea
is perft_gpu_2026's `USE_FUSED_NULLMOVE_COUNT`; the xiangqi conditions are new. In the start
position about a third of the moves are harmless (2-5% faster on the GPU, 1.8x on the CPU).

## 4. GPU search (`perft_kernels.cu`) - from perft_gpu_2026

For a subtree of `d` plies (`d` <= launch depth) the host drives a breadth-first search:

1. `makemove_and_count_moves_kernel`: one thread per move of the current level: load the parent,
   make the move, write the child, count its moves. In TT mode also update the hash and probe the
   device TT of the child's remaining depth; a hit is not expanded.
2. Dedup (TT mode): identical positions inside the level (canonical hash, section 5) are expanded
   once; duplicates are redirected to the original and get its count in the upsweep.
3. CUB inclusive prefix sum of the move counts, merge-path interval expand (child -> parent index,
   load balanced), `generate_moves_kernel` (moves staged in shared memory for coalesced writes).
4. The last two plies: `fused_2level_leaf_kernel`: one thread per move of the last BFS level: make
   it, probe the leaf TT (remaining depth 2), on a miss compute perft(2) with `perft2Null`.
5. Upsweep (TT mode): per-thread leaf counts are summed into their parents level by level, TT hits
   added, every level stored in the device TT of its remaining depth.

Above the launch depth the host recurses on the CPU with lossless chained host TTs (one per
remaining depth; nothing is ever evicted) and calls the GPU for each subtree. A GPU call that runs
out of BFS memory returns "OOM", the host recurses one ply deeper instead and lowers the launch
depth (results of a failed call are never used).

### Checkpoint (`-progress`, `-ckply`, `-stop`)

Start perft 12 takes days, so a stop (reboot, power cut, driver reset, or the owner needing the GPU)
must not lose it. With `-progress <file>` every finished unit is appended to the file as
`<depth> <move ply 1> [<move ply 2>] <count> ok` (opened, written, flushed and closed per line).
Units are the root moves and, with `-ckply 2` (the default since 2026-12-01), every reply to a root
move: in the start position about 2,000 of them, each a perft 10 for perft 12 (a few minutes), so a
hard stop loses at most a few minutes. When a depth starts, the lines of that depth are read back;
those units are not searched again, and their count is put into the host TT of the remaining depth,
so the mirror twin of a finished unit is still free. Safety:

* a line without the trailing `ok` (cut while being written) is ignored, never read as a smaller count;
* the first line `#fen <fen>` ties the file to its position; a file of another position is refused;
* old files (root lines `<depth> <move> <count>`, before 2026-12-01) are still read;
* the counts do not depend on the hash keys or TT sizes, so a run can be resumed with other `-seed`,
  `-htt`, `-dtt` values.

`-stop <file>`: before each new unit the program looks for the file and, if it is there, exits with
code 3 (nothing lost). The TTs are not saved, so a resumed run rebuilds them (slower for a while).
Tested 2026-12-01 on start perft 9 (-ckply 2): stopped after 7 root moves and 184 ply-2 units,
a half-written line added by hand, resumed: same total 352,226,653,990,275 and the cut line ignored.

### Tree mode (`-tree K`), as NhatMinh's perft

NhatMinh's perft (`perft_createInitList`) first builds the tree of the first plies, keeps every
position once (mirror images merged) with the list of root moves leading to it, counts each unique
position once and adds the counts up by multiplicity. `-tree K` does the same here:

1. The K-ply tree is walked on the CPU. Each position at ply K gets a key: its exact board (90 squares,
   piece colour + type) and side to move; the key of its mirror image too, and the smaller one is used.
   No hash: two paths share a unit only when their boards are equal. (The slot layout is not used: two
   rooks that changed places give different slots but the same board.)
2. Units are the unique positions in the order they are first reached (deterministic for a FEN and K).
   Each holds its number of paths per root move.
3. Each unit is counted once (`perft_cpu_recurse`, depth - K: CPU recursion with the host TTs, GPU subtrees
   below the launch depth), so the TTs still merge deeper transpositions inside a run.
4. Total = sum of count x paths (128 bits); the root-move table comes from the per-root paths.

With `-progress`, every finished unit is one line `<depth> t<K> <index> <board hash> <count> ok` (file
kept open, flushed per line). On a restart the finished units are read back and never counted again,
whatever the TT state: with the ply checkpoint (`-ckply`), a position reached by two root moves was found
again only through the TT, which is empty after a restart. The board hash (FNV-1a of the unit's key) guards
the index: a line that does not match the unit at its index is refused. `-stop` is looked at every 10 s.

Start position (exact, mirrors merged):

| K | paths | unique positions | share counted |
|---:|---:|---:|---:|
| 1 | 44 | 23 | 52.3 % |
| 2 | 1,920 | 962 | 50.1 % |
| 3 | 79,666 | 21,161 | 26.6 % |
| 4 | 3,290,240 | 461,460 | 14.0 % |

Within one run the host TTs already merge the same positions (lossless, never evicted, up to their size),
so tree mode does not make a single uninterrupted run much faster; it makes the merge exact and keeps it
across stops and restarts, and keeps it when a TT is full (new entries are dropped then). Tiny units are
slow (one GPU call each): K should leave units of at least perft 7-8 (perft 12: K = 4, units of perft 8).
Checked: start perft 7 and 8 with K = 1, 2, 3 give the known counts; K = 4 (perft 7) with a stop and a resume: see results.md §4.

### Other hash keys (`-seed`)

`-seed N` xors `N * 0xD1B54A32D192ED03` into the two splitmix64 seeds of the Zobrist key sets, so
every TT index and every 64-bit check key changes. A result found again with another seed (and
other TT sizes, so other slots and other replacement) cannot be the work of a hash collision of
the first run, unless both collide to the same total.

### Fix made in the port

perft_gpu_2026 allocates the leaf count buffer even when the last BFS level is empty. My first
port skipped it, which also skipped the upsweep: when every position of a level was a TT hit (or a
duplicate) the call returned 0 instead of the sum of the TT hits. Chess rarely produces that,
xiangqi (high transposition rate) did: start perft 9 was 0.03% low. Found by bisecting the TT
parts with the `-nodedup`, `-noleaftt`, `-nobfstt` debug switches; now the upsweep always runs.

## 5. Hashing and symmetry (`zobrist.h`)

128-bit Zobrist keys (two independent 64-bit sets, splitmix64 from fixed seeds) per side, type and
square, plus side to move. Device TT entries are perft_gpu_2026's 16-byte XOR-locked entries
(index from `lo`, 64-bit check `hi^lo` xored with the count); host TTs are lossless chains.

**Mirror symmetry.** Xiangqi is symmetric under the left-right mirror (file a <-> i), so
perft(P) = perft(mirror(P)). Every position carries two hashes, of itself and of its mirror image
(`HashPair`, updated incrementally with mirrored squares). TT probes/stores and the BFS dedup use
the smaller one, so a position and its mirror image share one entry. The start position is
symmetric and its tree is full of mirror pairs: this halved the time of start perft 8 (5.2 s ->
2.5 s) and perft 9. (The colour-flip symmetry does not help inside one tree: a position and its
colour-flipped twin have different side to move at the same ply parity.)

## 6. Memory on the RTX 5070 (12 GB)

* BFS buffer: 30% of VRAM (`-bfs`), enough for launch depth 7 (about 0.8 GB peak at the start
  position; launch depth 8 would need ~40x more).
* Device TTs: 95% of the remaining VRAM (`-dtt`): 40% for the leaf table TT[2] (`-leaftt`), the
  rest split evenly over TT[3..LD-1].
* Host TTs: lossless, for remaining depths LD..max, sized ~ branching^(max-d) (`-htt`; default half
  of the free RAM; the runs here use 10 GB to stay within the PC's ~15 GB rule for one job).

## 7. Files

| File | |
|---|---|
| `xq.h` | board, tables (declarations), make move, attack test, legality analysis, move generation and counting, `perft2Null` |
| `tables.cpp` | builds the tables |
| `zobrist.h/.cpp` | keys, hash, mirror hash |
| `tt.h` | device and host transposition tables (from perft_gpu_2026) |
| `perft_kernels.cu` | kernels, host-driven BFS, device table copies |
| `launcher.cpp/.h` | GPU init, TT allocation, CPU recursion, CPU-only perft |
| `main.cpp` | command line |
| `util.cpp`, `utils.h` | FEN reader, printing, timer |
| `uint128.h` | 128-bit totals (perft 12 of the start position exceeds 2^64) |
| `tests/test_movegen.cpp` | CPU test of the move generator against CPW (depth 5-6) |
| `tests/check.py`, `tests/cpw_perft.json` | GPU test on the 11 CPW positions |
| `build.cmd` | build (nvcc + MSVC) |

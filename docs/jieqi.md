# Jieqi perft on the GPU (`jqperft_gpu`)

Jieqi (揭棋, "uncovering chess") is xiangqi with every man except the generals face down. The
same program counts it: build with `-DJIEQI` (`build-jieqi.cmd` -> `bin\jqperft_gpu.exe`); the
xiangqi build (`build.cmd` -> `bin\xqperft_gpu.exe`) is unchanged. Written 2026-12-09 on the
owner's order: "modify the current program Perft GPU for xiangqi to support jieqi. Reference and
compare with MinhTri for Perft and Jieqi code."

## 1. Rules and what is counted

The rules and the perft definition are MinhTri's (Dark Bolt, github.com/nguyenpham/MinhTri,
`docs/27-the-jieqi-rules-core.md`, `MinhTri/src/perft.h` `jieqi_perft`), so the numbers can be
compared:

* Every man except the general starts **covered** on its xiangqi start square. A covered man
  moves as the piece whose start square it stands on (its *fake* type): a covered man on d0 moves
  as an advisor, inside the palace, to e1 only.
* The move of a covered man **reveals it on arrival** as a type drawn from its side's **bag**.
  The bag starts with 2 advisors, 2 elephants, 2 horses, 2 rooks, 2 cannons and 5 pawns, and
  loses a man of a type only when that type is revealed: capturing a covered man changes no bag.
* Revealed advisors and elephants are **not confined**: an advisor steps one diagonal anywhere,
  an elephant crosses the river (its eye still blocks). A revealed pawn moves forward from any
  square (a pawn can be revealed on its own back ranks) and sideways once across the river.
  The generals stay in their palaces; facing generals is illegal; no repetition rules.
* **Perft**: a move of a covered man is a chance node. It counts **one child per type still in
  the mover's bag** (count > 0), each revelation once, however many men of that type are left
  (MinhTri: "counting distinct outcomes rather than weighting by bag size ... makes the number a
  combinatorial property of the rules rather than of the probabilities"). From the start position,
  depth 1 is 43 covered moves x 6 types + 1 general move = 259.

Pikafish's `jieqi` branch is no reference: its perft never reveals (MinhTri docs/27 §2).

## 2. Implementation (`jq.h`)

`xq.h` includes `jq.h` at its end when `JIEQI` is defined and leaves out its own position, move
and move generation; the tables, bit helpers, the GPU framework (`perft_kernels.cu`), the host
recursion, tree mode, checkpoints and TTs (`launcher.cpp`) are shared. The calls that differ go
through one function in both games, `playMove<side>(w, move, hashPair*)` (make the move and
update the hash pair).

* **Position (`XQPos`, 48 bytes)**: `w[8]` = square of each of the 32 slots (as xiangqi, `0xFF`
  = captured) and `ty[2]`, per side: 3 bits per slot, the code of the man (0 king .. 6 pawn,
  **7 = covered**, its type then being `fakeType[square]`), and the bag in bits 48-60 (2 bits per
  type for advisor, elephant, horse, rook, cannon, 3 bits for pawns). Slots are not typed (the
  xiangqi build fixes a type per slot; here a slot's type changes when the man is revealed); slot
  0 is the general.
* **Move (`CMove`, 16 bits)**: destination, slot, and the **revealed type** (bits 11-13, 0 = not
  covered). The move list holds one entry per child: a covered man's move once per bag type. So
  the breadth-first GPU levels, dedup and TTs work on real (determined) positions only.
* **Hash**: Zobrist key per (side, code 0-7, square), plus a key per (side, type, bag count) and
  the side to move; the mirror hash as in xiangqi (jieqi is left-right symmetric: the fake types
  of mirrored start squares are equal), so mirror positions share TT entries.
* **Legality**: the xiangqi king analysis (check, pinned "sensitive" men, cannon-screen squares),
  but looping over the 16 enemy slots with run-time types, because any man can attack the general
  once revealed: an advisor from a diagonal square, an elephant through its eye (an own man on the
  eye is sensitive, like a horse leg), a pawn from any square. General moves are tested exactly.
  The revealed type never changes the legality of the move itself (only the mover's own general
  matters, and the revealed man does not attack it).
* **Counting**: `countLegal` counts a covered man's moves times the number of types in the bag
  (bulk counting at the last ply). The fused 2-ply leaf kernel (`perft2J`) makes every child
  (each revelation) and counts its children; the xiangqi null-move leaf trick is not used.

## 3. Checks

* `tests/test_jieqi.cpp` (CPU, MSVC: `cl /O2 /EHsc /std:c++17 /DJIEQI /I.. test_jieqi.cpp
  ..\tables.cpp ..\util.cpp ..\zobrist.cpp`): start perft 1-4 = MinhTri, and **541,963 positions**
  of 3,000 random games where the fast generator (list length and bulk count) equals a brute-force
  generator written in the test from the rules on a 90-square array (pseudo moves of every man,
  make, scan every enemy man for an attack on the general), and the incrementally updated hash
  pair equals the one computed from scratch. ALL OK (2026-12-09).
* GPU, start position (RTX 5070, 2026-12-09, perft 12 paused for the test):

| depth | jieqi perft | time | check |
|---|---|---|---|
| 1 | 259 | | = MinhTri |
| 2 | 66,462 | | = MinhTri |
| 3 | 13,862,869 | 0.007 s | = MinhTri |
| 4 | 2,873,631,606 | 0.03 s | = MinhTri, = CPU test |
| 5 | 484,683,489,113 | 1.25 s (4.6 s without TT) | = MinhTri and BanksiaBK (MinhTri: 1,019 s on 8 threads of an M1 Pro) |
| 6 | **81,428,610,249,163** | 121 s | new; same with Zobrist seed 0 and seed 7 and other TT sizes |
| 7 | **11,512,177,671,139,336** | ~5 h | new 2026-12-21 (section 4); same with seed 7 and other TT sizes |

The GPU kernels of the jieqi build use 128 registers and spill (the run-time-typed king analysis
is inlined at every legality test); about 670 G nodes/s at perft 6 with TTs. Faster kernels are
possible (a per-side attack summary instead of the 16-slot loop) but were not needed for the
24-hour run.

## 4. The long run: perft 7

First set up with a 24-hour budget (owner: "After Perft 12, start Jieqi Perft for start position as far
as it can within 24 hours"), then to the end of perft 8 (owner: "setup to complete Perft 8 jieqi"), and
finally to perft 7 (owner, 2026-12-09: "Do Perft 7 instead", after perft 8 was estimated at 2-3 months).

`runs/runjq.py` (v3), hidden task **"jqperft start 7"** (also at logon), waits until the perft 12 check
run says DONE (`runs/run12v-status.txt`), then runs

```
bin\jqperft_gpu.exe startpos 7 -from 1 -ld 5 -htt 6000 -progress runs\jq-start.progress -stop runs\STOP-JQ
```

with no time limit. Every finished root move and reply (-ckply 2) is checkpointed; stop by creating
`runs\STOP-JQ`, resume by deleting it and running the task. The governor (`perftgov.py` v4, task
"xqperft governor") watches this run after perft 12 with the same memory rules (stop under 6 GB
available, resume after 10 minutes with 16 GB). Host TT size: `runs\htt-jq.txt` (default 6000 MB).
Log `runs\jq-start.log`, status `runs
unjq-status.txt` (last line ends in DONE when perft 7 is done).

Expected time: a 15-minute perft 7 sample with v1 (2026-12-09) took ~300 s per root move (7.4e13 nodes
each, ~250 G nodes/s), so perft 7 ~ 18-20 hours; v2 (section 5) is 7% faster: **about 17-18 hours**.
Perft 8 (~3e18) would take 2-3 months on one RTX 5070 and is not run.

**Result: perft 7 = 11,512,177,671,139,336** (2026-12-21 09:20). The task started on its own at 04:06 when
the perft 12 check run finished (its waiting driver had been killed on 2026-12-19 and was started again
2026-12-20 19:36; owner 2026-12-20: "After finishing Perft 12, do Perft for jieqi within 3 days"). The
governor stopped it once, 06:14-06:26, when another job's test generation left 4.9 GB free; the checkpoints
kept every finished unit. Total about 5 hours, not 17-18: the 2026-12-09 sample's first root moves were
among the biggest (average per root move 4.4e13 nodes, not 7.4e13). Last part: 10,430 s, 20,270 GPU calls,
6.0e10 leaf threads (leaf TT hits 33.4 %), 6.5e8 BFS positions (TT hits 44.3 %), peak BFS memory 133 MB,
no out-of-memory fallback. Log `runs\jq-start.log`.

Check run (as for perft 6 and xiangqi perft 12): `-seed 7 -htt 4000 -leaftt 0.30`, progress
`runs\jq-start-seed7.progress`, log `runs\jq-start-seed7.log`, stop file `runs\STOP-JQ7`; started
2026-12-21 10:50, ended 14:42: **11,512,177,671,139,336, SAME** (14,328 s, depth 7 only, so with cold tables).
Perft 8 (~1.4e18, ~25 days) is not run.

`JQ_REVEAL_SHORTCUT` (jq.h): in the leaf, a covered man revealed outside `revealZone[X][general]`
(no type could attack the general's squares or pin on its lines) gives the same reply count for
every type, so one count could stand for all. Exact (checked by the CPU test on 541,963 positions),
but 8% slower on the GPU (perft 6: 131 s against 121 s), so it is off.

## 5. Speed-ups (owner 2026-12-09: "Do 2", speed up before the perft 8 run)

Perft 6 of the start position, RTX 5070, -htt 4000, perft 12 paused (same count 81,428,610,249,163 every time):

| version | time | note |
|---|---:|---|
| v1 (first release) | 121.1 s | general moves each tested with `kingAttacked` |
| v1 + revealZone shortcut | 130.8 s | exact, slower: `JQ_REVEAL_SHORTCUT` 0 |
| v2, palace map, MIN_BLOCKS_PER_MP 4 | 115.5 s | `analyzeKing` builds P = enemy attacks on the palace with the general removed; general moves = popcount, no exact test |
| **v2, MIN_BLOCKS_PER_MP 3** | **112.4 s** | 168 registers, few spills: **7% faster than v1**, now the default (`build-jieqi.cmd`) |
| v2, MIN_BLOCKS_PER_MP 2 | 146.9 s | 255 registers, too few warps |

The palace map v2 is checked by `tests/test_jieqi.cpp` (541,963 positions, all OK; perft 1-4 = MinhTri).

# Perft of the start positions: chess, xiangqi, jieqi

Owner 2026-12-09: "make a comparison Perft of start positions for chess, xiangqi and jieqi".
Perft(n) = number of leaf nodes of the legal-move tree of depth n from the start position
(no repetition / 50- or 60-move rules in any of the three).

## 1. The numbers

| depth | chess | xiangqi | jieqi |
|---:|---:|---:|---:|
| 1 | 20 | 44 | 259 |
| 2 | 400 | 1,920 | 66,462 |
| 3 | 8,902 | 79,666 | 13,862,869 |
| 4 | 197,281 | 3,290,240 | 2,873,631,606 |
| 5 | 4,865,609 | 133,312,995 | 484,683,489,113 |
| 6 | 119,060,324 | 5,392,831,844 | 81,428,610,249,163 |
| 7 | 3,195,901,860 | 217,154,523,878 | (running, see §4) |
| 8 | 84,998,978,956 | 8,737,663,095,907 | (running, see §4) |
| 9 | 2,439,530,234,167 | 352,226,653,990,275 | |
| 10 | 69,352,859,712,417 | 14,187,549,274,751,861 | |
| 11 | 2,097,651,003,696,806 | 574,296,285,263,222,597 | |
| 12 | 62,854,969,236,701,747 | 23,220,714,593,053,620,970 | |
| 13 | 1,981,066,775,000,396,239 | | |
| 14 | 61,885,021,521,585,529,237 | | |
| 15 | 2,015,099,950,053,364,471,960 | | |

Sources:
* **Chess**: Chessprogramming wiki, *Perft Results* (read 2026-12-09). Perft 10-13 by Steven
  Edwards (program Symbolic, 2011-2012), perft 14 (2016) and 15 (2017) by Ankan Banerjee (GPU).
* **Xiangqi**: depths 1-10 = Chessprogramming wiki, *Chinese Chess Perft Results* (Patrice Duhamel
  2013, Nguyen Pham 2026); perft 10 also by this program (801 s) and NhatMinh. Perft 11 and 12 are
  this program's (xqperft-gpu, RTX 5070): perft 11 counted twice with different hash keys
  (2026-11-29, 2026-12-01); perft 12 counted 2026-12-01..08, its check run with other hash keys
  and table sizes is running (every unit equal so far).
* **Jieqi**: this program's jieqi build (`bin\jqperft_gpu.exe`, docs/jieqi.md), MinhTri's rules and
  definition (a covered man's move counts once per type still in its bag). Depths 1-5 equal MinhTri
  and BanksiaBK (MinhTri docs/30 §5); perft 6 is new (2026-12-09, the same with two hash key sets).

## 2. Growth per ply (perft(n) / perft(n-1))

| ply | chess | xiangqi | jieqi |
|---:|---:|---:|---:|
| 1 | 20.0 | 44.0 | 259.0 |
| 2 | 20.0 | 43.6 | 256.6 |
| 3 | 22.3 | 41.5 | 208.6 |
| 4 | 22.2 | 41.3 | 207.3 |
| 5 | 24.7 | 40.5 | 168.7 |
| 6 | 24.5 | 40.5 | 168.0 |
| 7 | 26.8 | 40.3 | |
| 8 | 26.6 | 40.2 | |
| 9 | 28.7 | 40.3 | |
| 10 | 28.4 | 40.3 | |
| 11 | 30.2 | 40.5 | |
| 12 | 30.0 | 40.4 | |
| 13 | 31.5 | | |
| 14 | 31.2 | | |
| 15 | 32.6 | | |

* **Chess** opens up as the game goes on: the branching factor *grows*, from 20 to about 33 by
  ply 15 (pieces leave the back rank, lines open).
* **Xiangqi** starts with more than twice as many moves (44: rooks, horses and cannons are mobile
  from the start) and stays almost constant at about **40 per ply** for 12 plies: its pieces are
  already developed, and exchanges and open files roughly balance.
* **Jieqi** is in a different class: **259 children at ply 1** (43 moves of covered men x 6
  possible revelations + 1 general move). The factor *falls* in steps of two plies (one move of
  each side): 257 -> 208 -> 168. Each pair of plies reveals one more man per side, so fewer moves
  come off covered squares and the bags hold fewer types; the factor tends towards xiangqi's 40 as
  the board uncovers (with unconfined advisors / elephants and pawns on any rank, revealed jieqi
  positions have somewhat more moves than xiangqi ones).

## 3. Size at equal depth

| depth | xiangqi / chess | jieqi / xiangqi | jieqi / chess |
|---:|---:|---:|---:|
| 1 | 2.2 | 5.9 | 13 |
| 2 | 4.8 | 35 | 166 |
| 3 | 8.9 | 174 | 1,557 |
| 4 | 16.7 | 873 | 14,566 |
| 5 | 27.4 | 3,636 | 99,614 |
| 6 | 45.3 | 15,099 | 683,927 |

Roughly: **one ply of jieqi is about five plies of chess** in count. Jieqi perft 6 (8.1e13) is
larger than chess perft 9 (2.4e12) and xiangqi perft 8 (8.7e12), and close to chess perft 10
(6.9e13). Every chess number of depth n is passed by xiangqi at depth ~0.7 n.

Effort: chess perft 15 (2.0e21) and xiangqi perft 12 (2.3e19) both needed GPUs and days; jieqi
perft 8 (expected ~1.5e18) is of the same order (§4).

## 4. Jieqi perft 7 and 8 (running)

Extrapolating the two-ply steps (257, 208, 168, next ~140-150) gives perft 7 ~ 1.9e16 and perft 8
~ 3e18. A 15-minute sample of perft 7 on the RTX 5070 (2026-12-09, perft 12 paused) finished 3 of
the 259 root moves, about 7.4e13 nodes each in about 300 s (~250 G nodes/s with the tables):
**perft 7 ~ 18-20 hours, perft 8 ~ 2-4 months** at this speed (far more than xiangqi perft 12,
because jieqi's revelations make far fewer transpositions: the tables hit ~45% against xiangqi's
much higher rates). The run is set up to go to the end of perft 8 (`runs/runjq.py`, task "jqperft
start 8"): it starts on its own when the perft 12 check run is done (about 2026-12-12), computes
depths 1..8 with checkpoints (every root move and every reply to one), and is stopped / resumed by
the memory governor like perft 12. This table is updated when they finish.

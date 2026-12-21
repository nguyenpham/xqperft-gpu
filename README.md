# xqperft-gpu

Xiangqi (Chinese chess) [perft](https://www.chessprogramming.org/Chinese_Chess_Perft_Results)
on an NVIDIA GPU (CUDA). A port of Ankan Banerjee's chess program
[perft_gpu_2026](https://github.com/ankan-ban/perft_gpu_2026) (MIT) with a xiangqi move generator
written for the GPU, mirror-symmetric hashing and a xiangqi version of its null-move leaf trick.
How it works: [docs/design.md](docs/design.md).

**Start position perft 10 = 14,187,549,274,751,861 in 13.4 minutes on one RTX 5070**
(the CPW value; NhatMinh, multi-threaded with hash, needed 1 day 19 hours on a Mac for it).

## Results (PhamPC: RTX 5070 12 GB, Ryzen 9 9950X3D, 32 GB)

All 11 positions of the CPW page agree with the published node counts at every depth to 9
(`tests/check.py`), the start position to 10.

| Start position | Nodes | Time | Notes |
|---|---|---|---|
| perft 7 | 217,154,523,878 | 0.15 s (1.25 s without TT) | |
| perft 8 | 8,737,663,095,907 | 2.5 s | |
| perft 9 | 352,226,653,990,275 | 38 s | |
| perft 10 | 14,187,549,274,751,861 | 801 s | = CPW, = NhatMinh |
| perft 11 | **574,296,285,263,222,597** | 16,758 s (4 h 39 min) | new (CPW stops at 10); root moves add up, mirror pairs equal; same with other hash keys (`-seed 11`, 2026-12-01) |
| perft 12 | **23,220,714,593,053,620,970** | 337,764 s of GPU run time (this session's part; resumed units excluded), 2026-12-01 to 2026-12-08 | new; tree mode `-tree 4`, 461,460 units; **confirmed 2026-12-21** by a check run with other hash keys (`-seed 12`) and TT sizes (`runs/run12v.py`): SAME |

Raw move generation (no transposition tables): about 175 G nodes/s (start perft 7).
Times are with `-ld 7 -htt 10000`, depths 1..n computed in one run (the tables of a depth help the
next one). Comparison with NhatMinh and the deep run: see `docs/results.md`.

## Jieqi

The same program counts **jieqi** (揭棋, covered men revealed on their first move) when built with
`-DJIEQI` (`build-jieqi.cmd` -> `bin\jqperft_gpu.exe`), with MinhTri's rules and perft definition (a
covered man's move counts once per type still in its bag). Start position: perft 1-5 = MinhTri
(259, 66,462, 13,862,869, 2,873,631,606, 484,683,489,113; perft 5 in 1.25 s on the GPU against 17
minutes for MinhTri on 8 Mac threads), **perft 6 = 81,428,610,249,163** in 121 s (new, same with two
hash key sets), **perft 7 = 11,512,177,671,139,336** (2026-12-21, about 5 h; the same with other hash
keys and TT sizes). Perft 8 (~1.4e18) would take ~25 days and is not run. Details:
[docs/jieqi.md](docs/jieqi.md). Chess / xiangqi / jieqi start-position perft compared:
[docs/compare-chess-xiangqi-jieqi.md](docs/compare-chess-xiangqi-jieqi.md).

## Usage

```
xqperft_gpu [<fen>|startpos] <depth> [options]
  -from <d>     first depth (default 1; depths from..depth are printed)
  -progress <f> checkpoint file: every finished root move and every finished reply to a
                root move is appended; on a restart with the same file they are read
                back, not searched again
  -ckply <n>    checkpoint plies (default 2; 1 = root moves only)
  -stop <f>     exit cleanly before the next checkpoint unit when this file exists (exit code 3)
  -tree <k>     tree mode (as NhatMinh): build the k-ply tree, merge every ply-k position with its
                transpositions and mirror (exact board compare), count each unique one once and
                multiply by its paths; with -progress, one checkpoint line per unique position
  -seed <n>     other Zobrist keys (default 0): check a result against hash collisions
  -divide       counts of every root move at the last depth
  -nott         no transposition tables (raw move generation)
  -dtt <MB>     device TT budget (default 95% of the free VRAM after the BFS buffer)
  -htt <MB>     host TT budget (default half of the free RAM)
  -bfs <MB>     GPU BFS buffer (default 30% of VRAM with TT, 90% without)
  -leaftt <f>   share of the device TT budget for the leaf table (default 0.40)
  -ld <n>       launch depth (GPU subtree depth; default auto, 7 is best on a 12 GB card)
  -cpu          CPU only
  -nodedup / -noleaftt / -nobfstt   debug: turn off one TT mechanism
```

FEN letters: K/k king, A advisor, B or E elephant, N or H horse, R rook, C cannon, P pawn;
side `w`/`r` = Red, `b` = Black. Example:

```
bin\xqperft_gpu.exe startpos 10 -ld 7 -htt 10000
bin\xqperft_gpu.exe "r1ea1a3/4kh3/2h1e4/pHp1p1p1p/4c4/6P2/P1P2R2P/1CcC5/9/2EAKAE2 w - - 0 1" 8
```

For depths >= 9 a progress line is printed after every root move, from 11 on also after every
reply to a root move. For runs of days use `-progress` (and `-stop`): `runs/run11v12.py` (the
scheduled task "xqperft 11 verify + 12") can be stopped at any time (create `runs/STOP`, end the
task, or reboot) and run again: it continues from the last finished unit, about 2,000 units of a
few minutes each for perft 12 (the time printed covers only the new part). See docs/design.md.

## Build (Windows)

Needs the CUDA toolkit (13.x; here NVIDIA's pip wheels, see `build.cmd`) and MSVC 2022.

```
build.cmd                        rem -> bin\xqperft_gpu.exe (sm_120 = Blackwell)
set ARCH=sm_89 & build.cmd       rem other GPUs
python -I tests\check.py bin\xqperft_gpu.exe 8     rem 11 CPW positions
```

CPU-only move generator test: `g++ -O2 -std=c++17 tests/test_movegen.cpp tables.cpp util.cpp`
then `test_movegen 5` (or `test_movegen 6 n` to test the null-move leaf).

## Credits and licence

GPU framework from perft_gpu_2026 by Ankan Banerjee (MIT, `LICENSE.perft_gpu_2026`). Xiangqi
part by Nguyen Pham, MIT (`LICENSE`). Reference numbers: the Chess Programming Wiki page above
(computed with NhatMinh / Pikafish).

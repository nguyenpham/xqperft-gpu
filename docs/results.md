# Results: start position perft 1-11 (PhamPC, 2026-11-29)

PC: RTX 5070 12 GB (Blackwell, sm_120, 48 SMs), Ryzen 9 9950X3D, 32 GB. Command:
`bin\xqperft_gpu.exe startpos 11 -ld 7 -htt 10000` (depths 1..11 in one run, launch depth 7, 10 GB host tables).
Full log: [run-start11.log](run-start11.log).

## 1. xqperft-gpu

| Depth | Nodes | Time | Nodes/s | CPW |
|---|---:|---:|---:|---|
| 7 | 217,154,523,878 | 0.15 s | 1.4 T | = |
| 8 | 8,737,663,095,907 | 2.5 s | 3.5 T | = |
| 9 | 352,226,653,990,275 | 37.9 s | 9.3 T | = |
| 10 | 14,187,549,274,751,861 | 800.9 s (13.3 min) | 17.7 T | = |
| **11** | **574,296,285,263,222,597** | **16,758 s (4 h 39 min)** | 34.3 T | not published |

Depth 11 is new: the CPW page stops at 10. How much it can be trusted:

* every published number (11 CPW positions to depth 9, the start position to 10) is matched by the same program,
  with the same transposition tables, in the same run;
* the 44 root moves below add up to the total, and every pair of mirror-image root moves (a0a1 / i0i1,
  b0c2 / h0g2, ...) has exactly the same count;
* a second run with other Zobrist keys and other TT sizes gives the same total (2026-12-01, §4). A TT collision would change the
  total slightly; the 128-bit keys (64-bit index, 64-bit check per entry) make that very unlikely, not
  impossible, and a second run with other keys rules it out.

Perft 11 / perft 10: 40.5x the nodes, 20.9x the time (the tables help more with depth). Perft 12 (~2.3e19 nodes)
would take ~3.5-4 days at that rate. The owner first decided not to run it (2026-11-29), then asked for it
after the perft 11 check (2026-12-01, §4).

**Perft 12 = 23,220,714,593,053,620,970** (2.32e19), finished 2026-12-08 01:16 in tree mode (`-tree 4`, 461,460
units, `-htt 3000`, later 8000), stopped and resumed several times. The sum is the program's own 128-bit total. It was
repeated with other hash keys and TT sizes (check run below, SAME, 2026-12-21); no outside value exists to compare it with. The log
lines of the root moves it holds are mirror-consistent (a mirror pair gives equal counts).

**Check run** (owner 2026-12-08: *"Re run Perft 12 with GPU, using different hash and hash size to verify"*):
`runs/run12v.py`, task "xqperft 12 verify", started 2026-12-08 06:2x. Other Zobrist keys (`-seed 12`), host TT
5000 MB (first run 3000, 8000 before 2026-12-03), leaf TT share 0.30 (first run 0.40). Same `-tree 4`, so the
461,460 per-unit counts in `runs/start12-seed12.progress` can be compared one by one with `start12-tree4.progress`
if the totals differ. Expected 4-5 days. Stopped and resumed by the memory governor (`perftgov.py` v3) as before.

**Result (2026-12-21 04:04): SAME.** The check run gives **23,220,714,593,053,620,970**, equal to the first run, so
perft 12 is confirmed with other Zobrist keys and other TT sizes. It ran 2026-12-08 to 2026-12-21 with many stops
(GPU holds for other jobs, a governor that died on 2026-12-19 and was restarted 2026-12-20 09:02 at 89.6 %); the
last session took 68,484 s for its part. Status line in `runs/run12v-status.txt`, log `runs/start12-seed12.log`.

GPU stats of the depth-11 iteration: 461,076 GPU calls (subtrees of 7 plies), 1.79e12 leaf threads (leaf TT hits
39.9 %), 9.05e10 BFS positions (TT hits 29.6 %), the leaf kernel 96 % of GPU time, peak BFS memory 1.27 GB, no
out-of-memory fallback; host tables 47.0 % hits, 0.5 M entries.

## 2. NhatMinh (CPU, multi-threaded with hash)

NhatMinh's perft (scratch build with perft on, 28 threads, x86-64-bmi2), run on the same PC at the same time as
the GPU run. It counts nodes, checks, captures and mates, so it does more work per node than xqperft-gpu.

| Depth | NhatMinh, 28 threads | xqperft-gpu | GPU speed-up |
|---|---:|---:|---:|
| 7 | 5 s | 0.15 s | 33x |
| 8 | 2 min 01 s | 2.5 s | 48x |
| 9 | 57 min | 37.9 s | 90x |
| 10 | stopped by the owner after 14 h at 43 % (2,894,086 of 6,675,729 subtasks); ~32 h projected (the Mac needed 1 day 19 h) | 13.3 min | ~145x (projected) |

NhatMinh's nodes, checks, captures and mates agree with CPW to depth 9. Its perft 10 was stopped by the owner on 2026-11-29 at 19:10, 43 % done after 14 h, so it has no result.

## 3. Perft 11 divide (root moves, Red)

| # | Move | Nodes |
|---:|---|---:|
| 1 | e0e1 | 13,758,536,661,882,578 |
| 2 | d0e1 | 13,294,050,711,931,763 |
| 3 | f0e1 | 13,294,050,711,931,763 |
| 4 | c0a2 | 11,854,870,612,630,393 |
| 5 | c0e2 | 10,178,829,412,086,025 |
| 6 | g0e2 | 10,178,829,412,086,025 |
| 7 | g0i2 | 11,854,870,612,630,393 |
| 8 | b0a2 | 11,815,219,315,249,103 |
| 9 | b0c2 | 11,085,837,528,771,121 |
| 10 | h0g2 | 11,085,837,528,771,121 |
| 11 | h0i2 | 11,815,219,315,249,103 |
| 12 | a0a1 | 27,635,296,727,113,152 |
| 13 | a0a2 | 13,219,451,867,552,347 |
| 14 | i0i1 | 27,635,296,727,113,152 |
| 15 | i0i2 | 13,219,451,867,552,347 |
| 16 | b2a2 | 9,662,974,668,783,910 |
| 17 | b2c2 | 10,668,157,584,153,237 |
| 18 | b2d2 | 16,660,685,541,086,847 |
| 19 | b2e2 | 8,804,886,322,568,368 |
| 20 | b2f2 | 15,267,429,157,245,503 |
| 21 | b2g2 | 8,928,060,494,848,725 |
| 22 | b2b1 | 15,776,311,331,351,810 |
| 23 | b2b3 | 10,262,348,024,495,768 |
| 24 | b2b4 | 16,257,879,460,807,102 |
| 25 | b2b5 | 15,083,690,102,865,905 |
| 26 | b2b6 | 9,301,536,356,962,226 |
| 27 | b2b9 | 7,810,129,040,572,880 |
| 28 | h2c2 | 8,928,060,494,848,725 |
| 29 | h2d2 | 15,267,429,157,245,503 |
| 30 | h2e2 | 8,804,886,322,568,368 |
| 31 | h2f2 | 16,660,685,541,086,847 |
| 32 | h2g2 | 10,668,157,584,153,237 |
| 33 | h2i2 | 9,662,974,668,783,910 |
| 34 | h2h1 | 15,776,311,331,351,810 |
| 35 | h2h3 | 10,262,348,024,495,768 |
| 36 | h2h4 | 16,257,879,460,807,102 |
| 37 | h2h5 | 15,083,690,102,865,905 |
| 38 | h2h6 | 9,301,536,356,962,226 |
| 39 | h2h9 | 7,810,129,040,572,880 |
| 40 | a3a4 | 15,992,389,741,502,885 |
| 41 | c3c4 | 13,812,948,959,478,444 |
| 42 | e3e4 | 13,791,782,677,224,991 |
| 43 | g3g4 | 13,812,948,959,478,444 |
| 44 | i3i4 | 15,992,389,741,502,885 |
| | **total** | **574,296,285,263,222,597** |

## 4. Perft 11 with other hash keys, then perft 12 (started 2026-12-01)

The owner (2026-12-01): "Do Perft 11 with different hash to verify then do Perft 12. Make sure Perft 12 store
middle calculation thus it can stop and resume at anytime". Driver `runs/run11v12.py`, scheduled task
"xqperft 11 verify + 12" (hidden, normal user), status `runs/run11v12-status.txt`:

1. `xqperft_gpu startpos 11 -from 11 -ld 7 -seed 11 -htt 6000 -leaftt 0.30 -progress runs/start11-seed11.progress`:
   other Zobrist keys, a smaller host TT (3.5 GB TT[7] instead of 7 GB) and another device leaf share than the
   first run. Log `runs/start11-seed11.log`. Result: **574,296,285,263,222,597 in 16,595 s, the same** (ended 19:21).
2. Only if the two totals are equal: `xqperft_gpu startpos 12 -from 12 -ld 7 -tree 4 -htt 8000 -progress
   runs/start12-tree4.progress`, log `runs/start12.log`. Tree mode (design.md): the owner, the same day, "Make
   sure to not calculate redundantly. In Nhatminh Perft, it builds a small tree first and check to save any
   redundant one": every ply-4 position is counted once (461,460 of 3,290,240 paths), and each one is a
   checkpoint line. Stop with `runs/STOP` (or end the task, or reboot), resume by deleting `runs/STOP` and
   running the task again.

   **Shared PC (2026-12-02).** Perft 12 holds ~17 GB of host memory. With the Felicity xiangqi 2-0 generation
   (~21 GB) the 31 GB PC paged: the generator ran at 1% CPU. Owner: "Stop Perft whenever you need any resources
   from it, resume it only when possible". Stopped cleanly 14:53 (86,042 of 461,460 units, 18.6%, saved).
   `runs/perftgov.py` (hidden task "xqperft governor", also at logon) resumes it (deletes `runs/STOP`, starts the
   task) once no heavy job (Felicity tools, zippy, nhatminh) has run for 10 min and 22 GB are available, and stops
   it again if a heavy job runs with under 4 GB available. Log `runs/perftgov-status.txt`.

   **Small mode (2026-12-03).** Owner: "continue Perft 12 ... run only if it is able, not serious affect other
   running programs". The GPU is used by nothing else, so perft 12 now runs beside the Felicity 2-0 cut with a
   smaller host table: `runs/htt12.txt` = 3000 (MB, read by `run11v12.py`; Host TT[7] 64 M entries = 1792 MB
   instead of 7168 MB, ~2-3 GB host memory in all). The host tables only cache counted subtrees, so this changes
   the speed, not the count; the resume keeps every finished unit. Governor v2: resumes once at least 16 GB has
   been available for 10 min (heavy jobs or not), stops when under 6 GB is available (the 2-0 cut's check pool
   starts a check only above 6 GB). Resumed 13:26 at unit 86,041; first rate ~0.5 unit/s (ETA ~220 h, slower:
   smaller table and the CPU busy with the cut; the GPU at ~18%). The cut's make times were unchanged
   (1.86 G-cell endgames in 89-90 s, as before).

Test of tree mode with a stop (2026-12-01, while the perft 11 check shared the GPU): start perft 7 with
`-tree 4` (461,460 units of perft 3), stopped by the stop file after 31,267 units, a half-written line added by hand,
resumed: 31,267 units read back, the cut line ignored, total 217,154,523,878 (= CPW).

## Perft 12 of the other wiki positions (2026-12-21, running)

Owner 2026-12-21: *"After completing Jieqi Perft, do following tasks mostly on GPU: calculate Perft GPU 12 for all
xiangqi positions but the first one at https://chessprogramming.org/Chinese_Chess_Perft_Results"*.

Positions 2-11 of that page (FENs and depths 1-10 copied into `runs/runpos.py`). Before the run, depths 1-6 of all ten
were counted with `bin\xqperft_gpu.exe <fen> 6 -from 1`: all equal to the wiki. The run uses `bin\xqperft_gpu_tree.exe` (the build with `-progress` and `-stop`; the plain build refused the options at the first start, 14:44, fixed 14:46). The driver `runs/runpos.py` (task
"xqperft positions 12", hidden, normal user) starts when the jieqi perft 7 check run has ended and counts each position
`-from 1` to 12 (`-ld 7 -htt 6000`, checkpoints `runs\pos<N>-12.progress`, stop file `runs\STOP-POS`), smallest
first (9, 7, 8, 6, 4, 11, 10, 5, 3, 2). Depths 1-10 are compared with the wiki on the way; perft 11 and 12 are new.
Status `runs/runpos-status.txt`, logs `runs/pos<N>-12.log`. The memory governor (`perftgov.py` v7) watches it.
Results are added here as positions finish. Position 3 finished 2026-12-23 11:01 (resumed three times from its
checkpoint after HOLD-GPU / STOP-POS pauses: the resumes read the saved units back, nothing was recounted). Position 2,
the largest, started 11:01.

| position | perft 11 | perft 12 | time (11 / 12) | depths 1-10 vs wiki |
|---:|---:|---:|---|---|
| 9 | 16,553,263,279,424 | 231,858,110,973,172 | 11 s / 73 s | all equal |
| 7 | 137,297,505,551,611 | 2,089,905,859,689,687 | 18 s / 206 s | all equal |
| 8 | 396,973,293,353,889 | 8,719,834,550,470,063 | 36 s / 320 s | all equal |
| 6 | 499,837,796,666,219 | 12,235,221,305,705,854 | 46 s / 419 s | all equal |
| 4 | 772,345,699,926,359 | 16,629,236,677,989,128 | 70 s / 532 s | all equal |
| 11 | 5,126,406,509,896,569 | 185,641,758,528,975,915 | 626 s / 10,803 s | all equal |
| 10 | 10,146,250,132,646,366 | 302,686,472,354,748,886 | 1,362 s / 15,361 s | all equal |
| 5 | 11,862,729,137,256,032 | 405,088,265,852,183,609 | 1,100 s / 19,039 s | all equal |
| 3 | 17,194,311,401,309,852 | 610,155,580,622,647,759 | 2,726 s / ≈ 23,000 s (four sittings, paused for NhatMinh training and RAM; 5,695 s in the last) | all equal |

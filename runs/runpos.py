r"""
runpos.py (2026-12-21): owner: "After completing Jieqi Perft, do following tasks mostly on GPU: calculate Perft GPU 12
for all xiangqi positions but the first one at https://chessprogramming.org/Chinese_Chess_Perft_Results".

Positions 2-11 of the Chessprogramming wiki page (read 2026-12-21; the page gives depths 1-10 for each, by Maksim
Korzh and Nguyen Pham). For each position, smallest tree first, one process:
    bin\xqperft_gpu_tree.exe "<fen>" 12 -from 1 -ld 7 -htt 6000 -progress runs\pos<N>-12.progress -stop runs\STOP-POS
so depths 1..12 are printed. Depths 1..10 are compared with the wiki (a check of every position before the new
depths 11 and 12 count). Checkpoints: every finished root move and reply (-ckply 2) goes to the .progress file and is
read back on a restart.

1. Waits until the jieqi perft 7 check run has ended (no jqperft_gpu process and "Perft(07)" in
   runs\jq-start-seed7.log, or no jqperft_gpu process for 10 minutes). Both want the whole GPU.
2. Runs the positions in order. Stop: create runs\STOP-POS (the run exits at its next checkpoint, this driver too).
   Resume: delete it and run the task "xqperft positions 12" again; finished positions are skipped (their log has
   Perft(12)), the one in progress resumes from its .progress file.
3. The memory governor (perftgov.py v7, task "xqperft governor") stops / resumes it by the same rules as perft 12.
Logs runs\pos<N>-12.log, status runs\runpos-status.txt (last line "... DONE" when all ten are done).
"""
import os, re, subprocess, time

D = r'C:\bsg\xqperft-gpu'
RUNS = os.path.join(D, 'runs')
BIN = os.path.join(D, 'bin', 'xqperft_gpu_tree.exe')   # the build with -progress / -stop (plain xqperft_gpu.exe has no checkpoints)
STOP = os.path.join(RUNS, 'STOP-POS')
STATUS = os.path.join(RUNS, 'runpos-status.txt')
JQLOG = os.path.join(RUNS, 'jq-start-seed7.log')
DEPTH = 12

# number: (fen, wiki perft 1..10)
POS = {
    2: ('r1ea1a3/4kh3/2h1e4/pHp1p1p1p/4c4/6P2/P1P2R2P/1CcC5/9/2EAKAE2 w - - 0 1',
        [38, 1128, 43929, 1339047, 53112976, 1663640378, 66742966316, 2142014636456, 86413551364229,
         2830006985783112]),
    3: ('1ceak4/9/h2a5/2p1p3p/5cp2/2h2H3/6PCP/3AE4/2C6/3A1K1H1 w - - 0 1',
        [7, 281, 8620, 326201, 10369923, 380156340, 12345505147, 445309747371, 14614113572802,
         521995912658933]),
    4: ('5a3/3k5/3aR4/9/5r3/5h3/9/3A1A3/5K3/2EC2E2 w - - 0 1',
        [25, 424, 9850, 202884, 4739553, 100055401, 2447759037, 52307997357, 1343160831754, 28838171664689]),
    5: ('CRH1k1e2/3ca4/4ea3/9/2hr5/9/9/4E4/4A4/4KA3 w - - 0 1',
        [28, 516, 14808, 395483, 11842230, 367168327, 11194690506, 366768760741, 11316892742588,
         380911906724558]),
    6: ('R1H1k1e2/9/3aea3/9/2hr5/2E6/9/4E4/4A4/4KA3 w - - 0 1',
        [21, 364, 7626, 162837, 3500505, 81195154, 1765627003, 42424719146, 929895135908, 22656480355626]),
    7: ('C1hHk4/9/9/9/9/9/h1pp5/E3C4/9/3A1K3 w - - 0 1',
        [28, 222, 6241, 64971, 1914306, 23496493, 713048593, 9711548664, 300586365694, 4378452618313]),
    8: ('4ka3/4a4/9/9/4H4/p8/9/4C3c/7h1/2EK5 w - - 0 1',
        [23, 345, 8124, 149272, 3513104, 71287903, 1657573114, 35087900502, 805901318220, 17446699531702]),
    9: ('2e1ka3/9/e3H4/4h4/9/9/9/4C4/2p6/2EK5 w - - 0 1',
        [21, 195, 3883, 48060, 933096, 12250386, 235622620, 3223442295, 61976856602, 856769945175]),
    10: ('1C2ka3/9/C1Hae1h2/p3p3p/6p2/9/P3P3P/3AE4/3p2c2/c1EAK4 w - - 0 1',
         [30, 830, 22787, 649866, 17920736, 517687990, 14455679002, 421689225752, 11955334228633,
          352462159702536]),
    11: ('ChH1k1e2/c3a4/4ea3/9/2hr5/9/9/4C4/4A4/4KA3 w - - 0 1',
         [19, 583, 11714, 376467, 8148177, 270587571, 6347480650, 218080917174, 5477201520455,
          193881133546122]),
}
# smallest perft 10 first: results come early, the big ones (3, 2) last
ORDER = sorted(POS, key=lambda n: POS[n][1][9])


def log(s):
    with open(STATUS, 'a', encoding='utf-8') as f:
        f.write(time.strftime('%Y-%m-%d %H:%M:%S') + ' ' + s + '\n')


def results(path):
    try:
        txt = open(path, encoding='utf-8', errors='ignore').read()
    except OSError:
        return {}
    return {int(d): (int(n), float(t)) for d, n, t in re.findall(r'^Perft\((\d+)\): (\d+), time: ([\d.]+) s', txt, re.M)}


def procs(prefix):
    out = subprocess.run(['powershell', '-NoProfile', '-Command',
                          f"Get-CimInstance Win32_Process -Filter \"Name like '{prefix}%'\" | "
                          "ForEach-Object { $_.CommandLine }"], capture_output=True, text=True).stdout
    return [l for l in out.splitlines() if l.strip()]


log('driver started')
# 1. wait for the jieqi check run
gone = None
while True:
    if not procs('jqperft_gpu'):
        if 7 in results(JQLOG):
            break
        gone = gone or time.time()
        if time.time() - gone > 600:
            log('no jqperft_gpu process for 10 min (check run stopped or never ran); going on')
            break
    else:
        gone = None
    time.sleep(120)

# 2. the positions
for n in ORDER:
    fen, wiki = POS[n]
    lf = os.path.join(RUNS, f'pos{n}-12.log')
    if DEPTH in results(lf):
        continue
    if os.path.exists(STOP):
        log('STOP-POS present, not started')
        raise SystemExit(3)
    for line in procs('xqperft_gpu'):
        if f'pos{n}-12.progress' in line:
            log(f'position {n} already running, waiting for it')
            while any(f'pos{n}-12.progress' in l for l in procs('xqperft_gpu')):
                time.sleep(60)
    if DEPTH not in results(lf):
        args = [BIN, fen, str(DEPTH), '-from', '1', '-ld', '7', '-htt', '6000',
                '-progress', os.path.join(RUNS, f'pos{n}-12.progress'), '-stop', STOP]
        log(f'position {n}: started ' + ' '.join(args[1:]))
        with open(lf, 'a', encoding='utf-8') as f:
            f.write(f'\n==== {time.strftime("%Y-%m-%d %H:%M:%S")} started\n')
            f.flush()
            rc = subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, cwd=D).returncode
        if rc == 3 or os.path.exists(STOP):
            log(f'position {n}: stopped by STOP-POS (resume: delete it, run the task "xqperft positions 12")')
            raise SystemExit(3)
    r = results(lf)
    if DEPTH not in r:
        log(f'position {n}: ended without perft {DEPTH}')
        raise SystemExit(1)
    bad = [d for d in range(1, 11) if d in r and r[d][0] != wiki[d - 1]]
    log(f'position {n}: perft 11 = {r[11][0] if 11 in r else "?"} ({r[11][1] if 11 in r else 0:.0f} s), '
        f'perft 12 = {r[12][0]} ({r[12][1]:.0f} s); depths 1-10 vs wiki: '
        + ('ALL EQUAL' if not bad else 'DIFFERENT at ' + ','.join(map(str, bad))))
log('all ten positions done. DONE')

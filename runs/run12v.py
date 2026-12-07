"""
run12v.py (2026-12-08): the owner's "Re run Perft 12 with GPU, using different hash and hash size to verify".

The first perft 12 (run11v12.py, finished 2026-12-08 01:16) gave 23220714593053620970 with the original Zobrist
keys (seed 0), host TT budget 3000 MB (runs\\htt12.txt; 8000 MB before 2026-12-03) and leaf share 0.40 (default).
This run counts it again with:
  * other Zobrist keys: -seed 12 (every hash key differs, so a TT collision of the first run would not repeat);
  * other TT sizes: -htt 5000 (host TTs) and -leaftt 0.30 (device leaf TT share), so the tables index and evict
    differently.
The tree mode stays -tree 4 (461,460 unique positions at ply 4, mirrors merged), as in the first run: its unit list
is the same, so the per-unit counts of the two .progress files can be compared one by one if the totals differ.

Stop / resume at any time (same as run11v12.py):
  * stop cleanly: create runs\\STOP (the run exits before its next unit; this driver exits too);
  * resume: delete runs\\STOP and run the task "xqperft 12 verify" again; finished units are read back from
    runs\\start12-seed12.progress and never counted again.
The memory governor (perftgov.py, task "xqperft governor") stops and resumes it as for the first run.
Log runs\\start12-seed12.log, status runs\\run12v-status.txt (last line "... DONE" when finished).
"""
import os, re, subprocess, time

D = r'C:\bsg\xqperft-gpu'
RUNS = os.path.join(D, 'runs')
BIN = os.path.join(D, 'bin', 'xqperft_gpu_tree.exe')
STOP = os.path.join(RUNS, 'STOP')
STATUS = os.path.join(RUNS, 'run12v-status.txt')
P12 = 23220714593053620970   # first run, seed 0 (run11v12-status.txt, 2026-12-08 01:16)
NAME = 'start12-seed12'
PROGRESS = NAME + '.progress'
EXTRA = ['-tree', '4', '-seed', '12', '-htt', '5000', '-leaftt', '0.30']


def log(s):
    with open(STATUS, 'a', encoding='utf-8') as f:
        f.write(time.strftime('%Y-%m-%d %H:%M:%S') + ' ' + s + '\n')


def result(logfile):
    try:
        m = re.findall(r'^Perft\(12\): (\d+), time: ([\d.]+) s',
                       open(logfile, encoding='utf-8', errors='ignore').read(), re.M)
    except OSError:
        return None
    return (int(m[-1][0]), float(m[-1][1])) if m else None


def running():
    out = subprocess.run(['powershell', '-NoProfile', '-Command',
                          "Get-CimInstance Win32_Process -Filter \"Name like 'xqperft_gpu%'\" | "
                          "ForEach-Object { $_.CommandLine }"], capture_output=True, text=True).stdout
    return PROGRESS in out


lf = os.path.join(RUNS, NAME + '.log')
log('driver started')
if running():
    log('already running (started earlier), waiting for it')
    while running():
        time.sleep(60)
r = result(lf)
if not r:
    if os.path.exists(STOP):
        log('STOP file present, not started')
        raise SystemExit(3)
    args = [BIN, 'startpos', '12', '-from', '12', '-ld', '7', '-progress', os.path.join(RUNS, PROGRESS),
            '-stop', STOP] + EXTRA
    log('started ' + ' '.join(args[1:]))
    with open(lf, 'a', encoding='utf-8') as f:
        f.write(f'\n==== {time.strftime("%Y-%m-%d %H:%M:%S")} started\n')
        f.flush()
        rc = subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, cwd=D).returncode
    r = result(lf)
    if rc == 3:
        log('stopped by the STOP file (resume: delete runs\\STOP, run the task again)')
        raise SystemExit(3)
    if rc != 0 or not r:
        log(f'ended rc={rc} without a result')
        raise SystemExit(1)
c, s = r
log(f'perft 12 with seed 12: {c} in {s:.0f} s (this session); first run {P12}: '
    f'{"SAME" if c == P12 else "DIFFERENT"}. DONE')

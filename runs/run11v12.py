"""
run11v12.py (2026-12-01): the owner's "Do Perft 11 with different hash to verify then do Perft 12. Make sure
Perft 12 store middle calculation thus it can stop and resume at anytime", and "Make sure to not calculate
redundantly. In Nhatminh Perft, it builds a small tree first and check to save any redundant one".

1. Perft 11 of the start position again, with other Zobrist keys (-seed 11) and other TT sizes (-htt 6000,
   -leaftt 0.30) than the first run (seed 0, host TT 7168 MB, leaf share 0.40: 574296285263222597 in 16758 s,
   runs/start11.log). Log runs/start11-seed11.log, checkpoint runs/start11-seed11.progress (per reply to a
   root move). Started 14:44 by the first version of this script; if that run is still going, this one waits.
2. Only if both agree: perft 12 in tree mode (-tree 4, as NhatMinh's perft): the 4-ply tree is built first,
   every position at ply 4 merged with its transpositions and its mirror by exact board, and each unique
   position counted once (perft 8) times its number of paths. Log runs/start12.log, checkpoint
   runs/start12-tree4.progress (one line per unique position).

Stop / resume at any time; at most the unit in progress is lost:
  * stop cleanly: create runs/STOP (the run exits before its next unit, within ~10 s; this driver exits too);
  * stop hard: end the task / kill the xqperft process, or reboot;
  * resume: delete runs/STOP and run the task "xqperft 11 verify + 12" again (or this script): finished units
    are read back from the .progress files and never counted again; a finished stage is skipped.
Status lines: runs/run11v12-status.txt.
"""
import os, re, subprocess, time

D = r'C:\bsg\xqperft-gpu'
RUNS = os.path.join(D, 'runs')
BIN = os.path.join(D, 'bin', 'xqperft_gpu_tree.exe')
STOP = os.path.join(RUNS, 'STOP')
STATUS = os.path.join(RUNS, 'run11v12-status.txt')
P11 = 574296285263222597


def log(s):
    with open(STATUS, 'a', encoding='utf-8') as f:
        f.write(time.strftime('%Y-%m-%d %H:%M:%S') + ' ' + s + '\n')


def result(logfile, depth):
    try:
        m = re.findall(r'^Perft\(%02d\): (\d+), time: ([\d.]+) s' % depth,
                       open(logfile, encoding='utf-8', errors='ignore').read(), re.M)
    except OSError:
        return None
    return (int(m[-1][0]), float(m[-1][1])) if m else None


def running(tag):
    """True while an xqperft process whose command line has `tag` runs (a run started by an earlier driver)."""
    out = subprocess.run(['powershell', '-NoProfile', '-Command',
                          "Get-CimInstance Win32_Process -Filter \"Name like 'xqperft_gpu%'\" | "
                          "ForEach-Object { $_.CommandLine }"], capture_output=True, text=True).stdout
    return tag in out


def run(depth, name, progress, extra):
    lf = os.path.join(RUNS, name + '.log')
    if running(progress):
        log(f'{name}: already running (started earlier), waiting for it')
        while running(progress):
            time.sleep(60)
    r = result(lf, depth)
    if r:
        return r
    if os.path.exists(STOP):
        log(f'{name}: STOP file present, not started')
        raise SystemExit(3)
    args = [BIN, 'startpos', str(depth), '-from', str(depth), '-ld', '7', '-progress',
            os.path.join(RUNS, progress), '-stop', STOP] + extra
    log(f'{name}: started ' + ' '.join(args[1:]))
    with open(lf, 'a', encoding='utf-8') as f:
        f.write(f'\n==== {time.strftime("%Y-%m-%d %H:%M:%S")} started\n')
        f.flush()
        rc = subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, cwd=D).returncode
    r = result(lf, depth)
    if rc == 3:
        log(f'{name}: stopped by the STOP file (resume: delete runs\\STOP, run the task again)')
        raise SystemExit(3)
    if rc != 0 or not r:
        log(f'{name}: ended rc={rc} without a result')
        raise SystemExit(1)
    return r


log('driver started (v2: perft 12 in tree mode)')
c, s = run(11, 'start11-seed11', 'start11-seed11.progress', ['-seed', '11', '-htt', '6000', '-leaftt', '0.30'])
ok = (c == P11)
log(f'perft 11 with seed 11: {c} in {s:.0f} s; first run {P11}: {"SAME" if ok else "DIFFERENT"}')
if not ok:
    log('perft 12 not started: the two perft 11 runs differ')
    raise SystemExit(2)
# Host TT budget of perft 12 (MB): runs\htt12.txt if present (2026-12-03: 3000, small mode beside other jobs;
# the host TTs are caches of counted subtrees, so the budget changes only the speed, never the count or the resume).
try:
    HTT12 = open(os.path.join(RUNS, 'htt12.txt')).read().strip() or '8000'
except OSError:
    HTT12 = '8000'
c, s = run(12, 'start12', 'start12-tree4.progress', ['-tree', '4', '-htt', HTT12])
log(f'perft 12: {c} in {s:.0f} s (this session; resumed units excluded). DONE')

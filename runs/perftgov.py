r"""
perftgov.py (2026-12-02): owner's rule for the perft 12 run: "Stop Perft whenever you need any resources from it,
resume it only when possible".

Perft 12 (task "xqperft 11 verify + 12", run11v12.py) holds ~17 GB of host memory (TT -htt 8000 + tree). On a 31 GB
PC that starves the other jobs: on 2026-12-02 the Felicity xiangqi 2-0 generation (fegtbxq, ~21 GB for its biggest
endgames) was paged out to 8.8 GB resident and ran at 1% CPU. Perft was stopped cleanly at 14:53 with runs\STOP
(86,042 of 461,460 units saved, nothing lost).

This watcher, every 2 minutes:
  * RESUME when perft is stopped (runs\STOP present) and NO heavy job has run for 10 minutes and at least 22 GB of
    memory is available: deletes runs\STOP and starts the task "xqperft 11 verify + 12" (resumes from
    start12-tree4.progress; finished units are never counted again).
  * STOP again when perft runs and a heavy job is running with less than 4 GB available (creates runs\STOP; the
    run exits before its next unit, within ~10 s).
Heavy jobs = the Felicity generators/tools (fegtbxq*, fegtb*, tbrepack*, tbcutcheck*, tbcheck*, tbsample*) and the
zippy / engine trainings named below. It exits when run11v12-status.txt says DONE.
Log: runs\perftgov-status.txt. Run by the hidden task "xqperft governor".
"""
import os, subprocess, time

RUNS = r'C:\bsg\xqperft-gpu\runs'
STOP = os.path.join(RUNS, 'STOP')
STATUS = os.path.join(RUNS, 'perftgov-status.txt')
RUNSTATUS = os.path.join(RUNS, 'run11v12-status.txt')
TASK = 'xqperft 11 verify + 12'
HEAVY = ('fegtbxq', 'fegtb', 'tbrepack', 'tbcutcheck', 'tbcheck', 'tbsample', 'nhatminh', 'zippy')
QUIET_S = 600
RESUME_GB = 22
STOP_GB = 4


def log(s):
    with open(STATUS, 'a', encoding='utf-8') as f:
        f.write(time.strftime('%Y-%m-%d %H:%M:%S') + ' ' + s + '\n')


def procs():
    out = subprocess.run(['powershell', '-NoProfile', '-Command', 'Get-Process | ForEach-Object { $_.Name }'],
                         capture_output=True, text=True).stdout
    return [l.strip().lower() for l in out.splitlines() if l.strip()]


def avail_gb():
    out = subprocess.run(['powershell', '-NoProfile', '-Command',
                          "(Get-Counter '\\Memory\\Available MBytes').CounterSamples.CookedValue"],
                         capture_output=True, text=True).stdout.strip()
    try:
        return float(out.splitlines()[-1]) / 1024
    except (ValueError, IndexError):
        return 0.0


def perft_done():
    try:
        return any(l.rstrip().endswith('DONE') for l in open(RUNSTATUS, encoding='utf-8'))
    except OSError:
        return False


log('started')
last_heavy = time.time()
while not perft_done():
    names = procs()
    heavy = sorted({n for n in names if n.startswith(HEAVY)})
    perft = any(n.startswith('xqperft') for n in names)
    av = avail_gb()
    if heavy:
        last_heavy = time.time()
    if os.path.exists(STOP):
        if not perft and not heavy and time.time() - last_heavy >= QUIET_S and av >= RESUME_GB:
            os.remove(STOP)
            r = subprocess.run(['schtasks', '/run', '/tn', TASK], capture_output=True, text=True)
            log(f'RESUME: no heavy job for {QUIET_S // 60} min, {av:.1f} GB available; schtasks rc={r.returncode}')
    elif perft and heavy and av < STOP_GB:
        with open(STOP, 'w', encoding='utf-8') as f:
            f.write(time.strftime('%H:%M:%S') + f' perftgov: {" ".join(heavy)} need memory ({av:.1f} GB available)\n')
        log(f'STOP: heavy jobs {" ".join(heavy)}, {av:.1f} GB available')
    time.sleep(120)
log('perft DONE; exiting')

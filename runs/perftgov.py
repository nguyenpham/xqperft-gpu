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
v2 (2026-12-03, owner: "continue Perft 12 ... run only if it is able, not serious affect other running programs"):
perft 12 now runs in small mode (runs\htt12.txt = 3000 MB host TT, ~5 GB host memory; the GPU is used by nothing
else), so it may run beside the heavy jobs as long as memory is plentiful:
  * RESUME when perft is stopped and at least 16 GB has been available for 10 minutes (heavy jobs or not).
  * STOP when perft runs and less than 6 GB is available (the 2-0 cut's check pool starts a check only above 6 GB).
Log: runs\perftgov-status.txt. Run by the hidden task "xqperft governor".
v3 (2026-12-08, owner: "Re run Perft 12 with GPU, using different hash and hash size to verify"): the first perft 12
is DONE; the governor now watches the verification run (run12v.py, task "xqperft 12 verify", status
runs\run12v-status.txt) with the same rules. Its host TT is 5000 MB (~7 GB host memory).
v4 (2026-12-09, owner: "setup to complete Perft 8 jieqi"): after the perft 12 check run the governor watches the
jieqi perft 7 run (runjq.py, task "jqperft start 7", stop file runs\STOP-JQ, process jqperft_gpu*) with the same
rules, and exits when that one is DONE too. One job at a time: the first in JOBS whose status file has no DONE line.
v5 (2026-12-09, after a Windows Update restart at 17:29 killed perft 12 without a STOP file): also RESUME when there
is no STOP file but the perft process has been gone for GONE_S (a reboot or a crash), with the same memory rule.
schtasks /run on a task that is still running (its driver waiting between steps) does nothing, so this is safe.
v6 (2026-12-10, owner: "If you need GPU, pause the Perft 12/jieqi and resume it when GPU free"): a GPU hold. While
runs\HOLD-GPU exists (written by another job that needs the GPU, e.g. NhatMinh's nnue training, docs/58 there), the
governor creates the current job's STOP file if the perft process runs, and never resumes or restarts it. Deleting
HOLD-GPU lets the normal memory rules resume it (within QUIET_S, 10 minutes).
v7 (2026-12-21, owner: "After completing Jieqi Perft ... calculate Perft GPU 12 for all xiangqi positions but the
first one at chessprogramming.org/Chinese_Chess_Perft_Results"): a third job, runpos.py (task "xqperft positions
12", stop file runs\\STOP-POS, process xqperft_gpu*), same memory and HOLD-GPU rules.
v8 (2026-12-24): respect the Felicity regen watchdog's yield (D:\bsg-run\xqd2\watchdog.ps1). That watchdog makes
STOP-POS while a Felicity generator (fegtbxq-*) holds more than its yield size (14 GB private) so perft gives that
memory back. When the generator is suspended (HOLD-MATE during NhatMinh's timed matches) its pages are on disk, so
"available memory" looks high (20 GB) and v7 deleted STOP-POS and restarted perft every 2 minutes, and the watchdog
stopped it again each time (a loop, 06:00-06:10 on 12-24; each restart costs about 40 s of load and checkpoint).
Now a generator whose private memory passes GEN_YIELD_GB counts as "memory low": no resume or restart until it
has been below that size for QUIET_S.
"""
import os, subprocess, time

RUNS = r'C:\bsg\xqperft-gpu\runs'
STATUS = os.path.join(RUNS, 'perftgov-status.txt')
# (status file of the run, task that (re)starts it, its stop file, process name prefix)
JOBS = [
    (os.path.join(RUNS, 'run12v-status.txt'), 'xqperft 12 verify', os.path.join(RUNS, 'STOP'), 'xqperft'),
    (os.path.join(RUNS, 'runjq-status.txt'), 'jqperft start 7', os.path.join(RUNS, 'STOP-JQ'), 'jqperft'),
    (os.path.join(RUNS, 'runpos-status.txt'), 'xqperft positions 12', os.path.join(RUNS, 'STOP-POS'), 'xqperft'),
]
HEAVY = ('fegtbxq', 'fegtb', 'tbrepack', 'tbcutcheck', 'tbcheck', 'tbsample', 'nhatminh', 'zippy')
QUIET_S = 600
RESUME_GB = 16
STOP_GB = 6
GONE_S = 600
HOLD_GPU = os.path.join(RUNS, 'HOLD-GPU')
GEN_YIELD_GB = 14   # = watchdog.ps1 -YieldGB of the Felicity regen (resume.ps1 passes 14)


def big_generator_gb():
    """Largest private memory (GB) of a running Felicity generator (fegtbxq-*), suspended or not; 0 if none."""
    out = subprocess.run(['powershell', '-NoProfile', '-Command',
                          "(Get-Process fegtbxq-* -ErrorAction SilentlyContinue | Measure-Object PrivateMemorySize64 -Maximum).Maximum"],
                         capture_output=True, text=True).stdout.strip()
    try:
        return float(out.splitlines()[-1]) / 2**30
    except (ValueError, IndexError):
        return 0.0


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


def job_done(status):
    try:
        return any(l.rstrip().endswith('DONE') for l in open(status, encoding='utf-8'))
    except OSError:
        return False


def current_job():
    for j in JOBS:
        if not job_done(j[0]):
            return j
    return None


log('started')
last_low = time.time()
last_seen = time.time()
while current_job():
    RUNSTATUS, TASK, STOP, PREFIX = current_job()
    names = procs()
    heavy = sorted({n for n in names if n.startswith(HEAVY)})
    perft = any(n.startswith(PREFIX) for n in names)
    av = avail_gb()
    gen = big_generator_gb()
    if av < RESUME_GB or gen > GEN_YIELD_GB:   # v8: a big (maybe suspended) generator holds its memory too
        last_low = time.time()
    if perft:
        last_seen = time.time()
    if os.path.exists(HOLD_GPU):
        if perft and not os.path.exists(STOP):
            with open(STOP, 'w', encoding='utf-8') as f:
                f.write(time.strftime('%H:%M:%S') + ' perftgov: HOLD-GPU (another job needs the GPU)\n')
            log(f'STOP: HOLD-GPU present ({open(HOLD_GPU, encoding="utf-8", errors="replace").read().strip()})')
        last_low = time.time()   # after the hold, wait QUIET_S before resuming
    elif os.path.exists(STOP):
        if not perft and time.time() - last_low >= QUIET_S:
            os.remove(STOP)
            r = subprocess.run(['schtasks', '/run', '/tn', TASK], capture_output=True, text=True)
            log(f'RESUME: >= {RESUME_GB} GB available for {QUIET_S // 60} min (now {av:.1f} GB, heavy: {" ".join(heavy) or "none"}); schtasks rc={r.returncode}')
    elif perft and av < STOP_GB:
        with open(STOP, 'w', encoding='utf-8') as f:
            f.write(time.strftime('%H:%M:%S') + f' perftgov: {" ".join(heavy) or "other jobs"} need memory ({av:.1f} GB available)\n')
        log(f'STOP: heavy jobs {" ".join(heavy) or "none"}, {av:.1f} GB available')
    elif not perft and time.time() - last_seen >= GONE_S and time.time() - last_low >= QUIET_S:
        r = subprocess.run(['schtasks', '/run', '/tn', TASK], capture_output=True, text=True)
        last_seen = time.time()
        log(f'RESTART: no STOP file and no {PREFIX} process for {GONE_S // 60} min (reboot or crash; {av:.1f} GB available); schtasks rc={r.returncode}')
    time.sleep(120)
log('all perft jobs DONE; exiting')

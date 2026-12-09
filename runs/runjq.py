r"""
runjq.py: the jieqi perft of the start position on the GPU, to the end of perft 7.

History:
  * 2026-12-09 v1, owner: "After Perft 12, start Jieqi Perft for start position as far as it can within 24 hours"
    (24-hour budget, task "jqperft start 24h"; never started: it waited for perft 12).
  * 2026-12-09 v2, owner: "setup to complete Perft 8 jieqi": no time budget; runs until perft 8 is finished,
    stopped and resumed like perft 12 (checkpoints, STOP file, memory governor). Task "jqperft start 8".
  * 2026-12-09 v3, owner: "Do Perft 7 instead" (perft 8 was estimated at 2-3 months): MAXD 7, task
    "jqperft start 7"; perft 7 ~18 h on the RTX 5070.

1. Waits until the perft 12 check run (run12v.py, task "xqperft 12 verify") has finished: runs\run12v-status.txt
   gets a line ending in DONE. Checked every 5 minutes. (Both runs want the whole GPU.)
2. Runs, depths 1..7 in one process (the tables of a depth help the next):
       bin\jqperft_gpu.exe startpos 7 -from 1 -ld 5 -htt <runs\htt-jq.txt, default 6000> -progress runs\jq-start.progress -stop runs\STOP-JQ
   Every finished root move and reply to a root move (-ckply 2: 259 + 66,462 units) is appended to
   jq-start.progress and read back on a restart, so a stop loses at most the unit in progress. Depths 1-6 take ~2
   minutes, perft 7 about 18 hours (docs/jieqi.md §4).
3. Stop: create runs\STOP-JQ (exit before the next unit, within a minute or so). Resume: delete it and run the task
   "jqperft start 7" again. The governor (perftgov.py v4, task "xqperft governor") does both on its own by the
   memory rules, as for perft 12.
Log runs\jq-start.log, status runs\runjq-status.txt (results per depth; last line "... DONE" when perft 7 is done).
"""
import os, re, subprocess, time

D = r'C:\bsg\xqperft-gpu'
RUNS = os.path.join(D, 'runs')
BIN = os.path.join(D, 'bin', 'jqperft_gpu.exe')
STOP = os.path.join(RUNS, 'STOP-JQ')
STATUS = os.path.join(RUNS, 'runjq-status.txt')
WAITFOR = os.path.join(RUNS, 'run12v-status.txt')
LOG = os.path.join(RUNS, 'jq-start.log')
PROGRESS = os.path.join(RUNS, 'jq-start.progress')
HTT = os.path.join(RUNS, 'htt-jq.txt')
MAXD = 7


def log(s):
    with open(STATUS, 'a', encoding='utf-8') as f:
        f.write(time.strftime('%Y-%m-%d %H:%M:%S') + ' ' + s + '\n')


def done(path):
    try:
        return any(l.rstrip().endswith('DONE') for l in open(path, encoding='utf-8'))
    except OSError:
        return False


def results():
    try:
        txt = open(LOG, encoding='utf-8', errors='ignore').read()
    except OSError:
        return {}
    return {int(d): (int(n), float(s)) for d, n, s in re.findall(r'^Perft\((\d+)\): (\d+), time: ([\d.]+) s', txt, re.M)}


def running():
    out = subprocess.run(['powershell', '-NoProfile', '-Command',
                          "Get-CimInstance Win32_Process -Filter \"Name like 'jqperft_gpu%'\" | "
                          "ForEach-Object { $_.CommandLine }"], capture_output=True, text=True).stdout
    return 'jq-start.progress' in out


log('driver started')
if done(STATUS):
    log('already DONE')
    raise SystemExit(0)
if running():
    log('already running, not started again')
    raise SystemExit(0)
told = False
while not done(WAITFOR):
    if not told:
        log('waiting for perft 12 (run12v-status.txt DONE)')
        told = True
    time.sleep(300)
if os.path.exists(STOP):
    log('STOP-JQ present, not started')
    raise SystemExit(3)

htt = '6000'
try:
    htt = open(HTT, encoding='utf-8').read().split()[0]
except (OSError, IndexError):
    pass
args = ['startpos', str(MAXD), '-from', '1', '-ld', '5', '-htt', htt, '-progress', PROGRESS, '-stop', STOP]
log('started ' + ' '.join(args))
with open(LOG, 'a', encoding='utf-8') as f:
    f.write(f'\n==== {time.strftime("%Y-%m-%d %H:%M:%S")} started\n')
    f.flush()
    rc = subprocess.run([BIN] + args, stdout=f, stderr=subprocess.STDOUT, cwd=D).returncode
res = results()
for d, (n, s) in sorted(res.items()):
    log(f'jieqi start perft {d} = {n} ({s:.1f} s this session)')
if rc == 3:
    log('stopped by STOP-JQ (resume: delete runs\\STOP-JQ, run the task "jqperft start 7" again)')
elif rc == 0 and MAXD in res:
    log(f'jieqi start perft {MAXD} = {res[MAXD][0]}. DONE')
else:
    log(f'ended rc={rc} without perft {MAXD}. FAILED')

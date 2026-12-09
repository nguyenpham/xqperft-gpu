r"""
runjq.py (2026-12-09): owner's order "Perft GPU for jieqi ... After Perft 12, start Jieqi Perft for start position as
far as it can within 24 hours".

1. Waits until the perft 12 check run (run12v.py, task "xqperft 12 verify") has finished: its status file
   runs\run12v-status.txt gets a line ending in DONE. Checked every 5 minutes.
2. Runs the jieqi perft of the start position, depths 1..8 in one process (the tables of a depth help the next):
       bin\jqperft_gpu.exe startpos 8 -from 1 -ld 5 -htt 6000 -progress runs\jq-start.progress -stop runs\STOP-JQ
   Depths 1-6 take about 2 minutes (perft 6 = 81,428,610,249,163 in 121 s, 2026-12-09), perft 7 a few hours;
   perft 8 is not expected to end within the budget: it runs until the budget is spent.
3. Budget: 24 hours from the first start (runs\jq-start-time.txt keeps it across restarts). When it is spent the
   driver creates runs\STOP-JQ: the run exits cleanly before its next checkpoint unit (exit code 3), with every
   finished unit (root moves and replies, -ckply 2) in runs\jq-start.progress, so it can be continued later.
Stop by hand: create runs\STOP-JQ. Resume: delete it and run the task "jqperft start 24h" again (the budget clock
keeps running from the first start; delete jq-start-time.txt to give a new 24 hours).
Log runs\jq-start.log, status runs\runjq-status.txt (results per depth, last line DONE / STOPPED).
"""
import os, re, subprocess, threading, time

D = r'C:\bsg\xqperft-gpu'
RUNS = os.path.join(D, 'runs')
BIN = os.path.join(D, 'bin', 'jqperft_gpu.exe')
STOP = os.path.join(RUNS, 'STOP-JQ')
STATUS = os.path.join(RUNS, 'runjq-status.txt')
WAITFOR = os.path.join(RUNS, 'run12v-status.txt')
T0FILE = os.path.join(RUNS, 'jq-start-time.txt')
LOG = os.path.join(RUNS, 'jq-start.log')
PROGRESS = os.path.join(RUNS, 'jq-start.progress')
BUDGET = 24 * 3600
ARGS = ['startpos', '8', '-from', '1', '-ld', '5', '-htt', '6000', '-progress', PROGRESS, '-stop', STOP]


def log(s):
    with open(STATUS, 'a', encoding='utf-8') as f:
        f.write(time.strftime('%Y-%m-%d %H:%M:%S') + ' ' + s + '\n')


def perft12_done():
    try:
        return any(l.rstrip().endswith('DONE') for l in open(WAITFOR, encoding='utf-8'))
    except OSError:
        return False


def results():
    try:
        txt = open(LOG, encoding='utf-8', errors='ignore').read()
    except OSError:
        return {}
    return {int(d): (int(n), float(s)) for d, n, s in re.findall(r'^Perft\((\d+)\): (\d+), time: ([\d.]+) s', txt, re.M)}


log('driver started')
told = False
while not perft12_done():
    if not told:
        log('waiting for perft 12 (run12v-status.txt DONE)')
        told = True
    time.sleep(300)
if os.path.exists(STOP):
    log('STOP-JQ present, not started')
    raise SystemExit(3)

if not os.path.exists(T0FILE):
    with open(T0FILE, 'w', encoding='utf-8') as f:
        f.write(f'{time.time():.0f}\n')
t0 = float(open(T0FILE, encoding='utf-8').read().split()[0])
left = t0 + BUDGET - time.time()
if left <= 0:
    log('24 h budget already spent (delete jq-start-time.txt for a new one)')
    raise SystemExit(3)


def timer():
    end = t0 + BUDGET
    while time.time() < end:
        time.sleep(30)
    if not os.path.exists(STOP):
        with open(STOP, 'w', encoding='utf-8') as f:
            f.write(time.strftime('%H:%M:%S') + ' runjq.py: 24 h budget spent\n')
        log('24 h budget spent: STOP-JQ created')


threading.Thread(target=timer, daemon=True).start()
log(f'started {" ".join(ARGS)}; budget ends {time.strftime("%Y-%m-%d %H:%M", time.localtime(t0 + BUDGET))}')
with open(LOG, 'a', encoding='utf-8') as f:
    f.write(f'\n==== {time.strftime("%Y-%m-%d %H:%M:%S")} started\n')
    f.flush()
    rc = subprocess.run([BIN] + ARGS, stdout=f, stderr=subprocess.STDOUT, cwd=D).returncode
for d, (n, s) in sorted(results().items()):
    log(f'jieqi start perft {d} = {n} ({s:.1f} s)')
if rc == 3:
    log('STOPPED (24 h budget or STOP-JQ); finished units in jq-start.progress')
elif rc == 0:
    log('all depths finished. DONE')
else:
    log(f'ended rc={rc}. FAILED')

"""check.py - runs xqperft_gpu on the 11 CPW positions and compares node counts.
usage: python -I check.py <exe> <maxdepth> [extra options...]
"""
import json, re, subprocess, sys, os, time
here = os.path.dirname(os.path.abspath(__file__))
exe, maxd, extra = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
data = json.load(open(os.path.join(here, 'cpw_perft.json')))
bad = 0
for idx, (fen, nodes) in enumerate(data['positions'], 1):
    t = time.time()
    out = subprocess.run([exe, fen, str(maxd)] + extra, capture_output=True, text=True).stdout
    got = {int(m.group(1)): (int(m.group(2)), float(m.group(3)))
           for m in re.finditer(r'Perft\((\d+)\): (\d+), time: ([\d.]+)', out)}
    res = []
    for d in range(1, maxd + 1):
        if d not in got and '-from' in extra and d < int(extra[extra.index('-from') + 1]):
            continue
        n = got.get(d, (None, 0))[0]
        ok = n == nodes[d - 1]
        bad += not ok
        res.append('d%d %s' % (d, 'ok' if ok else 'WRONG %s vs %d' % (n, nodes[d - 1])))
    print('pos %2d (%.1fs, last %.3fs): %s' % (idx, time.time() - t, got.get(maxd, (0, 0))[1], ', '.join(r for r in res if 'WRONG' in r) or 'all ok'))
    sys.stdout.flush()
print('FAILED %d' % bad if bad else 'ALL CORRECT')
sys.exit(1 if bad else 0)

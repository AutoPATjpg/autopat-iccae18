import sys, importlib.util
import numpy as np

mod_path, reps = sys.argv[1], int(sys.argv[2])
spec = importlib.util.spec_from_file_location('v', mod_path)
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)

SID = 'A'
scen = V.SCEN[SID]
base = V.SEED + 100000 * (ord(SID) - 64)
out = {}
for rep in range(reps):
    rng = np.random.default_rng(base + rep)
    truth = V.gen_truth(rng, scen)
    pub = {i['id']: V.gen_published(rng, i, scen, truth[i['id']]) for i in V.IND}
    per = {}
    for ind in V.IND:
        i = ind['id']
        for t in V.TARGETS:
            if t in pub[i]['city']:
                continue
            tr = float(truth[i]['city'][V.YEARS.index(t)])
            for m, _, fn in V.METHODS:
                v, _ = fn(pub[i], ind, t)
                if v is None:
                    continue
                per.setdefault((m, ind['cls']), []).append(abs(V.score(ind, v) - V.score(ind, tr)))
    for k, e in per.items():
        out.setdefault(k, []).append(np.mean(e))
print('%-5s %-14s %10s' % ('meth', 'class', 'per-rep'))
for k in sorted(out):
    if k[1] == 'institutional':
        print('%-5s %-14s %10.3f' % (k[0], k[1], float(np.mean(out[k]))))

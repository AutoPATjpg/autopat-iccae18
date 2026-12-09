import csv, json, importlib.util
import numpy as np

def loadmod(p):
    spec = importlib.util.spec_from_file_location('v'+str(abs(hash(p))%9999), p)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def class_means(path, reps=1000, sid='A'):
    V = loadmod(path); scen = V.SCEN[sid]; base = V.SEED + 100000*(ord(sid)-64)
    out = {}
    for rep in range(reps):
        rng = np.random.default_rng(base + rep)
        truth = V.gen_truth(rng, scen)
        pub = {i['id']: V.gen_published(rng, i, scen, truth[i['id']]) for i in V.IND}
        per = {}
        for ind in V.IND:
            i = ind['id']
            for t in V.TARGETS:
                if t in pub[i]['city']: continue
                tr = float(truth[i]['city'][V.YEARS.index(t)])
                for m, _, fn in V.METHODS:
                    v, _ = fn(pub[i], ind, t)
                    if v is None: continue
                    per.setdefault((m, ind['cls']), []).append(abs(V.score(ind, v) - V.score(ind, tr)))
        for k, e in per.items(): out.setdefault(k, []).append(np.mean(e))
    return {'%s|%s' % k: float(np.mean(v)) for k, v in out.items()}

res = {}
res['cls_old'] = class_means('/tmp/var/ORIG/simcity.py')
res['cls_A']   = class_means('/tmp/var/A/simcity.py')

def reps(p):
    d = {}
    for r in csv.DictReader(open(p)):
        d.setdefault((r['scenario'], r['method']), {})[int(r['rep'])] = r
    return d
def summ(a, b, key):
    x = np.array([float(a[k][key]) for k in a]); y = np.array([float(b[k][key]) for k in b])
    ok = np.isfinite(x) & np.isfinite(y); d = y[ok]-x[ok]
    return float(d.mean()), float(d.std(ddof=1)/np.sqrt(len(d)))
ro = reps('/downloads/sim/simcity_reps.csv'); rA = reps('/tmp/var/A/sim/simcity_reps.csv')
pair = {}
for sid in 'ABCDE':
    for name, (m1, m2, key) in {
        'M4A-M3 composite': ('M4A','M3','cpi_avail'),
        'M4A-M3 per value matched': ('M4A','M3','mae_common'),
        'M4A-M4B composite': ('M4A','M4B','cpi_avail')}.items():
        o = summ(ro[(sid,m1)], ro[(sid,m2)], key)
        a = summ(rA[(sid,m1)], rA[(sid,m2)], key)
        pair[f"{sid}|{name}"] = {'old': o, 'new': a}
res['pair'] = pair
json.dump(res, open('/tmp/var/comp.json','w'), indent=1)
print('class means old/A written')
for k in sorted(res['cls_old']):
    print(k, round(res['cls_old'][k],3), round(res['cls_A'][k],3))
print('--- pairs')
for k,v in pair.items(): print(k, 'old %.3f (%.3f)  new %.3f (%.3f)' % (v['old'][0], v['old'][1], v['new'][0], v['new'][1]))

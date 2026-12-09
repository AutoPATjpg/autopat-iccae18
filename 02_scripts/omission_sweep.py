import sys, json, importlib.util
import numpy as np
path = sys.argv[1]; out = sys.argv[2]
spec = importlib.util.spec_from_file_location('L', path); V = importlib.util.module_from_spec(spec); spec.loader.exec_module(V)
LEVELS = [(0, 1.0), (20, 4.96824), (40, 3.5233), (60, 2.34887)]

def fixed_est(series, t):
    if not series: return None
    ys = sorted(series)
    if t in series: return series[t]
    before = [y for y in ys if y < t]; after = [y for y in ys if y > t]
    if before and after and after[0]-before[-1] <= 10:
        y0, y1 = before[-1], after[0]
        return series[y0] + (series[y1]-series[y0])*(t-y0)/(y1-y0)
    if len(ys) >= 3:
        v = V.linfit(ys, [series[y] for y in ys], t)
        if v is not None: return v
    s = min(ys, key=lambda y: abs(y-t))
    return series[s]

def assemble(pub, ind):
    series = {y: r["v"] for y, r in pub["city"].items()}
    for y in sorted(set(pub["gov"]) & set(pub["excl"])):
        if y in series: continue
        v = V._subtract(pub["gov"][y], pub["excl"][y], ind["kind"])
        if v is not None: series[y] = v
    sh = V.share_model(pub)
    for y in sorted(pub["gov"]):
        if y in series: continue
        series[y] = sh * pub["gov"][y]["v"] if sh is not None else pub["gov"][y]["v"]
    return series

res = {}
for lvl, m in LEVELS:
    for sid in "ABCDE":
        scen0 = V.SCEN[sid]
        scen = dict(scen0); scen["scarcity"] = scen0["scarcity"] * m
        keys = ("M4A", "M3", "Mfix_asm", "Mfix_city")
        errs = {k: [] for k in keys}; covs = {k: [] for k in keys}
        for r in range(1000):
            rng = np.random.default_rng(V.SEED + 100000*(ord(sid)-64) + r)
            truth = V.gen_truth(rng, scen)
            pub = {ind["id"]: V.gen_published(rng, ind, scen, truth[ind["id"]]) for ind in V.IND}
            cases = [(ind["id"], t) for ind in V.IND for t in V.TARGETS if t not in pub[ind["id"]]["city"]]
            asm = {ind["id"]: assemble(pub[ind["id"]], ind) for ind in V.IND}
            city = {ind["id"]: {y: rr["v"] for y, rr in pub[ind["id"]]["city"].items()} for ind in V.IND}
            est = {k: {} for k in keys}
            for (i, t) in cases:
                ind = V.IND[V.IDX[i]]
                est["M4A"][(i, t)] = V.m4a(pub[i], ind, t)[0]
                est["M3"][(i, t)] = V.m3(pub[i], ind, t)[0]
                est["Mfix_asm"][(i, t)] = fixed_est(asm[i], t)
                s = city[i] if ind["cls"] == "institutional" else asm[i]
                est["Mfix_city"][(i, t)] = fixed_est(s, t)
            for t in V.TARGETS:
                tvv = {i: float(truth[i]["city"][V.YEARS.index(t)]) for i in truth}
                ct = V.cpi(tvv)
                base = {i: (pub[i]["city"][t]["v"] if t in pub[i]["city"] else None) for i in truth}
                for k in est:
                    va = dict(base); n = 0
                    for kk, v in est[k].items():
                        if kk[1] != t or v is None: continue
                        va[kk[0]] = v; n += 1
                    c = V.cpi(va)
                    if c is not None: errs[k].append(abs(c - ct))
                    covs[k].append(n/(len(cases)/2))
        res["%d|%s" % (lvl, sid)] = {k: (float(np.mean(errs[k])), float(np.mean(covs[k]))) for k in keys}
        print(lvl, sid, {k: round(res["%d|%s" % (lvl, sid)][k][0], 3) for k in keys}, flush=True)
json.dump(res, open(out, "w"), indent=1)
print("--- average over A-D")
for lvl, _ in LEVELS:
    print(lvl, {k: round(float(np.mean([res["%d|%s" % (lvl, s)][k][0] for s in "ABCD"])), 3) for k in ("M4A", "M3", "Mfix_asm", "Mfix_city")},
          "cov M4A %.0f%%" % (100*np.mean([res["%d|%s" % (lvl, s)]["M4A"][1] for s in "ABCD"])))

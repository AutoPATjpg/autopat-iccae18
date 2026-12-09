import sys, json, importlib.util
import numpy as np
path = sys.argv[1]; MODE = sys.argv[2]; OUTJSON = sys.argv[4]
spec = importlib.util.spec_from_file_location('P', path); V = importlib.util.module_from_spec(spec); spec.loader.exec_module(V)
LEVELS = [(int(x), m) for x, m in [(0,1.0),(20,4.96824),(40,3.5233),(60,2.34887)] if int(x) in [int(z) for z in sys.argv[3].split(",")]]

def fixed_est(series, t):
    if not series: return None, None
    ys = sorted(series)
    if t in series: return series[t], t
    before = [y for y in ys if y < t]; after = [y for y in ys if y > t]
    if before and after and after[0]-before[-1] <= 10:
        y0, y1 = before[-1], after[0]
        near = y0 if (t-y0) <= (y1-t) else y1
        return series[y0] + (series[y1]-series[y0])*(t-y0)/(y1-y0), near
    if len(ys) >= 3:
        v = V.linfit(ys, [series[y] for y in ys], t)
        if v is not None:
            return v, min(ys, key=lambda y: abs(y-t))
    s = min(ys, key=lambda y: abs(y-t))
    return series[s], s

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

ARMS = ("M4A", "M3", "FIX_NO", "FIX_GATE", "ADP_NO")
out = {}
for lvl, m in LEVELS:
    per = {a: [] for a in ARMS}
    for sid in "ABCDE":
        scen0 = V.SCEN[sid]; scen = dict(scen0); scen["scarcity"] = scen0["scarcity"]*m
        rep = {a: [] for a in ARMS}; cov = {a: [] for a in ARMS}
        for r in range(1000):
            rng = np.random.default_rng(V.SEED + 100000*(ord(sid)-64) + r)
            truth = V.gen_truth(rng, scen)
            pub = {ind["id"]: V.gen_published(rng, ind, scen, truth[ind["id"]]) for ind in V.IND}
            cases = [(ind["id"], t) for ind in V.IND for t in V.TARGETS if t not in pub[ind["id"]]["city"]]
            asm = {ind["id"]: assemble(pub[ind["id"]], ind) for ind in V.IND}
            city = {ind["id"]: {y: rr["v"] for y, rr in pub[ind["id"]]["city"].items()} for ind in V.IND}
            est = {a: {} for a in ARMS}
            for (i, t) in cases:
                ind = V.IND[V.IDX[i]]; cl = ind["cls"]
                ser = asm[i] if MODE == "asm" else (city[i] if cl == "institutional" else asm[i])
                v, sup = fixed_est(ser, t)
                est["FIX_NO"][(i, t)] = v
                est["FIX_GATE"][(i, t)] = None if (v is None or (abs(sup-t) > 5 if cl != "institutional" else sup != t)) else v
                est["M4A"][(i, t)] = V.m4a(pub[i], ind, t)[0]
                est["M3"][(i, t)] = V.m3(pub[i], ind, t)[0]
                va = V.m4a(pub[i], ind, t)[0]
                if va is None and ser:
                    va = ser[min(ser, key=lambda y: abs(y-t))]
                est["ADP_NO"][(i, t)] = va
            for t in V.TARGETS:
                tvv = {i: float(truth[i]["city"][V.YEARS.index(t)]) for i in truth}
                ct = V.cpi(tvv)
                base = {i: (pub[i]["city"][t]["v"] if t in pub[i]["city"] else None) for i in truth}
                for a in ARMS:
                    vv = dict(base); n = 0
                    for k, val in est[a].items():
                        if k[1] != t or val is None: continue
                        vv[k[0]] = val; n += 1
                    c = V.cpi(vv)
                    if c is not None: rep[a].append(abs(c-ct))
                    cov[a].append(n/(len(cases)/2))
        for a in ARMS:
            per[a].append((np.mean(rep[a]), np.mean(cov[a]), np.array(rep[a])))
        out["%d|%s" % (lvl, sid)] = {a: (float(np.mean(rep[a])), float(np.mean(cov[a]))) for a in ARMS}
        out["%d|%s|perrep" % (lvl, sid)] = {a: [float(x) for x in rep[a]] for a in ARMS}
    print("level", lvl, "done", flush=True)

print("\n=== means by level (average over A-D) and coverage")
for lvl, _ in LEVELS:
    row = {a: np.mean([out["%d|%s" % (lvl, s)][a][0] for s in "ABCD"]) for a in ARMS}
    cov = {a: np.mean([out["%d|%s" % (lvl, s)][a][1] for s in "ABCD"]) for a in ARMS}
    print(lvl, " ".join("%s %.3f (cov %.0f%%)" % (a, row[a], 100*cov[a]) for a in ARMS))
json.dump(out, open(OUTJSON,"w"))
print("\n=== per-scenario paired M4A - M3 at each level: d, se, |d|/se")
for lvl, _ in LEVELS:
    for sid in "ABCD":
        x = np.array(out["%d|%s|perrep" % (lvl, sid)]["M4A"]); y = np.array(out["%d|%s|perrep" % (lvl, sid)]["M3"])
        d = (x-y).mean(); se = (x-y).std(ddof=1)/np.sqrt(len(x))
        print(lvl, sid, "d %+.3f se %.3f  |d|/se %.1f" % (d, se, abs(d)/se))
print("\n=== paired M4A - FIX_GATE at the design point (level 0), per scenario")
for sid in "ABCD":
    x = np.array(out["0|%s|perrep" % sid]["M4A"]); y = np.array(out["0|%s|perrep" % sid]["FIX_GATE"])
    d = (x-y).mean(); se = (x-y).std(ddof=1)/np.sqrt(len(x))
    print(sid, "d %+.3f se %.3f" % (d, se))
json.dump(out, open(OUTJSON,"w"))

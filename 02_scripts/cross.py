import numpy as np, json, sys
import simcity as S

IND, IDX, TARGETS, YEARS = S.IND, S.IDX, S.TARGETS, S.YEARS

def fixed_est(sv, t):
    ys = sorted(sv)
    if t in sv: return sv[t]
    before = [y for y in ys if y < t]; after = [y for y in ys if y > t]
    if before and after:
        y0, y1 = before[-1], after[0]
        return sv[y0] + (sv[y1]-sv[y0])*(t-y0)/(y1-y0)
    if len(ys) >= 3:
        v = S.linfit(ys, [sv[y] for y in ys], t)
        if v is not None: return v
    return sv[min(ys, key=lambda y: abs(y-t))]

def assemble(pub, ind):
    kind = ind["kind"]
    series = {y: r["v"] for y, r in pub["city"].items()}
    for y in sorted(set(pub["gov"]) & set(pub["excl"])):
        if y in series: continue
        v = S._subtract(pub["gov"][y], pub["excl"][y], kind)
        if v is not None: series[y] = v
    sh = S.share_model(pub)
    for y in sorted(pub["gov"]):
        if y in series: continue
        series[y] = sh*pub["gov"][y]["v"] if sh is not None else pub["gov"][y]["v"]
    return series

def maxgap(sv):
    ys = sorted(sv)
    return max((b-a for a, b in zip(ys, ys[1:])), default=0)

def capped(sv, t):
    ys = sorted(sv)
    return min(abs(y-t) for y in ys) <= maxgap(sv)

ARMS = ("M3", "M4A", "FA", "AF", "M3c", "M4Ac")
SEED = S.SEED

def run(sid, reps):
    scen = S.SCEN[sid]
    acc = {a: [] for a in ARMS}
    cov = {a: 0 for a in ARMS}
    ncase = 0
    for r in range(reps):
        rng = np.random.default_rng(SEED + 100000*(ord(sid)-64) + r)
        truth = S.gen_truth(rng, scen)
        pub = {ind["id"]: S.gen_published(rng, ind, scen, truth[ind["id"]]) for ind in IND}
        errs = {a: [] for a in ARMS}
        for t in TARGETS:
            tv = {i: float(truth[i]["city"][YEARS.index(t)]) for i in truth}
            ct = S.cpi(tv)
            base = {i: (pub[i]["city"][t]["v"] if t in pub[i]["city"] else None) for i in truth}
            vals = {a: dict(base) for a in ARMS}
            for ind in IND:
                i = ind["id"]
                if t in pub[i]["city"]: continue
                ncase += 1
                cls, kind = ind["cls"], ind["kind"]
                # adaptive series
                ser = assemble(pub[i], ind)
                # M3 fixed series, fixed rule
                v3, _ = S.m3(pub[i], ind, t)
                # M4A adaptive series, adaptive rule
                v4, _ = S.m4a(pub[i], ind, t)
                # F-A: fixed series, adaptive rule
                vfa = None
                if not (cls == "institutional"):
                    vfa, _, _ = S.t_est({y: {"v": rr["v"]} for y, rr in pub[i]["city"].items()}, t, cls)
                # A-F: adaptive series, fixed rule
                vaf = fixed_est(ser, t) if ser else None
                for a, v in (("M3", v3), ("M4A", v4), ("FA", vfa), ("AF", vaf)):
                    if v is not None:
                        vals[a][i] = v
                        cov[a] += 1
                vals["M3c"][i] = v3 if (v3 is not None and capped(pub[i]["city"], t)) else None
                vals["M4Ac"][i] = v4 if (v4 is not None and ser and capped(ser, t)) else None
                if vals["M3c"][i] is not None: cov["M3c"] += 1
                if vals["M4Ac"][i] is not None: cov["M4Ac"] += 1
            for a in ARMS:
                c = S.cpi(vals[a])
                errs[a].append(abs(c-ct) if c is not None else np.nan)
        for a in ARMS:
            acc[a].append(float(np.nanmean(errs[a])) if not np.all(np.isnan(errs[a])) else np.nan)
    out = {}
    for a in ARMS:
        v = np.array(acc[a], float)
        out[a] = dict(mean=float(np.nanmean(v)), se=float(np.nanstd(v, ddof=1)/np.sqrt(len(v))),
                      cov=cov[a]/max(ncase, 1))
    return out

if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    res = {}
    for sid in "ABCDE":
        res[sid] = run(sid, reps)
        print(sid, json.dumps(res[sid]))
        sys.stdout.flush()
    json.dump(res, open("cross.json", "w"), indent=1)

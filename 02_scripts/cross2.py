import numpy as np, json, sys
import simcity as S
from cross import fixed_est, assemble, capped

IND, TARGETS, YEARS = S.IND, S.TARGETS, S.YEARS
SEED = S.SEED

def run(sid, reps):
    scen = S.SCEN[sid]
    pair = {k: [] for k in ("M3|AF", "M4A|AF", "M3|FA")}
    percase = {a: [] for a in ("M3", "M3c", "M4A", "M4Ac")}
    ncells = {a: 0 for a in percase}
    ntot = 0
    for r in range(reps):
        rng = np.random.default_rng(SEED + 100000*(ord(sid)-64) + r)
        truth = S.gen_truth(rng, scen)
        pub = {ind["id"]: S.gen_published(rng, ind, scen, truth[ind["id"]]) for ind in IND}
        pcerr = {a: [] for a in percase}
        pairerr = {pa: [] for pa in pair}
        for t in TARGETS:
            tv = {i: float(truth[i]["city"][YEARS.index(t)]) for i in truth}
            ct = S.cpi(tv)
            base = {i: (pub[i]["city"][t]["v"] if t in pub[i]["city"] else None) for i in truth}
            arm = {a: dict(base) for a in ("M3", "M4A", "AF", "FA", "M3c", "M4Ac")}
            for ind in IND:
                i = ind["id"]
                if t in pub[i]["city"]: continue
                ntot += 1
                cls = ind["cls"]
                ser = assemble(pub[i], ind)
                tr = float(truth[i]["city"][YEARS.index(t)])
                v3, _ = S.m3(pub[i], ind, t)
                v4, _ = S.m4a(pub[i], ind, t)
                vfa = None
                if cls != "institutional":
                    vfa, _, _ = S.t_est({y: {"v": rr["v"]} for y, rr in pub[i]["city"].items()}, t, cls)
                vaf = fixed_est(ser, t) if ser else None
                vals = dict(M3=v3, M4A=v4, AF=vaf, FA=vfa,
                            M3c=(v3 if v3 is not None and capped(pub[i]["city"], t) else None),
                            M4Ac=(v4 if v4 is not None and ser and capped(ser, t) else None))
                for a, v in vals.items():
                    if v is not None:
                        arm[a][i] = v
                        if a in ncells: ncells[a] += 1
                        if a in pcerr:
                            pcerr[a].append(abs(S.score(ind, v) - S.score(ind, tr)))
            for pa in pair:
                A, B = pa.split("|")
                common = set(arm[A]) & set(arm[B])
                vA = {i: (arm[A][i] if i in common else
                          (pub[i]["city"][t]["v"] if t in pub[i]["city"] else
                           float(truth[i]["city"][YEARS.index(t)]))) for i in truth}
                vB = {i: (arm[B][i] if i in common else
                          (pub[i]["city"][t]["v"] if t in pub[i]["city"] else
                           float(truth[i]["city"][YEARS.index(t)]))) for i in truth}
                cA, cB = S.cpi(vA), S.cpi(vB)
                if cA is not None and cB is not None:
                    pairerr[pa].append(abs(cA-ct) - abs(cB-ct))
        for pa in pair:
            if pairerr[pa]:
                pair[pa].append(float(np.mean(pairerr[pa])))
        for a in percase:
            percase[a].append(float(np.mean(pcerr[a])) if pcerr[a] else np.nan)
    out = dict(pair={k: dict(d=float(np.nanmean(v)), se=float(np.nanstd(v, ddof=1)/np.sqrt(len(v)))) for k, v in pair.items()},
               percase={a: dict(mae=float(np.nanmean(percase[a])), se=float(np.nanstd(percase[a], ddof=1)/np.sqrt(len(percase[a]))), cov=ncells[a]/max(ntot, 1)) for a in percase})
    return out

if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    res = {}
    for sid in "ABCDE":
        res[sid] = run(sid, reps)
        print(sid, json.dumps(res[sid]))
        sys.stdout.flush()
    json.dump(res, open("cross2.json", "w"), indent=1)

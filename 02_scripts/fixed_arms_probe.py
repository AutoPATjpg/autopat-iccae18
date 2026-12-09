import sys, numpy as np
VARPATH = sys.argv[1]
sys.argv = ['arms_e206.py', VARPATH]
import arms_e206 as E
V = E.V

def run(sid='A', reps=1000):
    scen = V.SCEN[sid]; rows = []
    for r in range(reps):
        rng = np.random.default_rng(V.SEED + 100000*(ord(sid)-64) + r)
        truth = V.gen_truth(rng, scen)
        pub = {ind["id"]: V.gen_published(rng, ind, scen, truth[ind["id"]]) for ind in V.IND}
        cases = [(ind["id"], t) for ind in V.IND for t in V.TARGETS if t not in pub[ind["id"]]["city"]]
        asm = {ind["id"]: E.assemble(pub[ind["id"]], ind) for ind in V.IND}
        city = {ind["id"]: {y: rr["v"] for y, rr in pub[ind["id"]]["city"].items()} for ind in V.IND}
        arms = ("A_city", "A_m3", "B_gate5", "B_strict")
        est = {a: {} for a in arms}; inst = {a: [] for a in arms}; cnt = {a: 0 for a in arms}
        ncase = len(cases)
        for (i, t) in cases:
            ind = V.IND[V.IDX[i]]; cl = ind["cls"]
            for a in arms:
                s = city[i] if cl == "institutional" else asm[i]
                if a == "A_m3":
                    v = V.m3(pub[i], ind, t)[0] if cl == "institutional" else E.fixed_est(s, t)[0]
                else:
                    v, tag, sup = E.fixed_est(s, t)
                    if v is not None and a in ("B_gate5", "B_strict"):
                        if cl == "institutional":
                            ok = (tag == "R1")
                        elif tag == "R1":
                            ok = True
                        elif a == "B_gate5":
                            ok = abs(sup - t) <= 5
                        else:
                            ok = abs(sup - t) <= 5
                            if ok and tag == "R3":
                                ys = sorted(s); before = [y for y in ys if y < t]; after = [y for y in ys if y > t]
                                ok = (t - before[-1] <= 5) and (after[0] - t <= 5)
                        if not ok: v = None
                est[a][(i, t)] = v
                if cl == "institutional":
                    tv = float(truth[i]["city"][V.YEARS.index(t)])
                    inst[a].append(abs(V.score(ind, v) - V.score(ind, tv)) if v is not None else None)
        errs = {a: [] for a in arms}
        for t in V.TARGETS:
            tvv = {i: float(truth[i]["city"][V.YEARS.index(t)]) for i in truth}
            ct = V.cpi(tvv)
            base = {i: (pub[i]["city"][t]["v"] if t in pub[i]["city"] else None) for i in truth}
            for a in arms:
                va = dict(base); n = 0
                for k, v in est[a].items():
                    if k[1] != t or v is None: continue
                    va[k[0]] = v; n += 1
                cnt[a] += n
                c = V.cpi(va)
                if c is not None: errs[a].append(abs(c - ct))
        rows.append({a: (np.mean(errs[a]), np.nanmean([x for x in inst[a] if x is not None]) if any(x is not None for x in inst[a]) else np.nan) for a in arms})
        if r == 0: nc = ncase
    print(f"scenario {sid}: {reps} reps, {nc} cases per rep")
    for a in arms:
        c = np.array([r[a][0] for r in rows]); ic = np.array([r[a][1] for r in rows])
        print(f"  {a:9s} composite {c.mean():.3f} (se {c.std(ddof=1)/np.sqrt(len(c)):.3f})  coverage {cnt[a]/reps/nc*100:.1f}%  institutional {(np.nanmean(ic) if np.isfinite(ic).any() else float('nan')):.3f}")
print("simcity:", VARPATH)
run('A')

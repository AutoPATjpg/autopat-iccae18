import os
"""
Omission-level sweep for the table of section 4.6, recomputed with the
identical-operations fixed arm (arms2.py, abstention off).

Columns: adaptive M4A (abstention on), fixed hierarchy M3 (the Table 6
comparator), fixed selection without abstention MFIX (the new arm: priority
list S1, S2, S3, S4, interp, fit, carry5 with a single five-year window), and
M4A coverage.

The publication-rate multiplier m is solved so that the expected share of
unpublished city cells is the target (20%, 40%, 60%); the published design is
m = 1. The multiplier scales every publication rate (city, governorate,
excluded area); the declared blackout windows stay closed.
"""
import sys, json, numpy as np
import reimpl3 as R, reimpl2 as R2
from arms2 import operations, fallback, FIXED_ORDER

OUT = os.environ.get("OUT", ".")
def _p(name):
    return os.path.join(OUT, name)

SEED = 20261207
TGT = {"20": 0.20, "40": 0.40, "60": 0.60, "design": None}


def exp_share(m):
    tot = 0.0; n = 0
    for i in range(R.NIND):
        p = min(1.0, R.P_CLASS[R.CLASSES[i]] * m)
        pv = np.full(R.NY, p)
        if i in R.BLACKOUT:
            a, b = R.BLACKOUT[i]
            pv[(R.t - (a - R.Y0) >= 0) & (R.t <= b - R.Y0)] = 0.0
        tot += pv.sum(); n += R.NY
    return 1.0 - tot / n


def solve_m(q):
    lo, hi = 1e-4, 60.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if exp_share(mid) > q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def mask_m(rng, m):
    cm = np.zeros((R.NIND, R.NY), bool); gm = np.zeros((R.NIND, R.NY), bool)
    em = np.zeros((R.NIND, R.NY), bool)
    for i in range(R.NIND):
        p = min(1.0, R.P_CLASS[R.CLASSES[i]] * m)
        pv = np.full(R.NY, p)
        if i in R.BLACKOUT:
            a, b = R.BLACKOUT[i]
            pv[(R.t >= a - R.Y0) & (R.t <= b - R.Y0)] = 0.0
        cm[i] = rng.random(R.NY) < pv
        gm[i] = rng.random(R.NY) < min(R.GOV_CAP, p * R.GOV_MULT)
        em[i] = rng.random(R.NY) < min(1.0, p * R.EXC_MULT)
    return cm, gm, em


def run_level(level, reps=1000, scens="ABCD"):
    q = TGT[level]
    m = 1.0 if q is None else solve_m(q)
    R.VOL_MODE = "rel"; R.ALIGN_INST = True; R2.M1_CITY_ONLY = True
    rng = np.random.default_rng(SEED)
    arms = ("M4A", "M3", "MFIX")
    rec = {(s, a): [] for s in scens for a in arms}
    cov = {(s, a): [] for s in scens for a in arms}
    om = {s: [] for s in scens}
    for scen in scens:
        for r in range(reps):
            city, exc, popc, pope = R.gen_latent(rng, scen)
            cm, gm, em = mask_m(rng, m)
            cv = np.zeros((R.NIND, R.NY)); ev = np.zeros((R.NIND, R.NY)); gv = np.zeros((R.NIND, R.NY))
            for i in range(R.NIND):
                for k in np.where(cm[i])[0]:
                    cv[i][k] = city[i][k] + rng.normal(0, R.meas_sd(i, city[i][k], R.N_CITY))
                for k in np.where(em[i])[0]:
                    ev[i][k] = exc[i][k] + rng.normal(0, R.meas_sd(i, exc[i][k], R.N_CITY))
                gt = city[i] + exc[i] if R.KIND[i] == "count" else (city[i] * popc + exc[i] * pope) / (popc + pope)
                for k in np.where(gm[i])[0]:
                    gv[i][k] = gt[k] + rng.normal(0, R.meas_sd(i, gt[k], R.N_GOV))
            om[scen].append(1.0 - cm.mean())
            vals = {a: {T: [None] * R.NIND for T in R.TI_G} for a in arms}
            for T in R.TI_G:
                for i in range(R.NIND):
                    cls = R.CLASSES[i]
                    s_all = R2.spatial_at(i, T, cv, ev, gv, cm, em, gm, popc, pope, True)
                    if cls == "institutional":
                        vals["M4A"][T][i] = float(cv[i][T]) if cm[i][T] else None
                    else:
                        vals["M4A"][T][i] = s_all if s_all is not None else R2.temporal(cm[i], cv[i], T, cls, True)
                    vals["M3"][T][i] = s_all if s_all is not None else R2.temporal(cm[i], cv[i], T, cls, False)
                    o = operations(i, T, cv, ev, gv, cm, em, gm, popc, pope)
                    vf = next((o[k] for k in FIXED_ORDER if o[k] is not None), None)
                    vals["MFIX"][T][i] = vf if vf is not None else fallback(i, T, cv, gv, cm, gm)
            for T in R.TI_G:
                tsc = [R.score(i, float(city[i][T])) for i in range(R.NIND)]
                tc = R.composite_scores(tsc)
                for a in arms:
                    sc = [None if vals[a][T][i] is None else R.score(i, float(vals[a][T][i])) for i in range(R.NIND)]
                    c = R.composite_scores(sc)
                    rec[(scen, a)].append(np.nan if c is None else abs(c - tc))
                    cov[(scen, a)].append(sum(v is not None for v in sc) / R.NIND)
        print("  ", scen, "done", flush=True)
    out = {"level": level, "target": q, "multiplier": m, "exp_omission": exp_share(m),
           "reps": reps, "arms": {}}
    for a in arms:
        e = {}
        for s in scens:
            v = np.array(rec[(s, a)]); v = v[~np.isnan(v)]
            e[s] = dict(mean=float(v.mean()), se=float(v.std(ddof=1) / np.sqrt(len(v))),
                        coverage=float(100 * np.mean(cov[(s, a)])))
        allv = np.concatenate([[np.nanmean(rec[(s, a)])] for s in scens])
        per_rep = np.mean([rec[(s, a)] for s in scens], axis=0)
        out["arms"][a] = dict(scen=e, ad_mean=float(np.nanmean(per_rep)),
                              ad_se=float(np.nanstd(per_rep, ddof=1) / np.sqrt(len(per_rep))),
                              ad_cov=float(100 * np.mean([np.mean(cov[(s, a)]) for s in scens])))
    out["realised_omission"] = {s: float(100 * np.mean(om[s])) for s in scens}
    json.dump(out, open(_p("omit_%s.json" % level), "w"), indent=1)
    print(level, "m=%.4f" % m, "exp_om=%.3f" % exp_share(m),
          {s: round(out["realised_omission"][s], 1) for s in scens})
    for a in arms:
        o = out["arms"][a]
        print("  %-5s A %.3f (%.3f) | A-D %.3f (%.3f) cov %.0f%%" % (
            a, o["scen"]["A"]["mean"], o["scen"]["A"]["se"], o["ad_mean"], o["ad_se"], o["ad_cov"]))


if __name__ == "__main__":
    for lv in sys.argv[1:]:
        run_level(lv)

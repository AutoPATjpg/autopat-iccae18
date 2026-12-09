import os
"""
2x2 with a common operation set (reviewer's isolation request).

Both arms draw on the same seven operations, computed in the same way:
  S1  city observation at the target year
  S2  governorate value minus the excluded area (population-weighted; counts subtract)
  S3  governorate value at T scaled by the median city/governorate ratio
  S4  governorate observation at T
  interp  linear interpolation between the bracketing city years (gap <= 10)
  fit     least-squares line on the city series (>= 3 points, >= 4 for volatile)
  carry5  nearest city observation within five years

  adaptive selection (A): the operation is chosen per indicator-year and depends
      on that cell - the spatial hierarchy S1->S4, then a temporal rule that
      branches on the indicator's class and on the gap length (institutional
      cells never carry; this is the paper's M4A).
  fixed selection (F): one priority list for every indicator-year, with no
      dependence on class or gap: S1, S2, S3, S4, interp, fit, carry5.
  abstention on: if the arm's rule yields nothing, the indicator-year is dropped.
  abstention off: it falls back to the nearest city observation, then the
      governorate observation at T, then the nearest governorate observation,
      then the population level.

Scenario A, v4 configuration, seed 20261207, 1000 repetitions.
"""
import json, numpy as np
import reimpl3 as R, reimpl2 as R2

OUT = os.environ.get("OUT", ".")
def _p(name):
    return os.path.join(OUT, name)

SC = R.score
CLS = R.CLASSES
OPS = ["S1", "S2", "S3", "S4", "interp", "fit", "carry5"]
FIXED_ORDER = ["S1", "S2", "S3", "S4", "interp", "fit", "carry5"]
GLOBAL_WIN = 5
LAST = {"n": 0}


def operations(i, T, cv, ev, gv, cm, em, gm, popc, pope):
    o = dict.fromkeys(OPS)
    if cm[i][T]:
        o["S1"] = float(cv[i][T])
    if gm[i][T] and em[i][T]:
        if R.KIND[i] == "count":
            o["S2"] = float(gv[i][T] - ev[i][T])
        elif (popc[T] - pope[T]) > 1e-6:
            o["S2"] = float((gv[i][T] * popc[T] - ev[i][T] * pope[T]) / (popc[T] - pope[T]))
    if gm[i][T]:
        o["S4"] = float(gv[i][T])
        common = cm[i] & gm[i]
        if common.sum() >= 2:
            ratio = float(np.median(cv[i][common] / np.maximum(gv[i][common], 1e-6)))
            o["S3"] = ratio * float(gv[i][T])
    yrs = np.where(cm[i])[0]
    if len(yrs):
        below = yrs[yrs < T]; above = yrs[yrs > T]
        if len(below) and len(above) and (above[0] - below[-1]) <= 10:
            a, b = int(below[-1]), int(above[0])
            o["interp"] = float(cv[i][a] + (cv[i][b] - cv[i][a]) * (T - a) / (b - a))
        need = 4 if CLS[i] == "volatile" else 3
        if len(yrs) >= need:
            co = np.polyfit(yrs.astype(float), cv[i][yrs], 1)
            o["fit"] = float(np.polyval(co, T))
        d = np.abs(yrs - T); j = int(np.argmin(d))
        if d[j] <= GLOBAL_WIN:
            o["carry5"] = float(cv[i][yrs[j]])
    return o


def fallback(i, T, cv, gv, cm, gm):
    yrs = np.where(cm[i])[0]
    if len(yrs):
        return float(cv[i][yrs[int(np.argmin(np.abs(yrs - T)))]])
    gy = np.where(gm[i])[0]
    if gm[i][T]:
        return float(gv[i][T])
    if len(gy):
        return float(gv[i][gy[int(np.argmin(np.abs(gy - T)))]])
    LAST["n"] += 1
    return float(R.LEVEL[i])


def estimate(cv, ev, gv, cm, em, gm, popc, pope):
    """Per target year: the four arms plus each single fixed operation."""
    out = {}
    for T in R.TI_G:
        arms = {a: [None] * R.NIND for a in ("AA", "AN", "FA", "FN")}
        single = {o: [None] * R.NIND for o in OPS}
        for i in range(R.NIND):
            cls = CLS[i]
            if cls == "institutional":
                va = float(cv[i][T]) if cm[i][T] else None
            else:
                s_all = R2.spatial_at(i, T, cv, ev, gv, cm, em, gm, popc, pope, True)
                va = s_all if s_all is not None else R2.temporal(cm[i], cv[i], T, cls, True)
            o = operations(i, T, cv, ev, gv, cm, em, gm, popc, pope)
            vf = next((o[k] for k in FIXED_ORDER if o[k] is not None), None)
            fb = None
            arms["AA"][i] = va
            arms["FA"][i] = vf
            if va is None:
                fb = fallback(i, T, cv, gv, cm, gm)
            arms["AN"][i] = va if va is not None else fb
            arms["FN"][i] = vf if vf is not None else (fb if fb is not None else fallback(i, T, cv, gv, cm, gm))
            for k in OPS:
                single[k][i] = o[k]
        out[T] = dict(arms=arms, single=single)
    return out


def main(reps=1000, seed=20261207):
    R.VOL_MODE = "rel"; R.ALIGN_INST = True; R2.M1_CITY_ONLY = True
    rng = np.random.default_rng(seed)
    keys = ["AA", "AN", "FA", "FN"] + ["op:" + o for o in OPS]
    rec = {k: {"av": [], "z": [], "cov": [], "inst": [], "instcov": []} for k in keys}
    for r in range(reps):
        city, exc, popc, pope = R.gen_latent(rng, "A")
        cm, gm, em = R.make_mask(rng, "A", city)
        cv = np.zeros((R.NIND, R.NY)); ev = np.zeros((R.NIND, R.NY)); gv = np.zeros((R.NIND, R.NY))
        for i in range(R.NIND):
            for k in np.where(cm[i])[0]:
                cv[i][k] = city[i][k] + rng.normal(0, R.meas_sd(i, city[i][k], R.N_CITY))
            for k in np.where(em[i])[0]:
                ev[i][k] = exc[i][k] + rng.normal(0, R.meas_sd(i, exc[i][k], R.N_CITY))
            gt = city[i] + exc[i] if R.KIND[i] == "count" else (city[i] * popc + exc[i] * pope) / (popc + pope)
            for k in np.where(gm[i])[0]:
                gv[i][k] = gt[k] + rng.normal(0, R.meas_sd(i, gt[k], R.N_GOV))
        est = estimate(cv, ev, gv, cm, em, gm, popc, pope)
        for T in R.TI_G:
            tsc = [SC(i, float(city[i][T])) for i in range(R.NIND)]
            tc = R.composite_scores(tsc)
            for k in keys:
                vals = est[T]["arms"][k] if k in est[T]["arms"] else est[T]["single"][k[3:]]
                sc = [None if vals[i] is None else SC(i, float(vals[i])) for i in range(R.NIND)]
                c = R.composite_scores(sc)
                rec[k]["av"].append(np.nan if c is None else abs(c - tc))
                rec[k]["z"].append(abs(R.composite_zero(sc) - tc))
                rec[k]["cov"].append(sum(v is not None for v in sc) / R.NIND)
                ie = [abs(sc[i] - tsc[i]) for i in range(R.NIND) if CLS[i] == "institutional" and sc[i] is not None]
                rec[k]["inst"].append(np.mean(ie) if ie else np.nan)
                rec[k]["instcov"].append(len(ie) / 2.0)
    out = {"_reps": reps, "_lastresort": LAST["n"], "_win": GLOBAL_WIN}
    for k in keys:
        av = np.array(rec[k]["av"]); z = np.array(rec[k]["z"])
        nav = int(np.isnan(av).sum()); av = av[~np.isnan(av)]
        ie = np.array([x for x in rec[k]["inst"] if not np.isnan(x)])
        out[k] = dict(comp_av=float(av.mean()), se_av=float(av.std(ddof=1) / np.sqrt(len(av))),
                      comp_z=float(z.mean()), se_z=float(z.std(ddof=1) / np.sqrt(len(z))),
                      coverage=float(100 * np.mean(rec[k]["cov"])),
                      inst_err=float(ie.mean()) if len(ie) else float("nan"),
                      inst_cov=float(100 * np.mean(rec[k]["instcov"])),
                      empty_composite_runs=nav)
    pairs = {}
    for name, x, y in (("abstention|adaptive", "AA", "AN"), ("abstention|fixed", "FA", "FN"),
                       ("adaptive|abstain", "AA", "FA"), ("adaptive|no-abstain", "AN", "FN")):
        d = np.array(rec[x]["av"]) - np.array(rec[y]["av"])
        pairs[name] = (float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))))
    out["_paired"] = pairs
    json.dump(out, open(_p("out_arms2.json"), "w"), indent=1)
    for k in keys:
        o = out[k]
        print("%-10s av %.3f (%.3f)  z %6.2f  cov %5.1f%%  inst %5.2f (%4.0f%%)" % (
            k, o["comp_av"], o["se_av"], o["comp_z"], o["coverage"], o["inst_err"], o["inst_cov"]))
    for k, v in pairs.items():
        print("paired", k, "%+.3f (%.3f)" % v)
    print("last-resort", LAST["n"])


if __name__ == "__main__":
    main()

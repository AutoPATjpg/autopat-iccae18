import os
"""
Four arms: adaptive selection (yes/no) x abstention (yes/no), scenario A,
on the v4 configuration (volatility as % of level, institutional series
aligned per year to the mean score of the other 17, M1 city-only).

  adaptive yes = the estimator picks its support route per indicator-year:
                 spatial hierarchy S1 -> S2 -> S3 -> S4, then the temporal
                 rule chosen by gap length and the indicator's class.
  adaptive no  = one fixed rule for every indicator-year: the city series
                 alone, nearest-in-time carry with the class window
                 (interpolate / regress / carry inside the window).
  abstain yes  = when the rule cannot support a value, the indicator-year is
                 dropped (empty), as M4A does.
  abstain no   = a dropped value falls back to the nearest city observation,
                 then the governorate observation at T, then the nearest
                 governorate observation, then the population level.
"""
import json, numpy as np
import reimpl3 as R, reimpl2 as R2

OUT = os.environ.get("OUT", ".")
def _p(name):
    return os.path.join(OUT, name)

W = R2.W
SC = R.score
ARMS = [("AA", "adaptive selection: yes, abstention: yes"),
        ("AN", "adaptive selection: yes, abstention: no"),
        ("FA", "adaptive selection: no, abstention: yes"),
        ("FN", "adaptive selection: no, abstention: no")]
NLAST = {"count": 0}


def fallback(i, T, cv, gv, cm, gm):
    yrs = np.where(cm[i])[0]
    if len(yrs):
        j = int(yrs[np.argmin(np.abs(yrs - T))])
        return float(cv[i][j])
    gy = np.where(gm[i])[0]
    if gm[i][T]:
        return float(gv[i][T])
    if len(gy):
        j = int(gy[np.argmin(np.abs(gy - T))])
        return float(gv[i][j])
    NLAST["count"] += 1
    return float(R.LEVEL[i])


def arms_est(cv, ev, gv, cm, em, gm, popc, pope):
    out = {}
    for T in R.TI_G:
        vals = {a: [None] * R.NIND for a, _ in ARMS}
        for i in range(R.NIND):
            cls = R.CLASSES[i]
            if cls == "institutional":
                va = float(cv[i][T]) if cm[i][T] else None
            else:
                s_all = R2.spatial_at(i, T, cv, ev, gv, cm, em, gm, popc, pope, True)
                va = s_all if s_all is not None else R2.temporal(cm[i], cv[i], T, cls, True)
            vf = R2.temporal(cm[i], cv[i], T, cls, True)
            vals["AA"][i] = va
            vals["FA"][i] = vf
            vals["AN"][i] = va if va is not None else fallback(i, T, cv, gv, cm, gm)
            vals["FN"][i] = vf if vf is not None else fallback(i, T, cv, gv, cm, gm)
        out[T] = vals
    return out


def main(reps=1000, seed=20261207):
    R.VOL_MODE = "rel"
    R.ALIGN_INST = True                       # per-year alignment (v4)
    R2.M1_CITY_ONLY = True
    rng = np.random.default_rng(seed)
    rec = {a: {"av": [], "z": [], "cov": []} for a, _ in ARMS}
    cls = {a: {} for a, _ in ARMS}
    for r in range(reps):
        city, exc, popc, pope = R.gen_latent(rng, "A")
        cm, gm, em = R.make_mask(rng, "A", city)
        cv = np.zeros((R.NIND, R.NY)); ev = np.zeros((R.NIND, R.NY)); gv = np.zeros((R.NIND, R.NY))
        for i in range(R.NIND):
            for k in np.where(cm[i])[0]:
                cv[i][k] = city[i][k] + rng.normal(0, R.meas_sd(i, city[i][k], R.N_CITY))
            for k in np.where(em[i])[0]:
                ev[i][k] = exc[i][k] + rng.normal(0, R.meas_sd(i, exc[i][k], R.N_CITY))
            if R.KIND[i] == "count":
                gt = city[i] + exc[i]
            else:
                gt = (city[i] * popc + exc[i] * pope) / (popc + pope)
            for k in np.where(gm[i])[0]:
                gv[i][k] = gt[k] + rng.normal(0, R.meas_sd(i, gt[k], R.N_GOV))
        est = arms_est(cv, ev, gv, cm, em, gm, popc, pope)
        for T in R.TI_G:
            tsc = [SC(i, float(city[i][T])) for i in range(R.NIND)]
            tc = R.composite_scores(tsc)
            for a, _ in ARMS:
                sc = [None if est[T][a][i] is None else SC(i, float(est[T][a][i]))
                      for i in range(R.NIND)]
                c = R.composite_scores(sc); c0 = R.composite_zero(sc)
                rec[a]["av"].append(abs(c - tc)); rec[a]["z"].append(abs(c0 - tc))
                rec[a]["cov"].append(sum(v is not None for v in sc) / R.NIND)
                for i in range(R.NIND):
                    if sc[i] is not None:
                        d = cls[a].setdefault(R.CLASSES[i], [0.0, 0])
                        d[0] += abs(sc[i] - tsc[i]); d[1] += 1
    out = {}
    for a, lab in ARMS:
        av = np.array(rec[a]["av"]); z = np.array(rec[a]["z"]); cov = np.array(rec[a]["cov"])
        out[a] = dict(label=lab, comp_av=float(av.mean()), se_av=float(av.std(ddof=1) / np.sqrt(len(av))),
                      comp_z=float(z.mean()), se_z=float(z.std(ddof=1) / np.sqrt(len(z))),
                      coverage=float(100 * cov.mean()),
                      class_err={c: v[0] / v[1] for c, v in cls[a].items()})
    pairs = {}
    for name, x, y in (("abstention|adaptive", "AA", "AN"), ("abstention|fixed", "FA", "FN"),
                       ("adaptive|abstain", "AA", "FA"), ("adaptive|no-abstain", "AN", "FN")):
        d = np.array(rec[x]["av"]) - np.array(rec[y]["av"])
        pairs[name] = (float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))))
    out["_paired"] = pairs
    out["_reps"] = reps
    out["_lastresort"] = NLAST["count"]
    json.dump(out, open(_p("out_arms.json"), "w"), indent=1)
    for a, _ in ARMS:
        o = out[a]
        print(a, "av %.3f (%.3f)  z %.3f (%.3f)  cov %.1f%%  inst %.2f" % (
            o["comp_av"], o["se_av"], o["comp_z"], o["se_z"], o["coverage"],
            o["class_err"]["institutional"]))
    for k, v in pairs.items():
        print("paired", k, "%+.3f (%.3f)" % v)
    print("last-resort uses", NLAST["count"], "of", reps * len(R.TI_G) * R.NIND * 2)


if __name__ == "__main__":
    main()

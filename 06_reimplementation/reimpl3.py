"""
Pass 3: the same estimator pipeline with the full generator parameter table
(per-indicator volatility, standardisation rules and thresholds, the three
named blackout windows, the initial city-excluded gap, the population rule).

The estimator now works on raw indicator values and the score scale is applied
only when the error and the composite are computed, so that count, ratio,
min_obj and max_obj indicators are transformed exactly once.
"""
import os
import numpy as np
import math
import reimpl2 as R2

OUT = os.environ.get("OUT", ".")
def _p(name):
    return os.path.join(OUT, name)

NAMES = ["CPI-1.2", "CPI-1.3", "CPI-1.4", "CPI-1.5", "CPI-2.1", "CPI-3.1", "CPI-QOL-1.1",
         "CPI-ES-1.2", "CPI-ES-1.3", "CPI-ID-5.1", "CPI-UGL-1.1", "IPUMS-PPR", "IPUMS-LFP",
         "IPUMS-S60", "IPUMS-SEC", "IPUMS-HHS", "IPUMS-POP", "CPI-UGL-2.2", "CPI-UGL-1.2"]
CLASSES = ["slow", "cumulative", "slow", "cumulative", "slow", "fast", "slow", "volatile",
           "fast", "cumulative", "event", "slow", "fast", "cumulative", "cumulative", "slow",
           "cumulative", "institutional", "institutional"]
VOL = np.array([0.5, 0.8, 0.4, 0.7, 0.5, 1.1, 0.25, 4.0, 0.15, 2.5, 1.5, 0.02, 0.9, 0.10,
                0.9, 0.03, 18000.0, 2.0, 0.05])
STD = [("minmax", 50.0, 100.0), ("minmax", 15.0, 100.0), ("id",), ("minmax", 2.5, 57.8),
       ("minmax", 15.0, 99.9), ("minmax", 1.0, 28.2), ("minmax", 45.33, 83.48),
       ("max_obj", 10.0), ("minmax", 0.01, 44.20), ("min_obj", 100.0), ("id",),
       ("minmax", 0.5, 3.0), ("minmax", 30.0, 70.0), ("minmax", 2.0, 20.0),
       ("minmax", 5.0, 80.0), ("rev",), ("minmax", 2.0e6, 6.0e6), ("rev",),
       ("minmax", 0.0, 1.0)]
GAP = np.array([7.4, 12.0, 2.6, 9.0, 6.2, -2.5, 1.8, -6.0, -0.3, 14.0, 5.0, 0.12, -3.0,
                -0.4, 8.0, -0.25, 0.0, 3.0, 0.05])
LEVEL = np.array([72.0, 55.0, 62.0, 28.0, 58.0, 14.0, 63.0, 6.0, 20.0, 140.0, 60.0, 1.6,
                  48.0, 9.0, 45.0, 4.5, 3.2e6, 32.0, 0.55])
KIND = ["pct", "pct", "pct", "ratio", "pct", "ratio", "pct", "ratio", "ratio", "count", "pct",
        "ratio", "pct", "count", "pct", "count", "count", "count", "ratio"]
BLACKOUT = {1: (2012, 2016), 9: (2013, 2017), 17: (2008, 2011)}
DRIFT_K = {"slow": 0.30, "cumulative": 0.50, "fast": 0.60, "volatile": 0.10,
           "event": 0.0, "institutional": 0.06}
ELEC = [2005, 2010, 2015, 2020]
P_CLASS = {"slow": 0.20, "fast": 0.26, "cumulative": 0.15, "volatile": 0.11,
           "event": 0.14, "institutional": 0.09}
GOV_MULT, GOV_CAP, EXC_MULT, E_FACTOR = 3.2, 0.95, 1.2, 0.45
DEFF, N_CITY, N_GOV = 2.0, 1200, 2600
POP = dict(city0=3.2e6, excl0=6.2e5, g_city=0.017, g_excl=0.023,
           g_city_D=0.008, g_excl_D=0.030, div=0.012)
VOL_MODE = 'abs'
ALIGN_INST = False      # shift the institutional series so their score tracks the mean of the other 17
PHI = {"slow": 0.5, "cumulative": 0.5, "fast": 0.65, "volatile": 0.85, "event": 0.5}
NIND = 19
NY = 25
Y0 = 2000
TI_G = (14, 24)
t = np.arange(NY)

# hand the estimator modules the pass-3 structure
R2.CLASSES = CLASSES
R2.KIND2 = KIND
R2.BLACKOUT = BLACKOUT
R2.NIND = NIND
R2.TI_G = TI_G


def score(i, v):
    r = STD[i]
    if r[0] == "id":
        s = v
    elif r[0] == "minmax":
        s = 100.0 * (v - r[1]) / (r[2] - r[1])
    elif r[0] == "max_obj":
        s = 100.0 * v / r[1]
    elif r[0] == "min_obj":
        s = 100.0 * r[1] / v if v > 0 else 0.0
    else:                                     # rev
        s = 100.0 - v
    return float(np.clip(s, 0.0, 100.0))


def raw_for_score(i, target):
    r = STD[i]
    if r[0] == "id":
        return target
    if r[0] == "minmax":
        return r[1] + (r[2] - r[1]) * target / 100.0
    if r[0] == "max_obj":
        return r[1] * target / 100.0
    if r[0] == "min_obj":
        return r[1] * 100.0 / target
    return 100.0 - target


def score_vec(i, arr):
    return np.array([score(i, float(x)) for x in np.atleast_1d(arr)])


def ar1(rng, phi, sd, n=NY):
    e = np.zeros(n)
    if sd <= 0:
        return e
    s = sd / math.sqrt(1.0 - phi * phi)
    e[0] = rng.normal(0, sd)
    for k in range(1, n):
        e[k] = phi * e[k - 1] + rng.normal(0, s)
    return e


def gen_latent(rng, scen):
    """Raw-unit latent truth at city and excluded-area level plus populations."""
    Td = np.empty((NIND, NY))
    Nz = np.zeros((NIND, NY))
    vv = VOL if VOL_MODE == "abs" else np.abs(VOL) / 100.0 * np.abs(LEVEL)
    drift = np.array([DRIFT_K[CLASSES[i]] * vv[i] for i in range(NIND)])
    for i in range(NIND):
        c = CLASSES[i]
        L = LEVEL[i]
        if c == "slow":
            Td[i] = L + drift[i] * t
            Nz[i] = ar1(rng, PHI["slow"], vv[i])
        elif c == "cumulative":
            acc = 1.0 + 0.045 * t if scen == "B" else np.ones(NY)
            inc = np.maximum(drift[i] * acc + rng.normal(0, 0.35 * vv[i], NY), 0.0)
            Td[i] = L + np.cumsum(inc)
            Nz[i] = ar1(rng, PHI["cumulative"], 0.4 * vv[i])
        elif c == "fast":
            acc = 1.0 + 0.045 * t if scen == "B" else np.ones(NY)
            Td[i] = L + drift[i] * np.cumsum(acc)
            Nz[i] = ar1(rng, PHI["fast"], vv[i])
        elif c == "volatile":
            Td[i] = L + drift[i] * t
            Nz[i] = ar1(rng, PHI["volatile"], vv[i])
        elif c == "event":
            v = np.full(NY, L)
            for y in ELEC:
                v[(t >= y - Y0)] += float(rng.choice([-1.0, 1.0])) * 1.5 * vv[i]
            Td[i] = v
            Nz[i] = ar1(rng, PHI["event"], vv[i])
        else:
            Td[i] = L + drift[i] * t
            Nz[i] = np.concatenate([[0.0], np.cumsum(rng.normal(0, vv[i], NY - 1))])

    if scen == "B":
        for i in range(NIND):
            if CLASSES[i] == "cumulative":
                ceil = STD[i][2] if STD[i][0] == "minmax" else None
                if ceil is None:
                    continue
                for y in (2008, 2016):
                    k = y - Y0
                    Td[i][k:] += 0.12 * (ceil - Td[i][k])
    elif scen == "C":
        for i in range(NIND):
            if CLASSES[i] in ("fast", "volatile"):
                for y in (2011, 2016):
                    k = y - Y0
                    Td[i][k:] += (-2.5 * vv[i]) * np.exp(-(t[k:] - k) / 3.0)

    city = Td + Nz

    if ALIGN_INST:
        others = [j for j in range(NIND) if CLASSES[j] != "institutional"]
        tgt = np.array([np.mean([score(j, float(city[j][k])) for j in others]) for k in range(NY)])
        cur = np.array([(score(17, float(city[17][k])) + score(18, float(city[18][k]))) / 2.0
                        for k in range(NY)])
        shift = tgt - cur
        for i in (17, 18):
            for k in range(NY):
                s_new = float(np.clip(score(i, float(city[i][k])) + shift[k], 0.0, 100.0))
                city[i][k] = raw_for_score(i, s_new)

    if scen == "D":
        gap = GAP[:, None] * ((1.0 + POP["div"]) ** t)[None, :]
    else:
        gap = np.repeat(GAP[:, None], NY, axis=1)
    exc = city - gap

    gc = POP["g_city_D"] if scen == "D" else POP["g_city"]
    ge = POP["g_excl_D"] if scen == "D" else POP["g_excl"]
    popc = POP["city0"] * ((1.0 + gc) ** t)
    pope = POP["excl0"] * ((1.0 + ge) ** t)
    return city, exc, popc, pope


def make_mask(rng, scen, city):
    cmask = np.zeros((NIND, NY), bool)
    gmask = np.zeros((NIND, NY), bool)
    emask = np.zeros((NIND, NY), bool)
    for i in range(NIND):
        p = P_CLASS[CLASSES[i]]
        if scen == "E":
            p *= E_FACTOR
        pv = np.full(NY, p)
        if scen == "E":
            sc = np.array([score(i, v) for v in city[i]])
            pv = np.where(sc < np.median(sc), pv * 0.40, pv)
        if i in BLACKOUT:
            a, b = BLACKOUT[i]
            pv[(t >= a - Y0) & (t <= b - Y0)] = 0.0
        cmask[i] = rng.random(NY) < pv
        gmask[i] = rng.random(NY) < min(GOV_CAP, p * GOV_MULT)
        emask[i] = rng.random(NY) < min(1.0, p * EXC_MULT)
    return cmask, gmask, emask


def meas_sd(i, v, n):
    if KIND[i] == "count":
        return 0.01 * abs(v)
    if KIND[i] == "ratio":
        return 0.02 * abs(v)
    p = min(max(v, 0.5), 99.5) / 100.0
    return 100.0 * math.sqrt(DEFF * p * (1.0 - p) / n)


def composite_scores(vals):
    W = R2.W
    have = np.array([v is not None for v in vals])
    if not have.any():
        return None
    x = np.array([vals[i] for i in range(NIND) if have[i]])
    return float((W[have] * x).sum() / W[have].sum())


def composite_zero(vals):
    W = R2.W
    x = np.array([0.0 if v is None else v for v in vals])
    return float((W * x).sum() / W.sum())


def run(reps=1000, seed=20261207, verbose=True, scens="ABCDE", vol_mode=None,
        align_inst=False, m1_city_only=False, align_dyn=False):
    global VOL_MODE, ALIGN_INST
    ALIGN_INST = align_dyn
    R2.M1_CITY_ONLY = m1_city_only
    if align_inst:
        others = [i for i in range(NIND) if CLASSES[i] != "institutional"]
        tgt = float(np.mean([score(i, LEVEL[i]) for i in others]))
        for i in (17, 18):
            LEVEL[i] = raw_for_score(i, tgt)
        print("aligned institutional raw levels:", round(LEVEL[17], 3), round(LEVEL[18], 3),
              "target score", round(tgt, 2), "-> scores", round(score(17, LEVEL[17]), 2),
              round(score(18, LEVEL[18]), 2), flush=True)
    if vol_mode is not None:
        VOL_MODE = vol_mode
    rng = np.random.default_rng(seed)
    rows = []
    comp = []
    dist = np.zeros(6, int)
    for scen in scens:
        for r in range(reps):
            city, exc, popc, pope = gen_latent(rng, scen)
            cm, gm, em = make_mask(rng, scen, city)
            cv = np.zeros((NIND, NY)); ev = np.zeros((NIND, NY)); gv = np.zeros((NIND, NY))
            for i in range(NIND):
                for k in np.where(cm[i])[0]:
                    cv[i][k] = city[i][k] + rng.normal(0, meas_sd(i, city[i][k], N_CITY))
                for k in np.where(em[i])[0]:
                    ev[i][k] = exc[i][k] + rng.normal(0, meas_sd(i, exc[i][k], N_CITY))
                if KIND[i] == "count":
                    gt = city[i] + exc[i]
                else:
                    gt = (city[i] * popc + exc[i] * pope) / (popc + pope)
                for k in np.where(gm[i])[0]:
                    gv[i][k] = gt[k] + rng.normal(0, meas_sd(i, gt[k], N_GOV))
            for i in range(NIND):
                for T in TI_G:
                    if cm[i][T]:
                        dist[0] += 1
                    else:
                        yrs = np.where(cm[i])[0]
                        if len(yrs) == 0:
                            dist[5] += 1
                        else:
                            d = int(np.min(np.abs(yrs - T)))
                            dist[1 if d <= 2 else 2 if d <= 5 else 3] += 1
            est = R2.estimate_rep(city, exc, popc, pope, cv, ev, gv, cm, em, gm)
            truth_score = {T: [score(i, float(city[i][T])) for i in range(NIND)] for T in TI_G}
            truth_comp = {T: composite_scores(truth_score[T]) for T in TI_G}
            for T in TI_G:
                sc = {m: [None if est[T][m][i] is None else score(i, float(est[T][m][i]))
                          for i in range(NIND)] for m in R2.METHODS}
                for m in R2.METHODS:
                    for i in range(NIND):
                        if sc[m][i] is not None:
                            rows.append((scen, r, T, m, i, CLASSES[i],
                                         abs(sc[m][i] - truth_score[T][i])))
                matched = [i for i in range(NIND) if all(sc[m][i] is not None for m in R2.METHODS)]
                for m in R2.METHODS:
                    if matched:
                        e = float(np.mean([abs(sc[m][i] - truth_score[T][i]) for i in matched]))
                        rows.append((scen, r, T, m + "_matched", -1, "matched", e))
                for m in R2.METHODS:
                    c = composite_scores(sc[m]); c0 = composite_zero(sc[m])
                    comp.append((scen, r, T, m, None if c is None else abs(c - truth_comp[T]),
                                 abs(c0 - truth_comp[T]), len(matched)))
        if verbose:
            print("scenario", scen, "done", flush=True)
    return rows, comp, dist

"""
Second pass of the independent implementation, now driven by the generator
parameters supplied from the original code (publication rates, design effect
and sample sizes, AR(1) coefficients, B/C/D mechanisms, institutional random
walk, blackout windows, election years).

Still written as an estimator pipeline from sections 2-4 of the paper; the
parameters only replace constants I had invented in pass 1.

INTERPRETATIONS THAT REMAIN (see report):
 a  Per-indicator volatility and base level are not in the parameter list; drawn
    per class: slow/cumulative U(0.8,1.6), fast U(1.2,2.2), volatile U(4,6),
    event U(0.6,1.2); base level U(28,62) score points.
 b  Standardisation thresholds ("published") are not in the list: percentage and
    mean indicators are taken as already on the 0-100 score scale; the 32.0-day
    institutional indicator is mapped with 0-60 days -> 0-100; the 0-1
    institutional indicator with 0-1 -> 0-100.
 c  Election years (2005, 2010, 2015, 2020) drive the event-linked indicator: a
    persistent step of +-1.5 x its volatility at each election year.
 d  Institutional indicators have no governorate series (city-only records).
    Without this, S3/S4 rescues them and the institutional error cannot reach the
    paper's 12.63.
 e  Spatial operations are evaluated at the support (target) year in the order
    S1, S2, S3, S4; the temporal rule then acts on the city-observation series.
    This differs from pass 1, which built a dense per-year spatial series.
 f  CPI acceptance thresholds 0.25 / 0.5 / 1.0 points are declared but have no
    stated role in the estimator; they are not used.
 g  Reference error (1.5 x measurement sd) is not used in the main run.
"""
import os
import numpy as np
import csv, math, sys, time, json

OUT = os.environ.get("OUT", ".")
def _p(name):
    return os.path.join(OUT, name)

SEED = 20261207
Y0 = 2000
NY = 25
TARGETS = (2014, 2024)
TI = (14, 24)
TI_G = (14, 24)
NIND = 19
SCENARIOS = "ABCDE"
ELEC = [2005, 2010, 2015, 2020]

DIM_NAMES = ["employment", "services", "education_health", "housing", "environment", "institutions"]
DIM_N = [2, 5, 4, 3, 2, 3]
CLASSES = (["slow", "fast"]
           + ["cumulative", "cumulative", "slow", "fast", "event"]
           + ["slow", "slow", "cumulative", "volatile"]
           + ["cumulative", "slow", "fast"]
           + ["cumulative", "cumulative"]
           + ["institutional", "institutional", "slow"])
KIND = (["pct", "pct"] + ["pct"] * 5 + ["pct", "pct", "mean", "pct"]
        + ["pct", "pct", "mean"] + ["mean", "pct"] + ["pct", "pct", "pct"])
DIMIDX = np.array([d for d, n in enumerate(DIM_N) for _ in range(n)])
W = np.array([1.0 / (6.0 * DIM_N[d]) for d in DIMIDX])

BLACKOUT = {0: (2012, 2016), 2: (2008, 2011), 5: (2013, 2017)}   # CPI-1.3, CPI-UGL-2.2, CPI-ID-5.1
P_CLASS = {"slow": 0.20, "fast": 0.26, "cumulative": 0.15,
           "volatile": 0.11, "event": 0.14, "institutional": 0.09}
GOV_MULT = 3.2
GOV_CAP = 0.95
EXC_MULT = 1.2
E_FACTOR = 0.45
DEFF = 2.0
N_CITY = 1200
N_GOV = 2600
INST_SCALE = 1.0
INST_OFFSET = 0.0
INST_CARRY_ONLY = False
KIND2 = None
M1_CITY_ONLY = False   # round 4: M1 carries on the city series only            # 'count' indicators subtract without population weights
SERIES_MODE = False     # True: temporal rule on a per-year spatial series (pass-1 reading)
GAP_SD = 0.0            # sd of a time-varying city-excluded gap (sensitivity)
PHI = {"slow": 0.5, "cumulative": 0.5, "fast": 0.65, "volatile": 0.85, "event": 0.5}
t = np.arange(NY)


def ar1(rng, phi, sd, n=NY):
    e = np.zeros(n)
    s = sd / math.sqrt(1.0 - phi * phi)
    e[0] = rng.normal(0, sd)
    for k in range(1, n):
        e[k] = phi * e[k - 1] + rng.normal(0, s)
    return e


def gen_latent(rng, scen):
    L = rng.uniform(28.0, 62.0, NIND)
    vol = np.empty(NIND)
    drift = np.zeros(NIND)
    Td = np.empty((NIND, NY))
    Nz = np.zeros((NIND, NY))
    for i in range(NIND):
        c = CLASSES[i]
        if c == "slow":
            vol[i] = rng.uniform(0.8, 1.6); drift[i] = rng.uniform(0.15, 0.60)
            Td[i] = L[i] + drift[i] * t; Nz[i] = ar1(rng, PHI["slow"], vol[i])
        elif c == "cumulative":
            vol[i] = rng.uniform(0.8, 1.6); drift[i] = rng.uniform(0.5, 1.5)
            acc = 1.0 + 0.045 * t if scen == "B" else np.ones(NY)
            inc = np.maximum(drift[i] * acc + rng.normal(0, 0.35 * vol[i], NY), 0.0)
            Td[i] = L[i] + np.cumsum(inc); Nz[i] = ar1(rng, PHI["cumulative"], 0.4 * vol[i])
        elif c == "fast":
            vol[i] = rng.uniform(1.2, 2.2); drift[i] = rng.uniform(1.0, 2.5)
            acc = 1.0 + 0.045 * t if scen == "B" else np.ones(NY)
            Td[i] = L[i] + drift[i] * np.cumsum(acc); Nz[i] = ar1(rng, PHI["fast"], vol[i])
        elif c == "volatile":
            vol[i] = rng.uniform(4.0, 6.0); drift[i] = 0.2
            Td[i] = L[i] + drift[i] * t; Nz[i] = ar1(rng, PHI["volatile"], vol[i])
        elif c == "event":
            vol[i] = rng.uniform(0.6, 1.2); drift[i] = 0.0
            v = np.full(NY, L[i])
            for y in ELEC:                                  # interpretation (c)
                v[(t >= y - Y0)] += float(rng.choice([-1.0, 1.0])) * 1.5 * vol[i]
            Td[i] = v; Nz[i] = ar1(rng, PHI["event"], vol[i])
        else:                                               # institutional random walk
            if i == 16:      # 32.0 days, volatility 2.0 days, 0-60 days -> 0-100
                vol[i] = 2.0 * 100.0 / 60.0; L[i] = 32.0 * 100.0 / 60.0
            else:            # 0.55 on a 0-1 scale, volatility 0.05
                vol[i] = 0.05 * 100.0; L[i] = 0.55 * 100.0
            vol[i] *= INST_SCALE
            L[i] += INST_OFFSET
            drift[i] = 0.06 * vol[i]
            Td[i] = L[i] + drift[i] * t
            Nz[i] = np.concatenate([[0.0], np.cumsum(rng.normal(0, vol[i], NY - 1))])

    if scen == "B":                     # cumulative jumps towards the ceiling
        for i in range(NIND):
            if CLASSES[i] == "cumulative":
                for y in (2008, 2016):
                    k = y - Y0
                    Td[i][k:] += 0.12 * (100.0 - Td[i][k])
    elif scen == "C":                   # recessions hitting fast and volatile
        for i in range(NIND):
            if CLASSES[i] in ("fast", "volatile"):
                for y in (2011, 2016):
                    k = y - Y0
                    d = -1.0 * vol[i] * 2.5
                    Td[i][k:] += d * np.exp(-(t[k:] - k) / 3.0)

    city = np.clip(Td + Nz, 0.0, 100.0)

    off = rng.uniform(-12.0, 12.0, NIND)
    if scen == "D":                     # city-excluded gap grows 1.2% a year
        gap = off[:, None] * (1.012 ** t)[None, :]
    else:
        gap = np.repeat(off[:, None], NY, axis=1)
    gdyn = np.zeros((NIND, NY))
    if GAP_SD > 0:
        for i in range(NIND):
            gdyn[i] = ar1(rng, 0.8, GAP_SD)
    exc = np.clip(Td + gap + gdyn + rng.normal(0, 0.5, (NIND, NY)), 0.0, 100.0)

    popc = 4.8e6 * (1.018 ** t)
    pope = 1.1e6 * (1.018 ** t)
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
            below = city[i] < np.median(city[i])
            pv = np.where(below, pv * 0.40, pv)
        if i in BLACKOUT:
            a, b = BLACKOUT[i]
            pv[(t >= a - Y0) & (t <= b - Y0)] = 0.0
        cmask[i] = rng.random(NY) < pv
        if CLASSES[i] == "institutional":
            continue                                    # interpretation (d): city only
        pg = min(GOV_CAP, p * GOV_MULT)
        if scen == "E":
            pg = min(GOV_CAP, p * GOV_MULT)
        gmask[i] = rng.random(NY) < pg
        emask[i] = rng.random(NY) < min(1.0, p * EXC_MULT)
    return cmask, gmask, emask


def meas_sd(i, v, n):
    if CLASSES[i] == "institutional":
        return 0.01 * abs(v) if i == 16 else 0.02 * abs(v)
    if KIND[i] == "mean":
        return 0.02 * abs(v)
    p = min(max(v, 0.5), 99.5) / 100.0
    return 100.0 * math.sqrt(DEFF * p * (1.0 - p) / n)


WIN = {"slow": 5, "cumulative": 5, "fast": 2, "event": 1, "volatile": 5, "institutional": 0}
METHODS = ["M1", "M2", "M3", "M4A", "M4B", "M4C"]


def spatial_at(i, T, cv, ev, gv, cm, em, gm, popc, pope, allow_s4=True):
    """S1 -> S2 -> S3 -> S4 evaluated at the support year T."""
    if cm[i][T]:
        return float(cv[i][T])                                        # S1
    if em[i][T] and gm[i][T]:                                         # S2
        if KIND2 is not None and KIND2[i] == "count":
            return float(gv[i][T] - ev[i][T])
        if (popc[T] - pope[T]) > 1e-6:
            return float((gv[i][T] * popc[T] - ev[i][T] * pope[T]) / (popc[T] - pope[T]))
    if gm[i][T]:
        common = cm[i] & gm[i]
        if common.sum() >= 2:                                         # S3
            ratio = float(np.median(cv[i][common] / np.maximum(gv[i][common], 1e-6)))
            return ratio * float(gv[i][T])
        if allow_s4:                                                  # S4
            return float(gv[i][T])
    return None


def spatial_series(i, cv, ev, gv, cm, em, gm, popc, pope, allow_s4=True, only_s1=False):
    ok = np.zeros(NY, bool); val = np.zeros(NY)
    ok |= cm[i]; val[cm[i]] = cv[i][cm[i]]
    if only_s1:
        return ok, val
    s2 = gm[i] & em[i] & ~ok
    if s2.any():
        d = popc - pope; good = s2 & (d > 1e-6)
        if KIND2 is not None and KIND2[i] == "count":
            val[good] = gv[i][good] - ev[i][good]
        else:
            val[good] = (gv[i][good] * popc[good] - ev[i][good] * pope[good]) / d[good]
        ok |= good
    common = cm[i] & gm[i]
    if common.sum() >= 2:
        ratio = float(np.median(cv[i][common] / np.maximum(gv[i][common], 1e-6)))
        s3 = gm[i] & ~ok
        val[s3] = ratio * gv[i][s3]; ok |= s3
    if allow_s4:
        s4 = gm[i] & ~ok
        val[s4] = gv[i][s4]; ok |= s4
    return ok, val


def temporal(cmask, cval, T, cls, windows=True):
    yrs = np.where(cmask)[0]
    if len(yrs) == 0:
        return None
    if cmask[T]:
        return float(cval[T])                                         # R1
    if cls == "institutional" and windows:
        return None
    if cls == "institutional" and INST_CARRY_ONLY:
        d = np.abs(yrs - T); j = int(np.argmin(d))
        return float(cval[yrs[j]])
    below = yrs[yrs < T]; above = yrs[yrs > T]
    if len(below) and len(above) and (above[0] - below[-1]) <= 10:     # R3
        a, b = int(below[-1]), int(above[0])
        return float(cval[a] + (cval[b] - cval[a]) * (T - a) / (b - a))
    need = 4 if cls == "volatile" else 3
    if len(yrs) >= need and ((not windows) or cls in ("fast", "volatile")):   # R4
        co = np.polyfit(yrs.astype(float), cval[yrs], 1)
        return float(np.polyval(co, T))
    win = WIN[cls] if windows else 10 ** 9
    d = np.abs(yrs - T); j = int(np.argmin(d))
    if d[j] <= win:
        return float(cval[yrs[j]])                                    # R5
    return None                                                       # R6


def estimate_rep(city, exc, popc, pope, cv, ev, gv, cm, em, gm):
    out = {T: {m: [None] * NIND for m in METHODS} for T in TI_G}
    for i in range(NIND):
        cls = CLASSES[i]
        inst = cls == "institutional"
        if SERIES_MODE:
            ser = spatial_series(i, cv, ev, gv, cm, em, gm, popc, pope, True, inst)
            ser4 = spatial_series(i, cv, ev, gv, cm, em, gm, popc, pope, False, inst)
        for T in TI_G:
            if SERIES_MODE:
                v1 = temporal(ser[0], ser[1], T, cls, False)
                v2_ = temporal(ser[0], ser[1], T, cls, True)
                v3 = temporal(ser4[0], ser4[1], T, cls, True)
                out[T]["M1"][i] = v1
                out[T]["M2"][i] = temporal(cm[i], cv[i], T, cls, True) if not inst else (float(cv[i][T]) if cm[i][T] else None)
                out[T]["M3"][i] = v1
                out[T]["M4A"][i] = v2_
                out[T]["M4C"][i] = v3
                if inst:
                    out[T]["M4B"][i] = float(cv[i][T]) if cm[i][T] else None
                else:
                    g_est = temporal(gm[i], gv[i], T, cls, True)
                    if cm[i][T]:
                        out[T]["M4B"][i] = float(cv[i][T])
                    elif g_est is None:
                        out[T]["M4B"][i] = None
                    else:
                        common = cm[i] & gm[i]
                        if common.sum() >= 2:
                            ratio = float(np.median(cv[i][common] / np.maximum(gv[i][common], 1e-6)))
                            out[T]["M4B"][i] = ratio * g_est
                        else:
                            out[T]["M4B"][i] = g_est
                continue
            s_all = spatial_at(i, T, cv, ev, gv, cm, em, gm, popc, pope, True)
            s_no4 = spatial_at(i, T, cv, ev, gv, cm, em, gm, popc, pope, False)
            tmp_w = temporal(cm[i], cv[i], T, cls, True)
            tmp_n = temporal(cm[i], cv[i], T, cls, False)
            # M1: nearest city carry, spatial baseline at the support year
            if cm[i][T]:
                out[T]["M1"][i] = float(cv[i][T])
            else:
                v = temporal(cm[i], cv[i], T, cls, False)
                out[T]["M1"][i] = v if (M1_CITY_ONLY or v is None) else s_all
            # M2: city observations only
            out[T]["M2"][i] = tmp_w if not inst else (float(cv[i][T]) if cm[i][T] else None)
            # M3: fixed hierarchy, no class windows
            out[T]["M3"][i] = s_all if s_all is not None else tmp_n
            # M4A: adaptive, spatial first
            if inst:
                out[T]["M4A"][i] = float(cv[i][T]) if cm[i][T] else None
            else:
                out[T]["M4A"][i] = s_all if s_all is not None else tmp_w
            # M4B: temporal first on the governorate series, converted at T
            if inst:
                out[T]["M4B"][i] = float(cv[i][T]) if cm[i][T] else None
            else:
                g_est = temporal(gm[i], gv[i], T, cls, True)
                if cm[i][T]:
                    out[T]["M4B"][i] = float(cv[i][T])
                elif g_est is None:
                    out[T]["M4B"][i] = None
                elif em[i][T] and gm[i][T]:
                    if KIND2 is not None and KIND2[i] == "count":
                        out[T]["M4B"][i] = float(gv[i][T] - ev[i][T])
                    elif (popc[T] - pope[T]) > 1e-6:
                        out[T]["M4B"][i] = float((gv[i][T] * popc[T] - ev[i][T] * pope[T])
                                                 / (popc[T] - pope[T]))
                else:
                    common = cm[i] & gm[i]
                    if common.sum() >= 2:
                        ratio = float(np.median(cv[i][common] / np.maximum(gv[i][common], 1e-6)))
                        out[T]["M4B"][i] = ratio * g_est
                    else:
                        out[T]["M4B"][i] = g_est
            # M4C: adaptive with S4 refused
            out[T]["M4C"][i] = s_no4 if s_no4 is not None else tmp_w
    return out


def composite(vals, zero_fill=False):
    have = np.array([v is not None for v in vals])
    if zero_fill:
        x = np.array([0.0 if v is None else v for v in vals])
        return float((W * x).sum() / W.sum())
    if not have.any():
        return None
    x = np.array([vals[i] for i in range(NIND) if have[i]])
    return float((W[have] * x).sum() / W[have].sum())


def run(reps=1000, seed=SEED, verbose=True, scens=SCENARIOS, ti=None,
        inst_scale=None, inst_offset=None, inst_carry_only=None, series_mode=None, gap_sd=None):
    global TI_G, INST_SCALE, INST_OFFSET, INST_CARRY_ONLY, SERIES_MODE, GAP_SD
    TI_G = tuple(TI) if ti is None else tuple(ti)
    if inst_scale is not None:
        INST_SCALE = inst_scale
    if inst_offset is not None:
        INST_OFFSET = inst_offset
    if inst_carry_only is not None:
        INST_CARRY_ONLY = inst_carry_only
    if series_mode is not None:
        SERIES_MODE = series_mode
    if gap_sd is not None:
        GAP_SD = gap_sd
    rng = np.random.default_rng(seed)
    rows = []; comp = []; dist = np.zeros(6, int)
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
                gtrue = (city[i] * popc + exc[i] * pope) / (popc + pope)
                for k in np.where(gm[i])[0]:
                    gv[i][k] = gtrue[k] + rng.normal(0, meas_sd(i, gtrue[k], N_GOV))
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
            est = estimate_rep(city, exc, popc, pope, cv, ev, gv, cm, em, gm)
            truth_comp = {T: composite([float(city[i][T]) for i in range(NIND)]) for T in TI_G}
            for T in TI_G:
                allv = {m: [est[T][m][i] for i in range(NIND)] for m in METHODS}
                for m in METHODS:
                    for i in range(NIND):
                        v = allv[m][i]
                        if v is not None:
                            rows.append((scen, r, T, m, i, CLASSES[i], abs(v - city[i][T])))
                matched = [i for i in range(NIND) if all(allv[m][i] is not None for m in METHODS)]
                for m in METHODS:
                    if matched:
                        e = float(np.mean([abs(allv[m][i] - city[i][T]) for i in matched]))
                        rows.append((scen, r, T, m + "_matched", -1, "matched", e))
                for m in METHODS:
                    c = composite(allv[m]); c0 = composite(allv[m], zero_fill=True)
                    comp.append((scen, r, T, m, None if c is None else abs(c - truth_comp[T]),
                                 abs(c0 - truth_comp[T]), len(matched)))
        if verbose:
            print("scenario", scen, "done", flush=True)
    return rows, comp, dist

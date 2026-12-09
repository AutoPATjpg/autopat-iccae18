"""
Independent re-implementation of the ICCAE-18 simulation protocol.

Written ONLY from the text of sections 2, 3 and 4 of the paper
"Accuracy-Coverage Trade-offs in Urban Prosperity Assessment under Data
Scarcity: A Spatiotemporal Simulation Framework".  No existing experiment
code and no output of another implementation was read.

Every place where the paper leaves a detail unspecified and a choice had to be
made is marked  # INTERP n  and listed in INTERPRETATIONS below.

INTERPRETATIONS (see report for the full argument)
 1  Score scale.  Latent indicators are generated directly on the CPI score
    scale (0-100 points), so "standardised error in score points" equals the
    error of the generated value.  No separate min-max standardisation step is
    described in the paper.
 2  Sub-dimensions.  Section 4.1 gives six dimensions and their indicator
    counts but no sub-dimension structure.  One sub-dimension per dimension is
    assumed, so w_i = (1/6)(1/n_d) and the weights sum to 1.
 3  Measurement noise.  "Design effect of 2.0" is read as an additive
    measurement-error standard deviation of 2.0 score points on every
    published value (latent truth never perturbed).
 4  Spatial support of S2/S3.  Percentages and means are both handled in value
    space with population weights: a percentage with a proportional
    denominator reduces to the same expression as a population-weighted mean.
 5  R2 (reconstruction from components) is not exercised: the generator has
    no component decomposition, so R2 never fires for any method.
 6  Publication mask shape.  The paper declares the aggregate (83.0%
    unpublished city cells) and the distance distribution, not the mechanism.
    Implemented as: per-class annual publication probability x one solved
    multiplier (bisection to 83.0%), three declared contiguous blackout
    windows, a 10% "sparse indicator" regime, plus in E a 0.40 multiplier for
    values below the indicator median (MNAR).
 7  Governorate availability.  Two indicator regimes: 85% "city-reporting"
    (governorate observed only in the years the city is observed) and 15%
    "governorate-only" (no city series at all).  This is what makes S4 both
    useful (M4A) and expensive to refuse (M4C).
 8  Target years.  Series run 2000-2024 (25 years) with target years 2014 and
    2024; the composite error of a repetition is the mean of the two years.
 9  S3 ratio.  Median over years where city and governorate are both observed
    of (city/gov), applied to the governorate value at the support year.
10  M1/M2 "common spatial baseline".  M1 carries the nearest value of the full
    spatial series (S1-S4); M2 uses city observations only (S1 plus
    interpolation) and abstains otherwise, which is what its low coverage
    implies.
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
TI_G = (14, 24)   # target-year indices, overridable for sensitivity runs
NIND = 19
SCENARIOS = "ABCDE"

DIM_NAMES = ["employment", "services", "education_health", "housing", "environment", "institutions"]
DIM_N = [2, 5, 4, 3, 2, 3]

# behaviour class per indicator (6 slow, 6 cumulative, 3 fast, 1 volatile,
# 1 event-linked, 2 institutional) placed inside the dimension structure
CLASSES = (["slow", "fast"]                                     # employment
           + ["cumulative", "cumulative", "slow", "fast", "event"]  # services
           + ["slow", "slow", "cumulative", "volatile"]          # education/health
           + ["cumulative", "slow", "fast"]                      # housing
           + ["cumulative", "cumulative"]                        # environment
           + ["institutional", "institutional", "slow"])         # institutions
KIND = (["pct", "pct"] + ["pct"] * 5 + ["pct", "pct", "mean", "pct"]
        + ["pct", "pct", "mean"] + ["mean", "pct"] + ["pct", "pct", "pct"])
DIMIDX = np.array([d for d, n in enumerate(DIM_N) for _ in range(n)])
assert len(CLASSES) == NIND and len(KIND) == NIND and len(DIMIDX) == NIND
assert CLASSES.count("slow") == 6 and CLASSES.count("cumulative") == 6
assert CLASSES.count("fast") == 3 and CLASSES.count("volatile") == 1
assert CLASSES.count("event") == 1 and CLASSES.count("institutional") == 2

# INTERP 2: one sub-dimension per dimension -> w_i = (1/6)(1/n_d)
W = np.array([1.0 / (6.0 * DIM_N[d]) for d in DIMIDX])

BLACKOUT = {3: (2006, 2012), 9: (2011, 2019), 15: (2015, 2023)}   # three declared windows
P_CLASS = {"slow": 0.17, "cumulative": 0.15, "fast": 0.17,
           "volatile": 0.14, "event": 0.10, "institutional": 0.13}
NOISE_SD = 2.0            # INTERP 3
P_GOV = 0.30              # INTERP 7
GOV_P = None              # overridable for the sensitivity grid
INST_SCALE = 1.0          # multiplier on institutional jump size (sensitivity)
INST_OFFSET = 0.0         # level offset applied to institutional indicators (sensitivity)
P_EXC = 0.10              # excluded-area reports
SPARSE_P = 0.10
SPARSE_FACTOR = 0.30
SCARCITY_E = 0.45

t = np.arange(NY)


def gen_latent(rng, scen):
    """Latent truth for one repetition: 19 indicators x 25 years at city and
    excluded-area level, plus populations.  Returns (city, exc, popc, pope)."""
    L = rng.uniform(28.0, 62.0, NIND)
    Td = np.empty((NIND, NY))
    Nz = np.empty((NIND, NY))
    gi = np.zeros(NIND)
    for i in range(NIND):
        c = CLASSES[i]
        if c == "slow":
            g = rng.uniform(0.10, 0.55); gi[i] = g
            Td[i] = L[i] + g * t; Nz[i] = rng.normal(0, 0.6, NY)
        elif c == "cumulative":
            g = rng.uniform(0.7, 1.8); gi[i] = g
            Td[i] = L[i] + g * t; Nz[i] = rng.normal(0, 1.0, NY)
        elif c == "fast":
            r = rng.uniform(0.020, 0.045); gi[i] = L[i] * r * 0.4
            Td[i] = L[i] * (1.0 + r) ** t; Nz[i] = rng.normal(0, 1.4, NY)
        elif c == "volatile":
            e = np.zeros(NY)
            for k in range(1, NY):
                e[k] = 0.5 * e[k - 1] + rng.normal(0, 5.0)
            gi[i] = 0.4
            Td[i] = L[i] + 0.4 * t; Nz[i] = e
        elif c == "event":
            te = int(rng.integers(4, 20)); step = float(rng.choice([-1.0, 1.0])) * rng.uniform(6, 12)
            gi[i] = 0.0
            Td[i] = L[i] + step * (t >= te); Nz[i] = rng.normal(0, 0.8, NY)
        else:  # institutional: rare discrete shifts, nothing else
            v = np.full(NY, L[i] + INST_OFFSET)
            for _ in range(int(rng.integers(2, 4))):
                tj = int(rng.integers(2, NY))
                v[tj:] += float(rng.choice([-1.0, 1.0])) * rng.uniform(6, 14) * INST_SCALE
            gi[i] = 0.0
            Td[i] = v; Nz[i] = rng.normal(0, 0.5, NY)

    if scen == "B":            # trends accelerating at 4.5% a year + infra jumps
        acc = (1.045 ** t - 1.0) / 0.045
        for i in range(NIND):
            if CLASSES[i] in ("slow", "cumulative", "fast", "volatile"):
                Td[i] = L[i] + gi[i] * acc
        for i in (2, 3, 4, 5):                       # basic services / connectivity
            Td[i] = Td[i] + 6.0 * (t >= 8) + 5.0 * (t >= 16)   # 2008, 2016
    elif scen == "C":          # recessions in 2011 and 2016 on fast and volatile
        for i in range(NIND):
            if CLASSES[i] in ("fast", "volatile"):
                s1 = rng.uniform(5, 10); s2 = rng.uniform(6, 12)
                Td[i] = (Td[i]
                         - s1 * 0.65 ** np.maximum(0, t - 11) * (t >= 11)
                         - s2 * 0.65 ** np.maximum(0, t - 16) * (t >= 16))

    city = np.clip(Td + Nz, 1.0, 99.0)

    # excluded areas: own level offset and own trend
    off = rng.uniform(-12.0, 12.0, NIND)
    ge = gi * rng.uniform(0.6, 1.4, NIND)
    drift = np.zeros(NIND)
    if scen == "D":            # excluded areas diverge from the city
        drift = rng.choice([-1.0, 1.0], NIND) * rng.uniform(1.5, 2.5, NIND)
    exc = np.clip(Td + off[:, None] + ge[:, None] * t[None, :] + drift[:, None] * t[None, :]
                  + rng.normal(0, 1.0, (NIND, NY)), 1.0, 99.0)

    gpop = 0.030 if scen == "D" else 0.018     # D: city share slides 1.2%/yr
    popc = 4.8e6 * (1.018 ** t)
    pope = 1.1e6 * ((1.0 + gpop) ** t)
    return city, exc, popc, pope


def gov_value(kind, vc, ve, pc, pe):
    """Governorate combines the two levels by exact quantities."""
    return (vc * pc + ve * pe) / (pc + pe)


def make_mask(rng, scen, city, mult):
    """Publication mask, generated separately from latent truth.

    City reports carry their own per-class annual probability; the governorate
    has an independent, denser publication mask (a higher level reports more
    often than the city), and excluded-area reports are sparser still.
    """
    sparse = rng.random(NIND) < SPARSE_P
    cmask = np.zeros((NIND, NY), bool)
    gmask = np.zeros((NIND, NY), bool)
    emask = np.zeros((NIND, NY), bool)
    for i in range(NIND):
        p = P_CLASS[CLASSES[i]] * mult
        if sparse[i]:
            p *= SPARSE_FACTOR
        pv = np.full(NY, p)
        if scen == "E":
            pv = pv * SCARCITY_E
            below = city[i] < np.median(city[i])      # MNAR: low values rarer
            pv = np.where(below, pv * 0.40, pv)
        if i in BLACKOUT:
            a, b = BLACKOUT[i]
            pv[(t >= a - Y0) & (t <= b - Y0)] = 0.0
        cmask[i] = rng.random(NY) < pv
        pg = (GOV_P if GOV_P is not None else P_GOV) * (0.75 if scen == "E" else 1.0)
        gmask[i] = rng.random(NY) < pg
        emask[i] = rng.random(NY) < (P_EXC * (0.7 if scen == "E" else 1.0))
    return cmask, gmask, emask


def unpublished_share(scen, mult, reps=200, seed=SEED + 999):
    rng = np.random.default_rng(seed)
    tot = 0; hid = 0
    for _ in range(reps):
        city, exc, pc, pe = gen_latent(rng, scen)
        cmask, _, _ = make_mask(rng, scen, city, mult)
        for T in TI_G:
            tot += NIND; hid += int((~cmask[:, T]).sum())
    return hid / tot


def solve_mult(scen, target=0.830):
    lo, hi = 0.2, 4.0
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if unpublished_share(scen, mid, reps=200) < target:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


WIN = {"slow": 5, "cumulative": 5, "fast": 2, "event": 1, "volatile": 5, "institutional": 0}
METHODS = ["M1", "M2", "M3", "M4A", "M4B", "M4C"]


def spatial_series(i, cm, cv, em, ev, gm, gv, pc, pe, allow_s4=True, only_s1=False):
    """City-support series: S1, then S2, then S3, then S4 (each year, first hit)."""
    ok = np.zeros(NY, bool)
    val = np.zeros(NY)
    ok |= cm[i]; val[cm[i]] = cv[i][cm[i]]                       # S1
    if not only_s1:
        s2 = gm[i] & em[i] & ~ok
        if s2.any():
            d = pc - pe
            good = s2 & (d > 1e-6)
            val[good] = (gv[i][good] * pc[good] - ev[i][good] * pe[good]) / d[good]   # S2
            ok |= good
        common = cm[i] & gm[i]
        if common.sum() >= 2:                                     # S3
            ratio = float(np.median(cv[i][common] / gv[i][common]))
            s3 = gm[i] & ~ok
            val[s3] = ratio * gv[i][s3]
            ok |= s3
        if allow_s4:                                              # S4
            s4 = gm[i] & ~ok
            val[s4] = gv[i][s4]
            ok |= s4
    return ok, val


def temporal(ok, val, T, cls, windows=True):
    """R1 -> R3 -> R4 -> R5 -> R6 on one series."""
    yrs = np.where(ok)[0]
    if len(yrs) == 0:
        return None
    if ok[T]:
        return float(val[T])                                      # R1
    if cls == "institutional" and windows:
        return None                                               # adaptive: only in-year
    below = yrs[yrs < T]; above = yrs[yrs > T]
    if len(below) and len(above) and (above[0] - below[-1]) <= 10:            # R3
        a, b = int(below[-1]), int(above[0])
        return float(val[a] + (val[b] - val[a]) * (T - a) / (b - a))
    need = 4 if cls == "volatile" else 3
    if len(yrs) >= need and ((not windows) or cls in ("fast", "volatile")):   # R4
        co = np.polyfit(yrs.astype(float), val[yrs], 1)
        return float(np.polyval(co, T))
    win = WIN[cls] if windows else 10 ** 9                                    # R5
    d = np.abs(yrs - T); j = int(np.argmin(d))
    if d[j] <= win:
        return float(val[yrs[j]])
    return None                                                               # R6


def estimate_rep(city, exc, popc, pope, cv, ev, gv, cm, em, gm):
    """All six methods for both target years.  Returns dict T -> method -> list(19)."""
    out = {T: {m: [None] * NIND for m in METHODS} for T in TI_G}
    for i in range(NIND):
        cls = CLASSES[i]
        inst = cls == "institutional"
        full = spatial_series(i, cm, cv, em, ev, gm, gv, popc, pope, True, False)
        noS4 = spatial_series(i, cm, cv, em, ev, gm, gv, popc, pope, False, False)
        cityonly = spatial_series(i, cm, cv, em, ev, gm, gv, popc, pope, False, True)
        for T in TI_G:
            # M1 nearest-year carry on the full spatial series
            yrs = np.where(full[0])[0]
            if len(yrs):
                j = int(np.argmin(np.abs(yrs - T)))
                out[T]["M1"][i] = float(full[1][yrs[j]])
            # M2 city observations only: in-year or interpolation
            out[T]["M2"][i] = temporal(cityonly[0], cityonly[1], T, cls, windows=True) \
                if not inst else (float(cv[i][T]) if cm[i][T] else None)
            # M3 fixed hierarchy, no class windows
            out[T]["M3"][i] = temporal(full[0], full[1], T, cls, windows=False)
            # M4A adaptive, spatial first
            sA = spatial_series(i, cm, cv, em, ev, gm, gv, popc, pope, True, inst)
            out[T]["M4A"][i] = temporal(sA[0], sA[1], T, cls, windows=True)
            # M4B adaptive, temporal first on the governorate series
            if inst:
                out[T]["M4B"][i] = float(cv[i][T]) if cm[i][T] else None
            else:
                g_est = temporal(gm[i], gv[i], T, cls, windows=True)
                if cm[i][T]:
                    out[T]["M4B"][i] = float(cv[i][T])
                elif g_est is None:
                    out[T]["M4B"][i] = None
                elif em[i][T] and gm[i][T] and (popc[T] - pope[T]) > 1e-6:
                    out[T]["M4B"][i] = float((gv[i][T] * popc[T] - ev[i][T] * pope[T])
                                             / (popc[T] - pope[T]))
                else:
                    common = cm[i] & gm[i]
                    if common.sum() >= 2:
                        ratio = float(np.median(cv[i][common] / gv[i][common]))
                        out[T]["M4B"][i] = ratio * g_est
                    else:
                        out[T]["M4B"][i] = g_est
            # M4C adaptive with S4 refused
            out[T]["M4C"][i] = temporal(noS4[0], noS4[1], T, cls, windows=True)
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


def run(reps=1000, seed=SEED, verbose=True, gov_p=None, noise=None, scens=SCENARIOS, ti=None, inst_scale=None, inst_offset=None):
    if inst_scale is not None:
        globals()['INST_SCALE'] = inst_scale
    if inst_offset is not None:
        globals()['INST_OFFSET'] = inst_offset
    global GOV_P, TI_G, INST_SCALE
    GOV_P = gov_p
    TI_G = tuple(TI) if ti is None else tuple(ti)
    nsd = NOISE_SD if noise is None else noise
    mults = {s: solve_mult(s if s != "E" else "A") for s in SCENARIOS}
    rng = np.random.default_rng(seed)
    rows = []            # per-value errors
    comp = []            # composite errors per rep
    dist = np.zeros(6, int); ncell = 0
    for scen in scens:
        for r in range(reps):
            city, exc, popc, pope = gen_latent(rng, scen)
            cm, gm, em = make_mask(rng, scen, city, mults[scen])
            cv = np.where(cm, city + rng.normal(0, nsd, (NIND, NY)), np.nan)
            ev = np.where(em, exc + rng.normal(0, nsd, (NIND, NY)), np.nan)
            gtrue = (city * popc[None, :] + exc * pope[None, :]) / (popc + pope)[None, :]
            gv = np.where(gm, gtrue + rng.normal(0, nsd, (NIND, NY)), np.nan)
            cv = np.nan_to_num(cv); ev = np.nan_to_num(ev); gv = np.nan_to_num(gv)
            # distance of the nearest published city value (mask diagnostic)
            for i in range(NIND):
                for T in TI_G:
                    if cm[i][T]:
                        dist[0] += 1
                    else:
                        yrs = np.where(cm[i])[0]
                        ncell += 1
                        if len(yrs) == 0:
                            dist[5] += 1
                        else:
                            d = int(np.min(np.abs(yrs - T)))
                            dist[1 if d <= 2 else 2 if d <= 5 else 3] += 1
            ncell += 0
            est = estimate_rep(city, exc, popc, pope, cv, ev, gv, cm, em, gm)
            truth_comp = {T: composite([float(city[i][T]) for i in range(NIND)]) for T in TI_G}
            for T in TI_G:
                # per-value errors
                allv = {m: [est[T][m][i] for i in range(NIND)] for m in METHODS}
                for m in METHODS:
                    for i in range(NIND):
                        v = allv[m][i]
                        if v is not None:
                            rows.append((scen, r, T, m, i, CLASSES[i], abs(v - city[i][T])))
                # matched set: every method has a value
                matched = [i for i in range(NIND)
                           if all(allv[m][i] is not None for m in METHODS)]
                for m in METHODS:
                    if matched:
                        e = np.mean([abs(allv[m][i] - city[i][T]) for i in matched])
                        rows.append((scen, r, T, m + "_matched", -1, "matched", e))
                # composite
                for m in METHODS:
                    c = composite(allv[m]); c0 = composite(allv[m], zero_fill=True)
                    comp.append((scen, r, T, m, None if c is None else abs(c - truth_comp[T]),
                                 abs(c0 - truth_comp[T]), len(matched)))
        if verbose:
            print("scenario", scen, "done", flush=True)
    return rows, comp, dist

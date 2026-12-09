#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
simcity.py (v2) -- synthetic-city simulation for paper 1 (ICCAE-18),
"Urban assessment methodology under data scarcity: Alexandria".

Implements section 6.8 of the paper on the ADEMP frame
(Morris, White & Crowther 2019, Stat Med 38(11):2074-2102):
  Aims -> Data-generating mechanism -> Estimands -> Methods -> Performance measures.

Design (paper section 6.8):
  * 19 indicators, 25 years (2000-2024), three spatial levels
    (city, excluded areas, governorate), generated so that additive quantities
    add exactly and every rate is computed from its numerator and denominator.
  * Five scenarios A-E: regular growth; accelerating growth with infrastructure
    jumps; economic shocks; widening city-governorate divergence; severe scarcity
    with long publication gaps and value-related absence.
  * Six methods: M0 available data only, M1 nearest year, M2 linear interpolation,
    M3 fixed order of methods, M4A adaptive R-S rule (spatial first, path A),
    M4B adaptive R-S rule (temporal first, path B).
  * R replications per scenario; results reported as distributions, with
    Monte Carlo standard errors.

Deterministic: same seed and same replication count give the same output.

Usage:
    python3 build/simcity.py                # full run (500 replications)
    python3 build/simcity.py --reps 100
    python3 build/simcity.py --smoke        # structural checks only

Outputs:
    sim/simcity.csv            tidy table of one example city (scenario A, rep 1)
    sim/simcity_results.csv    per-scenario per-method performance
    sim/simcity_by_class.csv   per-scenario per-method per-class error
    sim/simcity_reps.csv       per-replication performance (the distribution)
    sim/simcity_summary.json   summary facts and checks
"""

import csv
import hashlib
import json
import math
import os
import sys

import numpy as np

# =============================================================================
# PARAMETERS  (single marked block; every value carries its source)
# =============================================================================
# Source abbreviations:
#   [1]    UN-Habitat (2016) CPI Methodology and Metadata, printed page per item.
#   [S6.1] IPUMS Alexandria series 1986/1996/2006, paper section 6.1.
#   [5.4]  class vocabulary, paper section 5.4.
#   [5.5]  classification thresholds, paper section 5.5.
#   [6.4]  design effect declared as an assumption, paper section 6.4.
#
# TWO SEPARATE RANGES PER INDICATOR, deliberately not the same thing:
#   nat = physical bounds of the raw quantity, used to clip the generated series.
#   std = the CPI standardisation rule and its published thresholds [1], used
#         ONLY when turning a raw value into a score. The published thresholds
#         are not the natural bounds of the raw value, and the generator does
#         not use them as such.

SEED = 20261207                  # seed stated in the paper, section 6.8
YEARS = list(range(2000, 2025))  # 25 years, section 6.8 ("20 to 25 years")
TARGETS = [2014, 2024]           # the two assessment years of section 7
REPS_DEFAULT = 500               # replications per scenario, section 6.8
EVENT_YEARS = [2005, 2010, 2015, 2020]   # parliamentary elections, [1] p.117
DESIGN_EFFECT = 2.0              # declared assumption, [6.4], range 1.0-3.0
N_CITY, N_GOV = 1200, 2600       # illustrative sample sizes, declared as such
ACCEPT = (0.25, 0.5, 1.0)        # declared CPI acceptance thresholds, in points

POP = dict(                      # illustrative populations, declared as such
    city0=3_200_000.0, excl0=620_000.0,
    g_city=0.017, g_excl=0.023,        # per year, scenario A
    g_city_D=0.008, g_excl_D=0.030,    # scenario D: divergence widens
    note="population counts are illustrative placeholders of the right order of "
         "magnitude; they are not sourced data and must not be quoted as "
         "Alexandria figures",
)

# publication probability by class [5.5], before the scenario multiplier
# Calibrated so that the realised distance-to-target distribution resembles the
# working sheet (paper section 7: 2014 has 6 in-year, 20 within 1-2 years, 11
# within 3-5, 21 beyond 5, out of 58 rows; 2024 has 12, 8, 12, 26).
P_PUB = {"slow": 0.20, "fast": 0.26, "cumulative": 0.15,
         "volatile": 0.11, "event": 0.14, "institutional": 0.09}

BLACKOUT = {  # declared publication breaks, indicator id -> (first, last) year
    "CPI-1.3": (2012, 2016),
    "CPI-ID-5.1": (2013, 2017),
    "CPI-UGL-2.2": (2008, 2011),
}

# ---------------------------------------------------------------------------
# indicator parameters
# kind: rate (numerator/denominator), ratio (persons per room or per household,
#       computed from two additive quantities), count (additive), wmean (a mean,
#       aggregated by population weight; no S3 subtraction is possible)
# dim/sub: the reduced CPI structure used for the composite (see build_weights)
# gap: initial city minus excluded-areas offset in the raw unit (illustrative
#      where no measured pair exists; the water gap follows the 1986 city figure
#      against the published governorate figure)
# ---------------------------------------------------------------------------
IND = [
    dict(id="CPI-1.2", name="Access to Improved Water", cls="slow", unit="%",
         nat=(0.0, 100.0), std=("minmax", 50.0, 100.0),
         start=92.22, drift=0.20, vol=0.5, gap=7.4, kind="rate", dim="D2", sub="basic",
         src="[1] p.38 Min=50% Max=100%; start [S6.1] 92.22"),
    dict(id="CPI-1.3", name="Access to Improved Sanitation", cls="cumulative", unit="%",
         nat=(0.0, 100.0), std=("minmax", 15.0, 100.0),
         start=58.0, drift=1.10, vol=0.8, gap=12.0, kind="rate", dim="D2", sub="basic",
         src="[1] p.40 Min=15% Max=100%; start illustrative"),
    dict(id="CPI-1.4", name="Access to Electricity", cls="slow", unit="%",
         nat=(0.0, 100.0), std=("id",),
         start=96.66, drift=0.15, vol=0.4, gap=2.6, kind="rate", dim="D2", sub="basic",
         src="[1] p.9 class 1.1 (no standardisation); start [S6.1] 96.66"),
    dict(id="CPI-1.5", name="Sufficient Living Area", cls="cumulative", unit="%",
         nat=(0.0, 100.0), std=("minmax", 2.5, 57.8),
         start=11.0, drift=0.95, vol=0.7, gap=9.0, kind="rate", dim="D4", sub="housing",
         src="[1] p.43 Min=2.50% Max=57.80%; start illustrative"),
    dict(id="CPI-2.1", name="Literacy Rate (15+)", cls="slow", unit="%",
         nat=(0.0, 100.0), std=("minmax", 15.0, 99.9),
         start=66.22, drift=0.55, vol=0.5, gap=6.2, kind="rate", dim="D3", sub="education",
         src="[1] p.71 Min=15% Max=99.9%; start [S6.1] 66.22 (10+, to 15+)"),
    dict(id="CPI-3.1", name="Unemployment Rate", cls="fast", unit="%",
         nat=(0.0, 60.0), std=("minmax", 1.0, 28.2),
         start=12.68, drift=-0.12, vol=1.1, gap=-2.5, kind="rate", dim="D1", sub="employment",
         src="[1] p.29 Min=1% Max=28.2%; start [S6.1] 12.68"),
    dict(id="CPI-QOL-1.1", name="Life Expectancy at Birth", cls="slow", unit="years",
         nat=(30.0, 95.0), std=("minmax", 45.33, 83.48),
         start=71.2, drift=0.22, vol=0.25, gap=1.8, kind="wmean", dim="D3", sub="health",
         src="[1] pp.9-10 range 45.33-83.48 years; start illustrative"),
    dict(id="CPI-ES-1.2", name="PM2.5 Concentration", cls="volatile", unit="ug/m3",
         nat=(0.0, 200.0), std=("max_obj", 10.0),
         start=41.0, drift=-0.35, vol=4.0, gap=-6.0, kind="wmean", dim="D5", sub="air",
         src="[1] p.12 objective class, X*=10 ug/m3"),
    dict(id="CPI-ES-1.3", name="CO2 Emissions per capita", cls="fast", unit="t/cap",
         nat=(0.0, 40.0), std=("minmax", 0.01, 44.20),
         start=2.10, drift=0.04, vol=0.15, gap=-0.3, kind="wmean", dim="D5", sub="air",
         src="[1] p.10 example range 0.01-44.20 t/cap; start illustrative"),
    dict(id="CPI-ID-5.1", name="Street Intersection Density", cls="cumulative", unit="int/km2",
         nat=(0.0, 300.0), std=("min_obj", 100.0),
         start=48.0, drift=1.60, vol=2.5, gap=14.0, kind="rate", dim="D2", sub="connectivity",
         src="[1] p.11 objective class, X*=100 intersections/km2"),
    dict(id="CPI-UGL-1.1", name="Voter Turnout", cls="event", unit="%",
         nat=(0.0, 100.0), std=("id",),
         start=44.0, drift=0.0, vol=1.5, gap=5.0, kind="rate", dim="D6", sub="institutions",
         src="[1] p.117 latest-election rule; event years are the election years"),
    dict(id="IPUMS-PPR", name="Persons per Room", cls="slow", unit="ratio",
         nat=(0.5, 5.0), std=("minmax", 0.5, 3.0),
         start=1.92, drift=-0.030, vol=0.02, gap=0.12, kind="ratio", dim="D4", sub="housing",
         src="[S6.1] 1.92 (1986), 1.18 (2006); standardisation range declared"),
    dict(id="IPUMS-LFP", name="Labour Force Participation (15+)", cls="fast", unit="%",
         nat=(0.0, 100.0), std=("minmax", 30.0, 70.0),
         start=46.25, drift=-0.20, vol=0.9, gap=-3.0, kind="rate", dim="D1", sub="employment",
         src="[S6.1] 46.25 (1986), 41.85 (2006)"),
    dict(id="IPUMS-S60", name="Population Share 60+", cls="cumulative", unit="%",
         nat=(0.0, 40.0), std=("minmax", 2.0, 20.0),
         start=6.15, drift=0.09, vol=0.10, gap=-0.4, kind="rate", dim="D3", sub="health",
         src="[S6.1] 6.15 (1986), 7.44 (2006)"),
    dict(id="IPUMS-SEC", name="Secondary or Above (share)", cls="cumulative", unit="%",
         nat=(0.0, 100.0), std=("minmax", 5.0, 80.0),
         start=25.90, drift=1.20, vol=0.9, gap=8.0, kind="rate", dim="D3", sub="education",
         src="[S6.1] 25.90 (1986), 50.15 (2006)"),
    dict(id="IPUMS-HHS", name="Household Size", cls="slow", unit="persons",
         nat=(1.0, 10.0), std=("rev",),
         start=4.61, drift=-0.035, vol=0.03, gap=-0.25, kind="ratio", dim="D4", sub="housing",
         src="[S6.1] 4.61 (1986), 3.82 (2006)"),
    dict(id="IPUMS-POP", name="Population", cls="cumulative", unit="count",
         nat=(1.0e6, 8.0e6), std=("minmax", 2.0e6, 6.0e6),
         start=2_903_101.0, drift=62_000.0, vol=18_000.0, gap=0.0, kind="count",
         dim="D2", sub="connectivity",
         src="[S6.1] 2,903,101 (1986), 4,131,850 (2006)"),
    dict(id="CPI-UGL-2.2", name="Days to Start a Business", cls="institutional", unit="days",
         nat=(0.0, 300.0), std=("rev",),
         start=32.0, drift=0.0, vol=2.0, gap=3.0, kind="rate", dim="D6", sub="institutions",
         src="[1] p.121 indicator exists, no numeric model; class [5.5] criterion 7"),
    dict(id="CPI-UGL-1.2", name="Access to Public Information", cls="institutional", unit="index",
         nat=(0.0, 1.0), std=("minmax", 0.0, 1.0),
         start=0.55, drift=0.0, vol=0.05, gap=0.05, kind="rate", dim="D6", sub="institutions",
         src="[1] p.123 institutional indicator; no numeric model"),
]

# ---------------------------------------------------------------------------
# scenarios (paper section 6.8)
# ---------------------------------------------------------------------------
SCEN = {
    "A": dict(name="نمو منتظم", drift_mult=lambda y: 1.0, jumps=False,
              jump_years=(), shocks=(), div=0.0, scarcity=1.0, mnar=False,
              desc="trends as measured, stable city share, regular publication"),
    "B": dict(name="نمو متسارع وقفزات بنية", drift_mult=lambda y: 1.0 + 0.045 * (y - 2000),
              jumps=True, jump_years=(2008, 2016), shocks=(), div=0.0,
              scarcity=1.0, mnar=False,
              desc="trends accelerate; infrastructure jumps in cumulative indicators"),
    "C": dict(name="صدمات اقتصادية", drift_mult=lambda y: 1.0,
              jumps=False, jump_years=(), shocks=((2011, -1.0), (2016, -1.0)),
              div=0.0, scarcity=1.0, mnar=False,
              desc="two recession years hit fast and volatile indicators, then decay"),
    "D": dict(name="تباعد متزايد بين المدينة والمحافظة", drift_mult=lambda y: 1.0,
              jumps=False, jump_years=(), shocks=(), div=0.012,
              scarcity=1.0, mnar=False,
              desc="city-governorate divergence widens, so a fixed share degrades"),
    "E": dict(name="ندرة حادة", drift_mult=lambda y: 1.0,
              jumps=False, jump_years=(), shocks=(), div=0.0,
              scarcity=0.45, mnar=True,
              desc="long publication gaps, and absence related to the value itself"),
}

IDX = {d["id"]: i for i, d in enumerate(IND)}


# =============================================================================
# helpers
# =============================================================================
def ar1(rng, n, sd, phi):
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = phi * e[i - 1] + rng.normal(0.0, sd * math.sqrt(1.0 - phi * phi))
    return e


def trend_series(rng, ind, scen):
    n = len(YEARS)
    cls, (lo, hi) = ind["cls"], ind["nat"]
    start, drift, vol = ind["start"], ind["drift"], ind["vol"]
    mult = np.array([scen["drift_mult"](y) for y in YEARS])
    if cls == "slow":
        span = hi - lo
        cum = np.cumsum(drift / span * mult)
        x = (hi - (hi - start) * np.exp(-cum)) if drift >= 0 else (lo + (start - lo) * np.exp(cum))
        x = x + ar1(rng, n, vol, 0.5)
    elif cls == "fast":
        mu = start + np.cumsum(drift * mult)
        x = mu + ar1(rng, n, vol, 0.65)
    elif cls == "cumulative":
        inc = np.maximum(drift * mult + rng.normal(0.0, vol * 0.35, n), 0.0)
        x = start + np.cumsum(inc)
        if scen["jumps"]:
            for jy in scen["jump_years"]:
                if jy in YEARS:
                    i = YEARS.index(jy)
                    x[i:] += 0.12 * (hi - x[i])
    elif cls == "volatile":
        mu = start + np.cumsum(drift * mult)
        x = mu + ar1(rng, n, vol, 0.85)
    elif cls == "event":
        x = np.empty(n)
        cur = start
        for i, y in enumerate(YEARS):
            if y in EVENT_YEARS:
                cur = start + rng.normal(0.0, vol * 4.0)
            x[i] = cur
    else:  # institutional: a rare, small administrative change
        x = start + np.cumsum(rng.normal(0.0, vol * 0.06, n))
    for (sy, mag) in scen["shocks"]:
        if sy in YEARS:
            i = YEARS.index(sy)
            x[i:] += mag * vol * 2.5 * np.exp(-np.arange(n - i) / 3.0)
    return np.clip(x, lo, hi)


def populations(scen):
    n = len(YEARS)
    gc, ge = (POP["g_city_D"], POP["g_excl_D"]) if scen["div"] > 0 else (POP["g_city"], POP["g_excl"])
    t = np.arange(n)
    return POP["city0"] * (1 + gc) ** t, POP["excl0"] * (1 + ge) ** t


def score(ind, x):
    """CPI standardisation with the published thresholds, paper section 6.3."""
    k = ind["std"][0]
    if k == "id":
        s = x
    elif k == "rev":
        s = 100.0 - x
    elif k == "minmax":
        lo, hi = ind["std"][1], ind["std"][2]
        s = 100.0 * (x - lo) / (hi - lo)
    elif k == "max_obj":          # lower is better, objective X*  ([1] p.12)
        X = ind["std"][1]
        s = 100.0 if x <= X else 100.0 * X / max(x, 1e-9)
    elif k == "min_obj":          # higher is better up to X*   ([1] p.11)
        X = ind["std"][1]
        s = 100.0 * min(x, X) / X
    else:
        raise ValueError(k)
    return float(min(max(s, 0.0), 100.0))


def build_weights():
    dims = {}
    for d in IND:
        dims.setdefault(d["dim"], {}).setdefault(d["sub"], []).append(d["id"])
    w = {}
    for _, subs in dims.items():
        for _, ids in subs.items():
            for i in ids:
                w[i] = (1.0 / 6.0) * (1.0 / len(subs)) * (1.0 / len(ids))
    return w


W = build_weights()


# =============================================================================
# data-generating mechanism
# =============================================================================
def gen_truth(rng, scen):
    """Truth for one replication: every indicator, every year, three levels.
    Additive quantities add exactly; every rate comes from num/den."""
    pop_c, pop_e = populations(scen)
    n = len(YEARS)
    out = {}
    for ind in IND:
        rc = trend_series(rng, ind, scen)
        gap = ind["gap"] * (1.0 + scen["div"] * np.arange(n))
        re = np.clip(rc - gap, ind["nat"][0], ind["nat"][1])
        kind = ind["kind"]
        if kind == "rate":
            den_c, den_e = pop_c, pop_e
            num_c, num_e = rc / 100.0 * den_c, re / 100.0 * den_e
            gov = (num_c + num_e) / (den_c + den_e) * 100.0
        elif kind == "count":
            den_c, den_e = np.ones(n), np.ones(n)
            num_c, num_e = pop_c, pop_e
            gov = num_c + num_e
        elif kind == "ratio":
            den_c, den_e = pop_c / np.maximum(rc, 1e-9), pop_e / np.maximum(re, 1e-9)
            num_c, num_e = pop_c, pop_e
            gov = (num_c + num_e) / (den_c + den_e)
        elif kind == "wmean":
            den_c = den_e = num_c = num_e = np.full(n, np.nan)
            gov = (rc * pop_c + re * pop_e) / (pop_c + pop_e)
        else:
            raise ValueError(kind)
        out[ind["id"]] = dict(city=rc, excl=re, gov=gov, kind=kind,
                              num_c=num_c, num_e=num_e, den_c=den_c, den_e=den_e,
                              num_g=num_c + num_e, den_g=den_c + den_e)
    return out


def meas_sd(kind, val, n_eff):
    if kind == "rate":
        p = min(max(val / 100.0, 1e-6), 1 - 1e-6)
        return 100.0 * math.sqrt(p * (1 - p) / n_eff * DESIGN_EFFECT)
    if kind == "count":
        return 0.01 * abs(val)
    return 0.02 * abs(val)


def meas_sd2(ind, val, n_eff):
    """Variant B: index as in A; Days to Start as a count (2% of value)."""
    if ind["id"] == "CPI-UGL-1.2":
        p = min(max(val, 1e-6), 1 - 1e-6)
        return math.sqrt(p * (1 - p) / n_eff * DESIGN_EFFECT)
    if ind["id"] == "CPI-UGL-2.2":
        return 0.02 * abs(val)
    return meas_sd(ind["kind"], val, n_eff)


def pub_mask(rng, ind, scen, city_series):
    n = len(YEARS)
    base = P_PUB[ind["cls"]] * scen["scarcity"]
    masks = {}
    # The governorate is the level that is actually published (paper section 3.3:
    # the city appears only in the census), so the governorate series is denser
    # than the city series. The ratios are a declared calibration, not a measure.
    for lvl, p in (("city", base), ("gov", min(0.95, base * 3.2)), ("excl", base * 1.2)):
        pp = np.full(n, p)
        if scen["mnar"]:   # absence related to the value: poor values published less
            med = np.median(city_series)
            pp = np.where(city_series < med, pp * 0.40, pp)
        m = rng.random(n) < pp
        if ind["id"] in BLACKOUT:
            a, b = BLACKOUT[ind["id"]]
            m &= ~np.array([a <= y <= b for y in YEARS])
        masks[lvl] = m
    return masks


def gen_published(rng, ind, scen, truth):
    masks = pub_mask(rng, ind, scen, truth["city"])
    rec = {"city": {}, "gov": {}, "excl": {}}
    for lvl, n_eff, series in (("city", N_CITY, truth["city"]),
                               ("gov", N_GOV, truth["gov"]),
                               ("excl", N_GOV, truth["excl"])):
        for i, y in enumerate(YEARS):
            if not masks[lvl][i]:
                continue
            v = float(series[i])
            v_pub = v + rng.normal(0.0, meas_sd2(ind, v, n_eff))
            if ind["kind"] == "rate":
                num, den = v_pub, 1.0
            elif ind["kind"] == "count":
                num, den = v_pub, 1.0
            elif ind["kind"] == "ratio":
                num, den = 1.0, 1.0 / max(v_pub, 1e-9)
            else:
                num = den = float("nan")
            rec[lvl][y] = dict(v=v_pub, num=num, den=den)
    return rec


# =============================================================================
# estimation methods
# =============================================================================
def linfit(ys, vs, t):
    ys, vs = np.asarray(ys, float), np.asarray(vs, float)
    if len(ys) < 2 or np.ptp(ys) == 0:
        return None
    b, a = np.polyfit(ys, vs, 1)
    return float(a + b * t)


def t_est(series, t, cls):
    """Temporal estimation on one geography. Returns (value, tag, source year)."""
    if not series:
        return None, None, None
    ys = sorted(series)
    if t in series:
        return series[t]["v"], "R1", t
    before = [y for y in ys if y < t]
    after = [y for y in ys if y > t]
    near = min(ys, key=lambda y: abs(y - t))
    if cls in ("slow", "cumulative"):
        if before and after and after[0] - before[-1] <= 10:
            y0, y1 = before[-1], after[0]
            v = series[y0]["v"] + (series[y1]["v"] - series[y0]["v"]) * (t - y0) / (y1 - y0)
            return v, "R3", y0
        if abs(near - t) <= 5:
            return series[near]["v"], "R5", near
        return None, None, None
    if cls == "fast":
        if before and after and after[0] - before[-1] <= 10:
            y0, y1 = before[-1], after[0]
            v = series[y0]["v"] + (series[y1]["v"] - series[y0]["v"]) * (t - y0) / (y1 - y0)
            return v, "R3", y0
        if len(ys) >= 3:
            v = linfit(ys, [series[y]["v"] for y in ys], t)
            if v is not None:
                return v, "R4", near
        if abs(near - t) <= 2:
            return series[near]["v"], "R5", near
        return None, None, None
    if cls == "volatile":
        if len(ys) >= 4:
            v = linfit(ys, [series[y]["v"] for y in ys], t)
            if v is not None:
                return v, "R4", near
        return None, None, None
    if cls == "event":
        if abs(near - t) <= 1:
            return series[near]["v"], "R5", near
        return None, None, None
    return None, None, None      # institutional: no numeric estimate


def m0(pub, ind, t):
    r = pub["city"].get(t)
    return (r["v"], "S1R1") if r else (None, None)


def m1(pub, ind, t):
    c = pub["city"]
    if not c:
        return None, None
    y = min(c, key=lambda y: abs(y - t))
    return c[y]["v"], "S1R5"


def m2(pub, ind, t):
    c = pub["city"]
    ys = sorted(c)
    before = [y for y in ys if y < t]
    after = [y for y in ys if y > t]
    if before and after:
        y0, y1 = before[-1], after[0]
        return c[y0]["v"] + (c[y1]["v"] - c[y0]["v"]) * (t - y0) / (y1 - y0), "S1R3"
    return None, None


def m3(pub, ind, t):
    """Fixed order of methods, no class and no spatial axis: R1, R3, R4, R5."""
    c = pub["city"]
    if not c:
        return None, None
    ys = sorted(c)
    if t in c:
        return c[t]["v"], "S1R1"
    before = [y for y in ys if y < t]
    after = [y for y in ys if y > t]
    if before and after:
        y0, y1 = before[-1], after[0]
        return c[y0]["v"] + (c[y1]["v"] - c[y0]["v"]) * (t - y0) / (y1 - y0), "S1R3"
    if len(ys) >= 3:
        v = linfit(ys, [c[y]["v"] for y in ys], t)
        if v is not None:
            return v, "S1R4"
    return c[min(ys, key=lambda y: abs(y - t))]["v"], "S1R5"


def share_model(pub):
    """Median of observed city/governorate ratios, the S4 route (paper 5.3)."""
    common = [y for y in pub["city"] if y in pub["gov"] and abs(pub["gov"][y]["v"]) > 1e-9]
    if len(common) < 2:
        return None
    return float(np.median([pub["city"][y]["v"] / pub["gov"][y]["v"] for y in common]))


def _subtract(g, e, kind):
    if kind == "wmean":
        return None
    d = g["den"] - e["den"]
    if d <= 0:
        return None
    v = (g["num"] - e["num"]) / d
    return v * 100.0 if kind == "rate" else v


def m4a(pub, ind, t, allow_s5=True):
    """Adaptive rule, spatial first (path A): assemble one city series on the
    correct geography (S1 where observed, S3/S4/S5 where derived), then estimate
    in time on that series. allow_s5=False is the variant in which the
    governorate substitute is refused (decision 4 answered 'refuse')."""
    kind, cls = ind["kind"], ind["cls"]
    if cls == "institutional" and t not in pub["city"]:
        return None, None      # no numeric estimate for institutional indicators
    series, tag_s = {}, {}
    for y, r in pub["city"].items():
        series[y] = r["v"]
        tag_s[y] = "S1"
    for y in sorted(set(pub["gov"]) & set(pub["excl"])):
        if y in series:
            continue
        v = _subtract(pub["gov"][y], pub["excl"][y], kind)
        if v is not None:
            series[y] = v
            tag_s[y] = "S3"
    sh = share_model(pub)
    for y in sorted(pub["gov"]):
        if y in series:
            continue
        if sh is not None:
            series[y] = sh * pub["gov"][y]["v"]
            tag_s[y] = "S4"
        elif allow_s5:
            series[y] = pub["gov"][y]["v"]
            tag_s[y] = "S5"
    if not series:
        return None, None
    v, tag, y = t_est({k: {"v": series[k]} for k in series}, t, cls)
    if v is None:
        return None, None
    return v, f"{tag_s[y]}{tag}"


def m4b(pub, ind, t):
    """Adaptive rule, temporal first (path B): estimate in time on the
    governorate, then convert spatially at the estimated year."""
    kind, cls = ind["kind"], ind["cls"]
    if t in pub["city"]:
        return pub["city"][t]["v"], "S1R1"
    if cls == "institutional":
        return None, None
    gv, gtag, gy = t_est(pub["gov"], t, cls)
    sh = share_model(pub)
    if gv is not None:
        if gy == t and t in pub["excl"] and kind != "wmean":
            v = _subtract(pub["gov"][t], pub["excl"][t], kind)
            if v is not None:
                return v, f"S3{gtag}"
        if sh is not None:
            return sh * gv, f"S4{gtag}"
        return gv, f"S5{gtag}"
    v, tag, _ = t_est(pub["city"], t, cls)
    return (v, f"S1{tag}") if v is not None else (None, None)


METHODS = [("M0", "البيانات المتاحة بلا تقدير", m0),
           ("M1", "أقرب سنة متاحة", m1),
           ("M2", "استيفاء خطي حيث ينطبق", m2),
           ("M3", "ترتيب ثابت للطرق", m3),
           ("M4A", "القاعدة التكيّفية، المكاني أولاً", m4a),
           ("M4B", "القاعدة التكيّفية، الزمني أولاً", m4b),
           ("M4C", "القاعدة التكيّفية بلا بديل S5", lambda p, i, t: m4a(p, i, t, allow_s5=False))]


# =============================================================================
# composite index
# =============================================================================
def cpi(values, zero_fill=False):
    """Reduced CPI: nested equal weights, published standardisation.
    zero_fill=False: available-only reweighting. zero_fill=True: empty counts
    as a score of zero (the two treatments of decision 2)."""
    tot = wsum = 0.0
    for i, v in values.items():
        if v is None:
            if not zero_fill:
                continue
            s = 0.0
        else:
            s = score(IND[IDX[i]], v)
        w = W[i]
        tot += w * s
        wsum += w
    if wsum <= 0:
        return None
    return tot / wsum


# =============================================================================
# one replication
# =============================================================================
def one_rep(rng, scen):
    truth = gen_truth(rng, scen)
    pub = {ind["id"]: gen_published(rng, ind, scen, truth[ind["id"]]) for ind in IND}
    cases = [(ind["id"], t) for ind in IND for t in TARGETS
             if t not in pub[ind["id"]]["city"]]

    est = {}
    for (i, t) in cases:
        ind = IND[IDX[i]]
        tr = float(truth[i]["city"][YEARS.index(t)])
        sd_ref = max(meas_sd(ind["kind"], tr, N_CITY) * 1.5, 1e-9)
        ref = tr + rng.normal(0.0, sd_ref)
        est[(i, t)] = dict(ind=ind, tr=tr, ref=ref, v={})
        for m, _, fn in METHODS:
            v, _tag = fn(pub[i], ind, t)
            est[(i, t)]["v"][m] = v
    # cases where every estimating method produces a value: the like-for-like set
    est_methods = [m for m, _, _ in METHODS if m != "M0"]
    common = {k for k, d in est.items() if all(d["v"][m] is not None for m in est_methods)}

    # CPI error, three ways: own coverage (available-only), zero-fill, and the
    # like-for-like set where every method produces a value on the same cases.
    cpi_err = {m: {"avail": [], "zero": [], "common": []} for m, _, _ in METHODS}
    for t in TARGETS:
        truth_vals = {i: float(truth[i]["city"][YEARS.index(t)]) for i in truth}
        cpi_true = cpi(truth_vals)
        base = {i: (pub[i]["city"][t]["v"] if t in pub[i]["city"] else None) for i in truth}
        # the like-for-like baseline: the same cells filled with the truth
        v_true_com = dict(base)
        for k, d in est.items():
            if k[1] == t and k in common:
                v_true_com[k[0]] = d["tr"]
        c_true_com = cpi(v_true_com)
        for m, _, _ in METHODS:
            v_all, v_com = dict(base), dict(base)
            for k, d in est.items():
                if k[1] != t or d["v"][m] is None:
                    continue
                v_all[k[0]] = d["v"][m]
                if k in common:
                    v_com[k[0]] = d["v"][m]
            c_all, c_zero, c_com = cpi(v_all), cpi(v_all, zero_fill=True), cpi(v_com)
            if c_all is not None:
                cpi_err[m]["avail"].append(abs(c_all - cpi_true))
            cpi_err[m]["zero"].append(abs(c_zero - cpi_true))
            if c_com is not None and c_true_com is not None:
                cpi_err[m]["common"].append(abs(c_com - c_true_com))

    per_case = {m: [] for m, _, _ in METHODS}
    for k, d in est.items():
        ind, tr, ref = d["ind"], d["tr"], d["ref"]
        s_true = score(ind, tr)
        for m, _, _ in METHODS:
            v = d["v"][m]
            if v is None:
                continue
            per_case[m].append((ind["cls"], score(ind, v) - s_true,
                                abs(score(ind, v) - score(ind, ref)),
                                abs(v - tr) / max(abs(tr), 1e-9), k in common))
    return dict(per_case=per_case, cpi_err=cpi_err, cases=cases, truth=truth, pub=pub)


def rep_row(scen_id, rep, res):
    out = []
    for m, _, _ in METHODS:
        rows = res["per_case"][m]
        errs = np.array([e for _, e, _, _, _ in rows], float)
        refs = np.array([r for _, _, r, _, _ in rows], float)
        rel = np.array([q for _, _, _, q, _ in rows], float)
        cm = np.array([e for _, e, _, _, c in rows if c], float)
        out.append(dict(
            scenario=scen_id, rep=rep, method=m, n=len(errs),
            mae=float(np.mean(np.abs(errs))) if len(errs) else float("nan"),
            mae_common=float(np.mean(np.abs(cm))) if len(cm) else float("nan"),
            med_rel=float(np.median(rel)) if len(rel) else float("nan"),
            rmse=float(np.sqrt(np.mean(errs ** 2))) if len(errs) else float("nan"),
            bias=float(np.mean(errs)) if len(errs) else float("nan"),
            cov=len(errs) / max(len(res["cases"]), 1),
            cpi_avail=float(np.mean(res["cpi_err"][m]["avail"])) if res["cpi_err"][m]["avail"] else float("nan"),
            cpi_zero=float(np.mean(res["cpi_err"][m]["zero"])) if res["cpi_err"][m]["zero"] else float("nan"),
            cpi_common=float(np.mean(res["cpi_err"][m]["common"])) if res["cpi_err"][m]["common"] else float("nan"),
            ref_mae=float(np.mean(refs)) if len(refs) else float("nan")))
    return out


def tidy_city(truth, pub, path):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["indicator_id", "indicator_name", "class", "unit", "year",
                    "spatial_level", "truth", "published", "observed",
                    "num", "den", "score_truth", "score_published"])
        for ind in IND:
            tr, pb = truth[ind["id"]], pub[ind["id"]]
            for i, y in enumerate(YEARS):
                for lvl in ("city", "excl", "gov"):
                    rec = pb[lvl].get(y)
                    w.writerow([ind["id"], ind["name"], ind["cls"], ind["unit"], y, lvl,
                                round(float(tr[lvl][i]), 4),
                                round(rec["v"], 4) if rec else "",
                                1 if rec else 0,
                                round(rec["num"], 6) if rec else "",
                                round(rec["den"], 6) if rec else "",
                                round(score(ind, float(tr[lvl][i])), 3),
                                round(score(ind, rec["v"]), 3) if rec else ""])


def main(argv):
    reps = REPS_DEFAULT
    smoke = "--smoke" in argv
    if "--reps" in argv:
        reps = int(argv[argv.index("--reps") + 1])
    if smoke:
        reps = 2
    os.makedirs("sim", exist_ok=True)

    # ---- structural checks on one replication -----------------------------
    rng = np.random.default_rng(SEED)
    first = one_rep(rng, SCEN["A"])
    truth, pub = first["truth"], first["pub"]
    checks = {}

    add = 0.0
    for ind in IND:
        tr = truth[ind["id"]]
        if ind["kind"] in ("rate", "count", "ratio"):
            add = max(add, float(np.max(np.abs(tr["num_g"] - (tr["num_c"] + tr["num_e"])))))
            add = max(add, float(np.max(np.abs(tr["den_g"] - (tr["den_c"] + tr["den_e"])))))
    checks["additivity_max_abs_residual"] = add

    rerr = 0.0
    for ind in IND:
        if ind["kind"] == "rate":
            tr = truth[ind["id"]]
            rerr = max(rerr, float(np.max(np.abs(tr["num_g"] / tr["den_g"] * 100.0 - tr["gov"]))))
    checks["rate_from_counts_max_abs"] = rerr

    checks["raw_within_natural_bounds"] = bool(all(
        np.all(truth[d["id"]]["city"] >= d["nat"][0] - 1e-9) and
        np.all(truth[d["id"]]["city"] <= d["nat"][1] + 1e-9) for d in IND))
    checks["truth_complete"] = bool(all(np.all(np.isfinite(truth[i]["city"])) for i in truth))

    gap = 0.0
    for ind in IND:
        for y in YEARS:
            r = pub[ind["id"]]["city"].get(y)
            if r:
                gap = max(gap, abs(r["v"] - float(truth[ind["id"]]["city"][YEARS.index(y)])))
    checks["max_abs_published_minus_truth"] = gap

    n_city = sum(1 for ind in IND for y in YEARS if y in pub[ind["id"]]["city"])
    coverage = n_city / (len(IND) * len(YEARS))
    checks["coverage_city_rep1"] = coverage
    checks["observed_directly_2014_2024"] = float(np.mean(
        [1.0 if t in pub[i]["city"] else 0.0 for i in pub for t in TARGETS]))
    checks["class_distribution"] = {c: sum(1 for d in IND if d["cls"] == c)
                                    for c in sorted({d["cls"] for d in IND})}

    buckets = {"same_year": 0, "1_2": 0, "3_5": 0, "gt5": 0, "none": 0}
    for i in pub:
        ys = sorted(pub[i]["city"])
        for t in TARGETS:
            if not ys:
                buckets["none"] += 1
                continue
            d = min(abs(y - t) for y in ys)
            key = "same_year" if d == 0 else ("1_2" if d <= 2 else ("3_5" if d <= 5 else "gt5"))
            buckets[key] += 1
    checks["distance_to_target_share"] = {k: round(v / (len(IND) * len(TARGETS)), 3)
                                          for k, v in buckets.items()}

    # determinism: the same seed twice gives the same numbers
    a = rep_row("A", 0, first)
    b = rep_row("A", 0, one_rep(np.random.default_rng(SEED), SCEN["A"]))
    checks["deterministic_on_rerun"] = bool(
        hashlib.sha256(json.dumps(a, sort_keys=True).encode()).hexdigest() ==
        hashlib.sha256(json.dumps(b, sort_keys=True).encode()).hexdigest())

    tidy_city(truth, pub, "sim/simcity.csv")
    rows_total = len(IND) * len(YEARS) * 3

    if smoke:
        print(json.dumps(checks, indent=2, ensure_ascii=False))
        return 0

    # ---- the experiment ---------------------------------------------------
    rep_rows, class_err = [], {}
    for sid, scen in SCEN.items():
        for r in range(reps):
            rng = np.random.default_rng(SEED + 100000 * (ord(sid) - 64) + r)
            res = one_rep(rng, scen)
            rep_rows.extend(rep_row(sid, r, res))
            for m, _, _ in METHODS:
                for (cls, e, ref, _rel, _c) in res["per_case"][m]:
                    class_err.setdefault((sid, m, cls), []).append((abs(e), ref))

    # ---- aggregate --------------------------------------------------------
    agg = {}
    for row in rep_rows:
        agg.setdefault((row["scenario"], row["method"]), []).append(row)

    def stat(vals):
        v = np.array(vals, float)
        v = v[np.isfinite(v)]
        if not len(v):
            return float("nan"), float("nan")
        se = float(np.std(v, ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float("nan")
        return float(np.mean(v)), se

    results = []
    for (sid, m), rs in sorted(agg.items()):
        mae, mae_se = stat([x["mae"] for x in rs])
        maec, _ = stat([x["mae_common"] for x in rs])
        medrel, _ = stat([x["med_rel"] for x in rs])
        rmse, _ = stat([x["rmse"] for x in rs])
        bias, _ = stat([x["bias"] for x in rs])
        cov, _ = stat([x["cov"] for x in rs])
        ca, ca_se = stat([x["cpi_avail"] for x in rs])
        cz, _ = stat([x["cpi_zero"] for x in rs])
        cc, cc_se = stat([x["cpi_common"] for x in rs])
        ref, _ = stat([x["ref_mae"] for x in rs])
        passes = {th: float(np.mean(np.array([x["cpi_avail"] for x in rs], float) < th))
                  for th in ACCEPT}
        results.append(dict(scenario=sid, method=m, mae=mae, mae_mcse=mae_se,
                            mae_common=maec, med_rel=medrel,
                            rmse=rmse, bias=bias, coverage=cov, cpi_avail=ca,
                            cpi_mcse=ca_se, cpi_zero=cz, cpi_common=cc,
                            cpi_common_mcse=cc_se, ref_mae=ref,
                            pass025=passes[0.25], pass05=passes[0.5], pass10=passes[1.0]))

    by_class = []
    for (sid, m, cls), vals in sorted(class_err.items()):
        e = np.array([x[0] for x in vals])
        r = np.array([x[1] for x in vals])
        by_class.append(dict(scenario=sid, method=m, cls=cls, n=len(e),
                             mae=float(np.mean(e)),
                             rmse=float(np.sqrt(np.mean(e ** 2))),
                             ref_mae=float(np.mean(r))))

    # ranking under truth vs ranking under a noisy reference, by class
    flips = []
    for sid in SCEN:
        for cls in sorted({d["cls"] for d in IND}):
            tm = {b["method"]: b["mae"] for b in by_class if b["scenario"] == sid and b["cls"] == cls}
            rm = {b["method"]: b["ref_mae"] for b in by_class if b["scenario"] == sid and b["cls"] == cls}
            if len(tm) >= 2:
                flips.append(dict(scenario=sid, cls=cls,
                                  best_truth=min(tm, key=tm.get),
                                  best_ref=min(rm, key=rm.get),
                                  flip=min(tm, key=tm.get) != min(rm, key=rm.get)))
    flip_share = float(np.mean([f["flip"] for f in flips])) if flips else float("nan")

    def write_csv(path, data, fields):
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            for d in data:
                w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in d.items()})

    write_csv("sim/simcity_results.csv", results,
              ["scenario", "method", "mae", "mae_mcse", "mae_common", "med_rel",
               "rmse", "bias", "coverage",
               "cpi_avail", "cpi_mcse", "cpi_zero", "cpi_common",
               "cpi_common_mcse", "ref_mae",
               "pass025", "pass05", "pass10"])
    write_csv("sim/simcity_by_class.csv", by_class,
              ["scenario", "method", "cls", "n", "mae", "rmse", "ref_mae"])
    write_csv("sim/simcity_reps.csv", rep_rows,
              ["scenario", "rep", "method", "n", "mae", "mae_common", "med_rel",
               "rmse", "bias", "cov",
               "cpi_avail", "cpi_zero", "cpi_common", "ref_mae"])

    # ---- sanity report ----------------------------------------------------
    print("=" * 78)
    print(f"SIMCITY SANITY REPORT  (seed {SEED}, replications per scenario: {reps})")
    print("=" * 78)
    print(f"indicators                : {len(IND)}")
    print(f"years                     : {len(YEARS)} ({YEARS[0]}-{YEARS[-1]})")
    print(f"scenarios                 : {len(SCEN)} (A-E)")
    print(f"methods                   : {len(METHODS)} ({', '.join(m for m, _, _ in METHODS)})")
    print(f"rows in example CSV       : {rows_total}")
    print(f"coverage city (rep 1)     : {coverage*100:.1f}%")
    print(f"in-year city observation  : {checks['observed_directly_2014_2024']*100:.1f}%")
    print(f"class distribution        : {checks['class_distribution']}")
    print("-" * 78)
    for k, v in checks.items():
        if k in ("class_distribution",):
            continue
        print(f"{k:28s}: {v:.3e}" if isinstance(v, float) else f"{k:28s}: {v}")
    print(f"{'ranking flips vs ref':28s}: {flip_share*100:.0f}% of scenario-class cells")
    print("-" * 78)
    print(f"{'scen':5s}{'method':7s}{'cov':>7s}{'MAEpt':>8s}{'MCse':>7s}{'MAEcom':>8s}"
          f"{'bias':>8s}{'CPIcom':>8s}{'MCse':>7s}{'CPIav':>8s}{'CPI0':>8s}")
    for sid in SCEN:
        for m, _, _ in METHODS:
            r = next(x for x in results if x["scenario"] == sid and x["method"] == m)
            print(f"{sid:5s}{m:7s}{r['coverage']*100:6.1f}%{r['mae']:8.3f}{r['mae_mcse']:7.3f}"
                  f"{r['mae_common']:8.3f}{r['bias']:8.3f}{r['cpi_common']:8.3f}"
                  f"{r['cpi_common_mcse']:7.3f}{r['cpi_avail']:8.3f}{r['cpi_zero']:8.3f}")
    print("-" * 78)
    best = {}
    for sid in SCEN:
        rs = [x for x in results if x["scenario"] == sid]
        best[sid] = dict(
            by_cpi_own=min(rs, key=lambda x: x["cpi_avail"])["method"],
            by_cpi_common=min(rs, key=lambda x: x["cpi_common"])["method"],
            by_mae=min(rs, key=lambda x: x["mae"] if np.isfinite(x["mae"]) else 9e9)["method"])
        print(f"{sid}: best CPI (own coverage) {best[sid]['by_cpi_own']}, "
              f"best CPI (common set) {best[sid]['by_cpi_common']}, "
              f"best MAE {best[sid]['by_mae']}")
    print("=" * 78)

    summary = dict(seed=SEED, reps=reps, indicators=len(IND),
                   years=[YEARS[0], YEARS[-1]],
                   scenarios={k: v["desc"] for k, v in SCEN.items()},
                   methods=[{"id": m, "label": lab} for m, lab, _ in METHODS],
                   checks=checks, results=results, best=best,
                   ranking_flip_share=flip_share,
                   pop_note=POP["note"], design_effect=DESIGN_EFFECT,
                   n_eff=[N_CITY, N_GOV], accept_thresholds=list(ACCEPT))
    with open("sim/simcity_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
    print("wrote sim/simcity.csv, sim/simcity_results.csv, "
          "sim/simcity_by_class.csv, sim/simcity_reps.csv, sim/simcity_summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

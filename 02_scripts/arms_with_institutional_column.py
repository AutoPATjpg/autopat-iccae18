#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""arms.py -- the 2x2 decomposition the referee asked for: selection x abstention.

Four arms, same cases, same candidate operations (R1, R3, R4, R5 over one spatially
assembled city series), same composite computation:

  A  fixed selection, no abstention      fixed order R1->R3->R4->R5, unlimited carry
  B  fixed selection, with abstention    same order, but R4 only for fast/volatile and
                                         R5 only inside the class window; else abstain
  C  adaptive selection, no abstention   M4A class rules, but a cell M4A would refuse is
                                         filled with the nearest assembled value
  D  adaptive selection, with abstention = M4A as archived

The abstention gate in B and D is one rule: an estimate is admissible if it is observed at
the target year (R1), bracketed within 10 years (R3), a regression for a class whose
candidate set allows R4 (fast, volatile), or a carry inside the class window
(slow/cumulative 5 years, fast 2, event 1, institutional 0). D reproduces M4A exactly.

Writes results3/arms_reps.npz, arms_table.csv, arms_paired.csv and prints the table.
"""
import csv, hashlib, importlib.util, json, math, os
import numpy as np

import sys
V2 = sys.argv[1]
REPS = int(sys.argv[2])
EXPECTED = None

spec = importlib.util.spec_from_file_location("sc2", V2)
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)

OUT = sys.argv[3]
os.makedirs(OUT, exist_ok=True)
ARMS = ["A", "B", "C", "D", "R"]   # R = M3 as archived (city only), a reference row
WINDOW = {"slow": 5, "cumulative": 5, "fast": 2, "event": 1, "institutional": 0}
R4_CLASSES = ("fast", "volatile")


W2 = {d["id"]: V.W[d["id"]] for d in V.IND if d["cls"] != "institutional"}


def cpi_noinst(values, zero_fill=False):
    """The same composite over the 17 non-institutional indicators, weights renormalised."""
    tot = wsum = 0.0
    for i, v in values.items():
        if i not in W2:
            continue
        if v is None:
            if not zero_fill:
                continue
            sc = 0.0
        else:
            sc = V.score(V.IND[V.IDX[i]], v)
        w = W2[i]
        tot += w * sc
        wsum += w
    return tot / wsum if wsum > 0 else None


def assemble(pub, ind):
    """One city series on the correct geography: S1 observed, S3 subtraction, S4 share, S5 raw."""
    series = {y: r["v"] for y, r in pub["city"].items()}
    for y in sorted(set(pub["gov"]) & set(pub["excl"])):
        if y in series:
            continue
        v = V._subtract(pub["gov"][y], pub["excl"][y], ind["kind"])
        if v is not None:
            series[y] = v
    sh = V.share_model(pub)
    for y in sorted(pub["gov"]):
        if y in series:
            continue
        series[y] = sh * pub["gov"][y]["v"] if sh is not None else pub["gov"][y]["v"]
    return series


def fixed_est(series, t, cls, gate):
    if not series:
        return None, None, None
    ys = sorted(series)
    if t in series:
        return series[t], "R1", t
    before = [y for y in ys if y < t]
    after = [y for y in ys if y > t]
    if before and after and after[0] - before[-1] <= 10:
        y0, y1 = before[-1], after[0]
        return series[y0] + (series[y1] - series[y0]) * (t - y0) / (y1 - y0), "R3", y0
    if len(ys) >= 3 and (not gate or cls in R4_CLASSES):
        v = V.linfit(ys, [series[y] for y in ys], t)
        if v is not None:
            return v, "R4", min(ys, key=lambda y: abs(y - t))
    near = min(ys, key=lambda y: abs(y - t))
    if not gate or abs(near - t) <= WINDOW.get(cls, 0):
        return series[near], "R5", near
    return None, None, None


def adaptive_est(series, t, cls):
    return V.t_est({k: {"v": series[k]} for k in series}, t, cls)


def arm_value(arm, series, t, cls):
    if not series:
        return None
    if arm in ("A", "B"):
        v, _tag, _y = fixed_est(series, t, cls, gate=(arm == "B"))
    else:
        v, _tag, _y = adaptive_est(series, t, cls)
    if v is None and arm in ("A", "C"):          # the no-abstention arms always answer
        v = series[min(series, key=lambda y: abs(y - t))]
    return v


def run_rep(scen_id, r):
    scen = V.SCEN[scen_id]
    rng = np.random.default_rng(V.SEED + 100000 * (ord(scen_id) - 64) + r)
    truth = V.gen_truth(rng, scen)
    pub = {ind["id"]: V.gen_published(rng, ind, scen, truth[ind["id"]]) for ind in V.IND}
    cases = [(ind["id"], t) for ind in V.IND for t in V.TARGETS if t not in pub[ind["id"]]["city"]]
    series = {ind["id"]: assemble(pub[ind["id"]], ind) for ind in V.IND}

    est = {a: {} for a in ARMS}
    inst = {a: [] for a in ARMS}
    for (i, t) in cases:
        cls = V.IND[V.IDX[i]]["cls"]
        for a in ARMS:
            if a == "R":                      # reference: M3 exactly as archived, city data only
                est[a][(i, t)] = V.m3(pub[i], V.IND[V.IDX[i]], t)[0]
            else:
                est[a][(i, t)] = arm_value(a, series[i], t, cls)
            if cls == "institutional":
                tv = float(truth[i]["city"][V.YEARS.index(t)])
                vv = est[a][(i, t)]
                inst[a].append(abs(V.score(V.IND[V.IDX[i]], vv) - V.score(V.IND[V.IDX[i]], tv)) if vv is not None else None)

    out = {a: {"avail": [], "zero": [], "noinst": [], "n": 0} for a in ARMS}
    for t in V.TARGETS:
        truth_vals = {i: float(truth[i]["city"][V.YEARS.index(t)]) for i in truth}
        cpi_true = V.cpi(truth_vals)
        cpi_true_ni = cpi_noinst(truth_vals)
        base = {i: (pub[i]["city"][t]["v"] if t in pub[i]["city"] else None) for i in truth}
        for a in ARMS:
            v_all = dict(base)
            n = 0
            for k, v in est[a].items():
                if k[1] != t or v is None:
                    continue
                v_all[k[0]] = v
                n += 1
            out[a]["n"] += n
            c = V.cpi(v_all)
            cz = V.cpi(v_all, zero_fill=True)
            if c is not None:
                out[a]["avail"].append(abs(c - cpi_true))
            if cz is not None:
                out[a]["zero"].append(abs(cz - cpi_true))
            cni = cpi_noinst(v_all)
            if cni is not None:
                out[a]["noinst"].append(abs(cni - cpi_true_ni))
    rows = []
    for a in ARMS:
        rows.append(dict(scenario=scen_id, rep=r, arm=a,
                         cpi_avail=float(np.mean(out[a]["avail"])) if out[a]["avail"] else float("nan"),
                         cpi_zero=float(np.mean(out[a]["zero"])) if out[a]["zero"] else float("nan"),
                         cpi_noinst=float(np.mean(out[a]["noinst"])) if out[a]["noinst"] else float("nan"),
                         cov=out[a]["n"] / max(len(cases), 1), n=out[a]["n"],
                         inst=float(np.nanmean([x for x in inst[a] if x is not None])) if any(x is not None for x in inst[a]) else float("nan"),
                         n_inst=sum(1 for x in inst[a] if x is not None)))
    return rows


def main(reps):
    reps = REPS
    all_rows = []
    for sid in V.SCEN:
        for r in range(reps):
            all_rows.extend(run_rep(sid, r))
        print("scenario", sid, "done", flush=True)
    keys = list(all_rows[0])
    with open(os.path.join(OUT, "arms_reps.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(all_rows)
    arr = {k: np.array([row[k] for row in all_rows]) for k in ("scenario", "arm", "rep",
                                                              "cpi_avail", "cpi_zero",
                                                              "cpi_noinst", "cov", "n",
                                                              "inst", "n_inst")}
    np.savez(os.path.join(OUT, "arms_reps.npz"), **arr)

    def ms(x):
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        return float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x)))

    tab, pair = [], []
    for sid in V.SCEN:
        sel = arr["scenario"] == sid
        d = {}
        for a in ARMS:
            s = sel & (arr["arm"] == a)
            m, se = ms(arr["cpi_avail"][s])
            mz, sez = ms(arr["cpi_zero"][s])
            mn, sen = ms(arr["cpi_noinst"][s])
            d[a] = (m, se)
            tab.append(dict(scenario=sid, arm=a, role="reference M3 (city only)" if a == "R" else "2x2",
                            cpi=round(m, 3), mc_se=round(se, 3),
                            coverage=round(float(np.mean(arr["cov"][s])), 4),
                            cpi_zero=round(mz, 3), cpi_zero_se=round(sez, 3),
                            cpi_noinst=round(mn, 3), cpi_noinst_se=round(sen, 3), reps=int(s.sum())))
        for metric in ("cpi_avail", "cpi_noinst"):
         for name, (x, y) in (("B-A abstention effect, fixed", ("B", "A")),
                             ("D-C abstention effect, adaptive", ("D", "C")),
                             ("C-A selection effect, no abstention", ("C", "A")),
                             ("D-B selection effect, with abstention", ("D", "B")),
                             ("D-A total", ("D", "A"))):
            diff = arr[metric][sel & (arr["arm"] == x)] - arr[metric][sel & (arr["arm"] == y)]
            m, se = ms(diff)
            pair.append(dict(scenario=sid, metric=metric, contrast=name,
                             mean_diff=round(m, 3), mc_se=round(se, 3)))
    for name, rows in (("arms_table.csv", tab), ("arms_paired.csv", pair)):
        with open(os.path.join(OUT, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    for sid in V.SCEN:
        if sid != "A": continue
        s0 = arr["scenario"] == sid
        for a in ARMS:
            s = s0 & (arr["arm"] == a)
            vals = arr["inst"][s]; vals = vals[np.isfinite(vals)]
            if len(vals): print(f"INST {sid} {a}: {vals.mean():.3f}  se {vals.std(ddof=1)/math.sqrt(len(vals)):.3f}  reps_with_inst {len(vals)}")
            else: print(f"INST {sid} {a}: no institutional value")
    print("\nComposite error (available-only), coverage, MC SE")
    print(f"{'scen':5s}" + "".join(f"{a:>22s}" for a in ARMS))
    for sid in V.SCEN:
        line = f"{sid:5s}"
        for a in ARMS:
            r = [t for t in tab if t["scenario"] == sid and t["arm"] == a][0]
            line += f"{r['cpi']:>10.3f} ({r['mc_se']:.3f}) {r['coverage']*100:5.1f}%"
        print(line)
    print("\nComposite over the 17 non-institutional indicators")
    print(f"{'scen':5s}" + "".join(f"{a:>22s}" for a in ARMS))
    for sid in V.SCEN:
        line = f"{sid:5s}"
        for a in ARMS:
            r = [t for t in tab if t["scenario"] == sid and t["arm"] == a][0]
            line += f"{r['cpi_noinst']:>10.3f} ({r['cpi_noinst_se']:.3f}) {r['coverage']*100:5.1f}%"
        print(line)
    print("\nPaired differences (negative = the first arm has the lower error)")
    for metric in ("cpi_avail", "cpi_noinst"):
        print(" ", metric)
        for sid in V.SCEN:
            for p in [p for p in pair if p["scenario"] == sid and p["metric"] == metric]:
                print(f"  {sid}  {p['contrast']:38s} {p['mean_diff']:+.3f} ({p['mc_se']:.3f})")


if __name__ == "__main__":
    import sys
    n = int(sys.argv[sys.argv.index("--reps") + 1]) if "--reps" in sys.argv else 1000
    main(n)

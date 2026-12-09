#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""arms.py -- the 2x2 the referee asked for: selection x abstention.

Same cases, same available operations (R1, R3, R4, R5) on the same spatially assembled
city series (S1 observed, S3 subtraction, S4 share, S5 governorate substitute), same
composite computation. Two switches:

  selection   fixed     one order for every indicator: R1 -> R3 -> R4 -> R5
              adaptive  M4A: the order and the admissible operations depend on the class
  abstention  off       the rule always answers; a cell the rule would refuse is filled
                        with the nearest value of the assembled series
              on        one gate, applied to both selection rules: an estimate is admitted
                        only if the observation it rests on is at most W_GATE years from the
                        target year, and an institutional indicator only if it is observed at
                        the target year. Otherwise the cell stays empty.

  A  fixed,    no abstention
  B  fixed,    abstention
  C  adaptive, no abstention      (= M4A, with the nearest-value fill where M4A refuses)
  D  adaptive, abstention         (= M4A exactly: V.m4a is called, not re-implemented)
  R  reference only: M3 as archived (city data only, no spatial assembly), the row that
     appears as M3 in Table 9 of the manuscript. Not part of the 2x2.

Writes results3/arms_reps.csv, arms_table.csv, arms_paired.csv, arms_reps.npz.
"""
import csv, hashlib, importlib.util, math, os, sys
import numpy as np

V2 = "/downloads/build/simcity.py"
EXPECTED = "6c462c043c56f6bca73e4c727a3b30be"
assert hashlib.md5(open(V2, "rb").read()).hexdigest() == EXPECTED
spec = importlib.util.spec_from_file_location("sc2", V2)
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)

OUT = "/downloads/exp/results3"
os.makedirs(OUT, exist_ok=True)
ARMS = ["A", "B", "C", "D", "R"]
W_GATE = 5           # years; the abstention tolerance, declared once and used in B and D's gate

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


def fixed_est(series, t):
    """The fixed order, no class consulted. Returns (value, tag, support year)."""
    if not series:
        return None, None, None
    ys = sorted(series)
    if t in series:
        return series[t], "R1", t
    before = [y for y in ys if y < t]
    after = [y for y in ys if y > t]
    if before and after and after[0] - before[-1] <= 10:
        y0, y1 = before[-1], after[0]
        sup = y0 if (t - y0) <= (y1 - t) else y1
        return series[y0] + (series[y1] - series[y0]) * (t - y0) / (y1 - y0), "R3", sup
    if len(ys) >= 3:
        v = V.linfit(ys, [series[y] for y in ys], t)
        if v is not None:
            return v, "R4", min(ys, key=lambda y: abs(y - t))
    near = min(ys, key=lambda y: abs(y - t))
    return series[near], "R5", near


def gate_ok(cls, tag, support, t):
    if cls == "institutional":
        return tag == "R1"
    if tag == "R1":
        return True
    return abs(support - t) <= W_GATE


def arm_value(arm, pub, ind, series, t):
    cls = ind["cls"]
    if arm in ("A", "B"):
        v, tag, sup = fixed_est(series, t)
        if v is not None and arm == "B" and not gate_ok(cls, tag, sup, t):
            return None
        return v
    # adaptive arms: the archived M4A itself
    v = V.m4a(pub, ind, t)[0]
    if v is None and arm == "C":
        v, tag, sup = fixed_est(series, t)          # the nearest-value fill
        if v is not None and tag != "R5":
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
    for (i, t) in cases:
        ind = V.IND[V.IDX[i]]
        for a in ARMS:
            if a == "R":
                est[a][(i, t)] = V.m3(pub[i], ind, t)[0]
            else:
                est[a][(i, t)] = arm_value(a, pub[i], ind, series[i], t)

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
            c, cz, cni = V.cpi(v_all), V.cpi(v_all, zero_fill=True), cpi_noinst(v_all)
            if c is not None:
                out[a]["avail"].append(abs(c - cpi_true))
            if cz is not None:
                out[a]["zero"].append(abs(cz - cpi_true))
            if cni is not None:
                out[a]["noinst"].append(abs(cni - cpi_true_ni))
    rows = []
    for a in ARMS:
        rows.append(dict(scenario=scen_id, rep=r, arm=a,
                         cpi_avail=float(np.mean(out[a]["avail"])) if out[a]["avail"] else float("nan"),
                         cpi_zero=float(np.mean(out[a]["zero"])) if out[a]["zero"] else float("nan"),
                         cpi_noinst=float(np.mean(out[a]["noinst"])) if out[a]["noinst"] else float("nan"),
                         cov=out[a]["n"] / max(len(cases), 1), n=out[a]["n"]))
    return rows


def ms(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x)))


def main(reps):
    all_rows = []
    for sid in V.SCEN:
        for r in range(reps):
            all_rows.extend(run_rep(sid, r))
        print("scenario", sid, "done", flush=True)
    with open(os.path.join(OUT, "arms_reps.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    keys = ("scenario", "arm", "rep", "cpi_avail", "cpi_zero", "cpi_noinst", "cov", "n")
    arr = {k: np.array([row[k] for row in all_rows]) for k in keys}
    np.savez(os.path.join(OUT, "arms_reps.npz"), **arr)

    tab, pair = [], []
    for sid in V.SCEN:
        sel = arr["scenario"] == sid
        for a in ARMS:
            s = sel & (arr["arm"] == a)
            m, se = ms(arr["cpi_avail"][s])
            mz, sez = ms(arr["cpi_zero"][s])
            mn, sen = ms(arr["cpi_noinst"][s])
            tab.append(dict(scenario=sid, arm=a,
                            role="reference M3 (city only)" if a == "R" else "2x2",
                            cpi=round(m, 3), mc_se=round(se, 3),
                            coverage=round(float(np.mean(arr["cov"][s])), 4),
                            cpi_zero=round(mz, 3), cpi_zero_se=round(sez, 3),
                            cpi_noinst=round(mn, 3), cpi_noinst_se=round(sen, 3),
                            reps=int(s.sum())))
        for metric in ("cpi_avail", "cpi_noinst"):
            for name, (x, y) in (("B-A  abstention, fixed selection", ("B", "A")),
                                 ("D-C  abstention, adaptive selection", ("D", "C")),
                                 ("C-A  selection, no abstention", ("C", "A")),
                                 ("D-B  selection, with abstention", ("D", "B")),
                                 ("D-A  total (M4A vs fixed)", ("D", "A")),
                                 ("A-R  spatial assembly (fixed arm vs M3)", ("A", "R"))):
                diff = arr[metric][sel & (arr["arm"] == x)] - arr[metric][sel & (arr["arm"] == y)]
                m, se = ms(diff)
                pair.append(dict(scenario=sid, metric=metric, contrast=name,
                                 mean_diff=round(m, 3), mc_se=round(se, 3)))
    for name, rws in (("arms_table.csv", tab), ("arms_paired.csv", pair)):
        with open(os.path.join(OUT, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rws[0]))
            w.writeheader()
            w.writerows(rws)

    print(f"\nW_GATE = {W_GATE} years. Composite error (available-only), MC SE, coverage")
    print(f"{'scen':5s}" + "".join(f"{a:>24s}" for a in ARMS))
    for sid in V.SCEN:
        line = f"{sid:5s}"
        for a in ARMS:
            r = [t for t in tab if t["scenario"] == sid and t["arm"] == a][0]
            line += f"{r['cpi']:>10.3f}({r['mc_se']:.3f}) {r['coverage']*100:5.1f}%"
        print(line)
    print("\nComposite over the 17 non-institutional indicators")
    print(f"{'scen':5s}" + "".join(f"{a:>24s}" for a in ARMS))
    for sid in V.SCEN:
        line = f"{sid:5s}"
        for a in ARMS:
            r = [t for t in tab if t["scenario"] == sid and t["arm"] == a][0]
            line += f"{r['cpi_noinst']:>10.3f}({r['cpi_noinst_se']:.3f}) {r['coverage']*100:5.1f}%"
        print(line)
    print("\nPaired differences (negative = the first arm has the lower error)")
    for metric in ("cpi_avail", "cpi_noinst"):
        print(" ", metric)
        for sid in V.SCEN:
            for p in [p for p in pair if p["scenario"] == sid and p["metric"] == metric]:
                print(f"  {sid}  {p['contrast']:42s} {p['mean_diff']:+.3f} ({p['mc_se']:.3f})")


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--reps") + 1]) if "--reps" in sys.argv else 1000)

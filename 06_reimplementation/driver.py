import os
"""Driver: runs the protocol and writes the comparison tables and CSVs."""
import numpy as np, csv, collections, json, sys, time
import reimpl as R

OUT = os.environ.get("OUT", ".")
def _p(name):
    return os.path.join(OUT, name)

def summarise(rows, comp, dist, reps, tag=""):
    cls_err = collections.defaultdict(list)
    cls_cov = collections.defaultdict(lambda: [0, 0])
    pv = collections.defaultdict(list)
    mt = collections.defaultdict(list)
    for scen, r, T, m, i, cls, e in rows:
        if m.endswith("_matched"):
            mt[(scen, m[:-8])].append(e)
        else:
            pv[(scen, m)].append(e)
            cls_err[(scen, m, cls)].append(e)
    per_value = {}
    for scen in "ABCDE":
        for m in R.METHODS:
            v = pv[(scen, m)]
            per_value[(scen, m)] = (float(np.mean(v)) if v else float("nan"),
                                    len(v) / (reps * 2 * R.NIND))
    matched = {}
    nmatch = {}
    for scen in "ABCDE":
        for m in R.METHODS:
            v = mt[(scen, m)]
            matched[(scen, m)] = float(np.mean(v)) if v else float("nan")
    for scen, r, T, m, c, c0, nm in comp:
        nmatch.setdefault(scen, []).append(nm)
    comp_av = collections.defaultdict(list); comp_z = collections.defaultdict(list)
    for scen, r, T, m, c, c0, nm in comp:
        if c is not None:
            comp_av[(scen, m)].append(c)
        comp_z[(scen, m)].append(c0)
    comp_av = {k: float(np.mean(v)) for k, v in comp_av.items()}
    comp_z = {k: float(np.mean(v)) for k, v in comp_z.items()}
    # paired per-repetition differences (mean over the two target years)
    byrep = collections.defaultdict(dict)
    for scen, r, T, m, c, c0, nm in comp:
        byrep[(scen, r)].setdefault(m, []).append(c)
    byrepM = collections.defaultdict(dict)
    for scen, r, T, m, i, cls, e in rows:
        if m.endswith("_matched"):
            byrepM[(scen, r)].setdefault(m[:-8], []).append(e)
    def paired(d1, d2, key):
        d = []
        for (scen, r), mm in byrep.items():
            if scen != key:
                continue
            a = mm.get(d1); b = mm.get(d2)
            if a and b and all(x is not None for x in a + b):
                d.append(np.mean(a) - np.mean(b))
        return (float(np.mean(d)), float(np.std(d, ddof=1) / np.sqrt(len(d))), len(d))
    def pairedM(d1, d2, key):
        d = []
        for (scen, r), mm in byrepM.items():
            if scen != key:
                continue
            a = mm.get(d1); b = mm.get(d2)
            if a and b:
                d.append(np.mean(a) - np.mean(b))
        return (float(np.mean(d)), float(np.std(d, ddof=1) / np.sqrt(len(d))), len(d))
    classes = ["slow", "cumulative", "fast", "volatile", "event", "institutional"]
    cls_tab = {}
    for scen in "ABCDE":
        for m in R.METHODS:
            for c in classes:
                v = cls_err.get((scen, m, c), [])
                n_ind = R.CLASSES.count(c)
                cls_tab[(scen, m, c)] = (float(np.mean(v)) if v else float("nan"),
                                         len(v) / (2.0 * reps * n_ind))
    return dict(cls_tab=cls_tab, per_value=per_value, matched=matched, nmatch=nmatch,
                comp_av=comp_av, comp_z=comp_z, paired=paired, pairedM=pairedM)

def write_csvs(S, reps, comp, dist, prefix=None):
    if prefix is None:
        prefix = _p("out")
    with open(prefix + "_pervalue.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["scenario", "method", "mean_abs_err", "coverage"])
        for scen in "ABCDE":
            for m in R.METHODS:
                a, c = S["per_value"][(scen, m)]
                w.writerow([scen, m, round(a, 4), round(c, 4)])
    with open(prefix + "_matched.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["scenario", "method", "mean_abs_err_matched", "mean_matched_cells"])
        for scen in "ABCDE":
            for m in R.METHODS:
                w.writerow([scen, m, round(S["matched"][(scen, m)], 4),
                            round(float(np.mean(S["nmatch"][scen])), 2)])
    with open(prefix + "_composite.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["scenario", "method", "composite_err", "composite_err_empty_as_zero"])
        for scen in "ABCDE":
            for m in R.METHODS:
                w.writerow([scen, m, round(S["comp_av"][(scen, m)], 4),
                            round(S["comp_z"][(scen, m)], 4)])
    with open(prefix + "_paired.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "comparison", "mean_diff", "mc_se", "n_reps"])
        for scen in "ABCDE":
            for lab, fn, a, b in (("M4A-M3 composite", S["paired"], "M4A", "M3"),
                                  ("M4A-M3 per value matched", S["pairedM"], "M4A", "M3"),
                                  ("M4A-M4B composite", S["paired"], "M4A", "M4B")):
                d, se, n = fn(a, b, scen)
                w.writerow([scen, lab, round(d, 4), round(se, 4), n])
    with open(prefix + "_perrep_composite.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["scenario", "rep", "year", "method", "err", "err_zero", "n_matched"])
        for scen, r, T, m, c, c0, nm in comp:
            w.writerow([scen, r, T, m, "" if c is None else round(c, 6), round(c0, 6), nm])
    with open(prefix + "_class.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["scenario", "method", "class", "mean_abs_err", "coverage"])
        for scen in "ABCDE":
            for m in R.METHODS:
                for c in ["slow", "cumulative", "fast", "volatile", "event", "institutional"]:
                    a, cv = S["cls_tab"][(scen, m, c)]
                    w.writerow([scen, m, c, "" if a != a else round(a, 4), round(cv, 4)])
    with open(prefix + "_mask.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["bucket", "share_pct"])
        lab = ["in-year", "1-2y", "3-5y", ">5y", "unused", "no city value"]
        tot = dist.sum()
        for i, l in enumerate(lab):
            w.writerow([l, round(100.0 * dist[i] / tot, 2)])

def main(reps=1000):
    t0 = time.time()
    rows, comp, dist = R.run(reps=reps)
    S = summarise(rows, comp, dist, reps)
    write_csvs(S, reps, comp, dist)
    out = dict(reps=reps, per_value={f"{k[0]}|{k[1]}": v for k, v in S["per_value"].items()},
               matched={f"{k[0]}|{k[1]}": v for k, v in S["matched"].items()},
               comp_av={f"{k[0]}|{k[1]}": v for k, v in S["comp_av"].items()},
               comp_z={f"{k[0]}|{k[1]}": v for k, v in S["comp_z"].items()},
               nmatch={k: float(np.mean(v)) for k, v in S["nmatch"].items()},
               paired={s: dict(
                   comp=[S["paired"]("M4A", "M3", s)[i] for i in range(3)],
                   matched=[S["pairedM"]("M4A", "M3", s)[i] for i in range(3)],
                   axis=[S["paired"]("M4A", "M4B", s)[i] for i in range(3)]) for s in "ABCDE"},
               cls_tab={f"{k[0]}|{k[1]}|{k[2]}": v for k, v in S["cls_tab"].items()},
               dist=(100.0 * dist / dist.sum()).round(2).tolist(),
               secs=round(time.time() - t0, 1))
    json.dump(out, open(_p("out_main.json"), "w"), indent=1)
    return out

def sensitivity():
    grid = [("baseline gov0.30 noise2.0 2000-2024", dict()),
            ("gov0.15", dict(gov_p=0.15)),
            ("gov0.45", dict(gov_p=0.45)),
            ("noise1.0", dict(noise=1.0)),
            ("noise3.0", dict(noise=3.0)),
            ("series 2002-2026 interior targets", dict(ti=(12, 22)))]
    out = []
    for lab, kw in grid:
        rows, comp, dist = R.run(reps=200, scens="AE", verbose=False, **kw)
        S = summarise(rows, comp, dist, 200)
        rec = dict(config=lab)
        for s in "AE":
            for m in ("M1", "M3", "M4A", "M4B"):
                rec[f"{s}_{m}"] = round(S["comp_av"][(s, m)], 3)
        out.append(rec)
        print(lab, {k: v for k, v in rec.items() if k != "config"}, flush=True)
    with open(_p("out_sensitivity.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    return out

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "sens":
        sensitivity()
    else:
        reps = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
        o = main(reps)
        print("done in", o["secs"], "s")

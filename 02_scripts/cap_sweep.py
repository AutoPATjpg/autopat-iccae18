#!/usr/bin/env python3
"""Section 4.5 cap sweep: the capping claims of the paper, on the corrected generator.

Added after the original submission: section 4.5 as submitted had no archived
script for its capping figures, so the figures could not be reproduced from this
archive. This is that script. It reproduces the uncapped per-value error and
coverage of Table 9 as a self-check before reporting any capped figure, and it
writes the capped results for the scenarios asked for.

CAP RULE (identical to capped() in 02_scripts/cross.py)
  An estimate for target year t from an indicator series is admissible only if
  the distance from t to the nearest observation in that series is at most the
  largest gap observed in that series. The three- and five-year caps are the
  same rule with a fixed distance instead of the observed gap. The series used
  is the one the arm itself estimates from: the city-only fixed arm for M3, the
  assembled series for M4A.

SEED STREAM
  Replication r of scenario S uses numpy default_rng(SEED + 100000*(ord(S)-64) + r),
  drawn from 01_generator/simcity_variantA.py's SEED. That is the stream used by
  02_scripts/two_by_two.py and paired_arms_and_omission.py, so the replicates here
  are the same replicates as the rest of the archive. Within a case the order of
  draws is gen_truth, then gen_published for each indicator in IND order, then one
  discarded normal draw per case (kept so the stream stays identical to one_rep in
  the generator), then the arm estimates, which consume no randomness.

OUTPUTS (03_results/cap/)
  cap_variantA_<reps>.json  corrected generator, scenarios A and E
  cap_original_<reps>.json  original generator, scenarios A and E
  Each file holds, per scenario, for every arm in (M3, M4A) and every cap in
  (none, gap, 1y, 3y, 5y): per-case MAE, its standard error, coverage as a share
  of all cases, and the case count; and the composite (CPI) error mean and
  standard error per arm and cap.

USAGE
  python3 cap_sweep.py [reps] [scenarios] [--generator PATH] [--tag NAME] [--out PATH]
  defaults: 1000 reps, scenarios AE, corrected generator, tag variantA.
"""
import sys, os, json, argparse, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def load(path):
    spec = importlib.util.spec_from_file_location('sc', path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def assemble(S, pub, ind):
    """Series an M4A-style arm estimates from: city-only values, then assembled ones."""
    kind = ind["kind"]
    series = {y: r["v"] for y, r in pub["city"].items()}
    for y in sorted(set(pub["gov"]) & set(pub["excl"])):
        if y in series:
            continue
        v = S._subtract(pub["gov"][y], pub["excl"][y], kind)
        if v is not None:
            series[y] = v
    sh = S.share_model(pub)
    for y in sorted(pub["gov"]):
        if y in series:
            continue
        series[y] = sh * pub["gov"][y]["v"] if sh is not None else pub["gov"][y]["v"]
    return series


def maxgap(sv):
    ys = sorted(sv)
    return max((b - a for a, b in zip(ys, ys[1:])), default=0)


def dist(sv, t):
    ys = sorted(sv)
    return min(abs(y - t) for y in ys) if ys else 10 ** 9


def run(S, sid, reps):
    IND, IDX, TARGETS, YEARS, SCEN, SEED = S.IND, S.IDX, S.TARGETS, S.YEARS, S.SCEN, S.SEED
    scen = SCEN[sid]
    arms = ('M3', 'M4A')
    caps = ('none', 'gap', '1y', '3y', '5y')
    err = {(a, c): [] for a in arms for c in caps}
    ncell = {(a, c): 0 for a in arms for c in caps}
    cpi_err = {(a, c): [] for a in arms for c in caps}
    ncases = 0
    for r in range(reps):
        rng = np.random.default_rng(SEED + 100000 * (ord(sid) - 64) + r)
        truth = S.gen_truth(rng, scen)
        pub = {ind["id"]: S.gen_published(rng, ind, scen, truth[ind["id"]]) for ind in IND}
        cases = [(ind["id"], t) for ind in IND for t in TARGETS
                 if t not in pub[ind["id"]]["city"]]
        ncases += len(cases)
        vals = {t: {(a, c): {} for a in arms for c in caps} for t in TARGETS}
        for (i, t) in cases:
            ind = IND[IDX[i]]
            tr = float(truth[i]["city"][YEARS.index(t)])
            sd_ref = max(S.meas_sd(ind["kind"], tr, S.N_CITY) * 1.5, 1e-9)
            rng.normal(0.0, sd_ref)  # keep the stream identical to one_rep
            v3, _ = S.m3(pub[i], ind, t)
            v4, _ = S.m4a(pub[i], ind, t)
            ser = assemble(S, pub[i], ind)
            s_true = S.score(ind, tr)
            for a, v, sv in (('M3', v3, pub[i]["city"]), ('M4A', v4, ser)):
                if v is None:
                    continue
                d = dist(sv, t)
                lim = {'none': 10 ** 9, 'gap': maxgap(sv), '1y': 1, '3y': 3, '5y': 5}
                for c in caps:
                    if d <= lim[c]:
                        err[(a, c)].append(abs(S.score(ind, v) - s_true))
                        ncell[(a, c)] += 1
                        vals[t][(a, c)][i] = v
        for t in TARGETS:
            tv = {i: float(truth[i]["city"][YEARS.index(t)]) for i in truth}
            ct = S.cpi(tv)
            base = {i: (pub[i]["city"][t]["v"] if t in pub[i]["city"] else None) for i in truth}
            for k, vv in vals[t].items():
                arm = dict(base)
                arm.update(vv)
                c = S.cpi(arm)
                if c is not None and ct is not None:
                    cpi_err[k].append(abs(c - ct))
    out = {}
    for k in err:
        e = np.array(err[k], float)
        out['%s|%s' % k] = dict(
            mae=float(e.mean()) if len(e) else float('nan'),
            se=float(e.std(ddof=1) / np.sqrt(len(e))) if len(e) > 1 else float('nan'),
            cov=ncell[k] / max(ncases, 1),
            n=ncell[k])
    comp = {}
    for k in cpi_err:
        v = np.array(cpi_err[k], float)
        comp['%s|%s' % k] = dict(mean=float(v.mean()) if len(v) else float('nan'),
                                 se=float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float('nan'))
    return dict(sid=sid, reps=reps, percase=out, composite_m3=comp)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('reps', nargs='?', type=int, default=1000)
    ap.add_argument('scenarios', nargs='?', default='AE')
    ap.add_argument('--generator', default=os.path.join(ROOT, '01_generator', 'simcity_variantA.py'))
    ap.add_argument('--tag', default='variantA')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    S = load(a.generator)
    res = {}
    for sid in a.scenarios:
        res[sid] = run(S, sid, a.reps)
        print(json.dumps(res[sid], indent=1))
        sys.stdout.flush()
    out = a.out or os.path.join(ROOT, '03_results', 'cap', 'cap_%s_%d.json' % (a.tag, a.reps))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, 'w'), indent=1)
    print('wrote', out)

# -*- coding: utf-8 -*-
"""Error decomposition for the Validation City: composite error with the arm's
estimates (total), with latent truth substituted on exactly the same reported
cells (construction), and the difference (estimation).

Reuses simcity.py unchanged: same generator, same seed scheme, same arm code.
"""
import sys, time, json
import numpy as np
import simcity as S

TARGETS = S.TARGETS
METHODS = S.METHODS


def one_rep_dec(rng, scen):
    """Body of simcity.one_rep, with the truth-substituted composite added."""
    truth = S.gen_truth(rng, scen)
    pub = {ind["id"]: S.gen_published(rng, ind, scen, truth[ind["id"]]) for ind in S.IND}
    cases = [(ind["id"], t) for ind in S.IND for t in TARGETS
             if t not in pub[ind["id"]]["city"]]
    est = {}
    for (i, t) in cases:
        ind = S.IND[S.IDX[i]]
        tr = float(truth[i]["city"][S.YEARS.index(t)])
        sd_ref = max(S.meas_sd(ind["kind"], tr, S.N_CITY) * 1.5, 1e-9)
        ref = tr + rng.normal(0.0, sd_ref)
        est[(i, t)] = dict(ind=ind, tr=tr, ref=ref, v={})
        for m, _, fn in METHODS:
            v, _tag = fn(pub[i], ind, t)
            est[(i, t)]["v"][m] = v

    out = {}
    for t in TARGETS:
        truth_vals = {i: float(truth[i]["city"][S.YEARS.index(t)]) for i in truth}
        cpi_true = S.cpi(truth_vals)
        base = {i: (pub[i]["city"][t]["v"] if t in pub[i]["city"] else None) for i in truth}
        for m, _, _ in METHODS:
            v_arm, v_true = dict(base), dict(base)
            n_rep_cells = 0
            for k, d in est.items():
                if k[1] != t or d["v"][m] is None:
                    continue
                v_arm[k[0]] = d["v"][m]
                v_true[k[0]] = d["tr"]
                n_rep_cells += 1
            c_arm, c_true = S.cpi(v_arm), S.cpi(v_true)
            if c_arm is None or c_true is None:
                continue
            out.setdefault(m, []).append(
                (abs(c_arm - cpi_true), abs(c_true - cpi_true), abs(c_arm - cpi_true) - abs(c_true - cpi_true),
                 n_rep_cells, c_arm - c_true))
    return out


def run(scens, reps):
    rows = {}
    for sid in scens:
        scen = S.SCEN[sid]
        acc = {}
        t0 = time.time()
        for r in range(reps):
            rng = np.random.default_rng(S.SEED + 100000 * (ord(sid) - 64) + r)
            res = one_rep_dec(rng, scen)
            for m, vals in res.items():
                # average the two target years within the rep (as cpi_err does)
                tot = float(np.mean([v[0] for v in vals]))
                con = float(np.mean([v[1] for v in vals]))
                est = tot - con
                acc.setdefault(m, []).append((tot, con, est))
        for m, v in acc.items():
            a = np.array(v, float)
            n = len(a)
            se = a.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.array([float('nan')]*3)
            rows[(sid, m)] = dict(scenario=sid, arm=m, n=n,
                                  total=float(a[:, 0].mean()), total_se=float(se[0]),
                                  constr=float(a[:, 1].mean()), constr_se=float(se[1]),
                                  est=float(a[:, 2].mean()), est_se=float(se[2]))
        print(f"scenario {sid}: {reps} reps in {time.time()-t0:.1f}s", flush=True)
    return rows


if __name__ == "__main__":
    scens = sys.argv[1].split(",") if len(sys.argv) > 1 else list(S.SCEN)
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    rows = run(scens, reps)
    print()
    print(f"{'scen':5s}{'arm':6s}{'total':>9s}{'se':>8s}{'constr':>9s}{'se':>8s}{'estim':>9s}{'se':>8s}")
    for (sid, m) in rows:
        d = rows[(sid, m)]
        print(f"{sid:5s}{m:6s}{d['total']:9.3f}{d['total_se']:8.3f}{d['constr']:9.3f}"
              f"{d['constr_se']:8.3f}{d['est']:9.3f}{d['est_se']:8.3f}")
    with open("/tmp/build/decomp.json", "w") as fh:
        json.dump({f"{k[0]}|{k[1]}": v for k, v in rows.items()}, fh, indent=1)

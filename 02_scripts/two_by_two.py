import sys, json, math, numpy as np
GEN=sys.argv[1]; MODE=sys.argv[2]; REPS=int(sys.argv[3])
sys.argv=['arms_e206.py',GEN]
import arms_e206 as E
V=E.V
ARMS=["A","B","C","D","R"]

def rep(sid,r):
    rng=np.random.default_rng(V.SEED+100000*(ord(sid)-64)+r)
    scen=V.SCEN[sid]; truth=V.gen_truth(rng,scen)
    pub={ind["id"]:V.gen_published(rng,ind,scen,truth[ind["id"]]) for ind in V.IND}
    cases=[(ind["id"],t) for ind in V.IND for t in V.TARGETS if t not in pub[ind["id"]]["city"]]
    asm={ind["id"]:E.assemble(pub[ind["id"]],ind) for ind in V.IND}
    city={ind["id"]:{y:rr["v"] for y,rr in pub[ind["id"]]["city"].items()} for ind in V.IND}
    est={a:{} for a in ARMS}; inst={a:[] for a in ARMS}
    for (i,t) in cases:
        ind=V.IND[V.IDX[i]]; cl=ind["cls"]
        for a in ARMS:
            if a=="R":
                v=V.m3(pub[i],ind,t)[0]
            elif a in ("A","B"):
                s = city[i] if (MODE=="city" and cl=="institutional") else asm[i]
                if not s:
                    v=None
                else:
                    v,tag,sup=E.fixed_est(s,t)
                    if a=="B" and v is not None and not E.gate_ok(cl,tag,sup,t): v=None
            else:
                v=V.m4a(pub[i],ind,t)[0]
                if v is None and a=="C":
                    s = city[i] if (MODE=="city" and cl=="institutional") else asm[i]
                    if s: v=s[min(s,key=lambda y:abs(y-t))]
            est[a][(i,t)]=v
            if cl=="institutional" and v is not None:
                tv=float(truth[i]["city"][V.YEARS.index(t)])
                inst[a].append(abs(V.score(ind,v)-V.score(ind,tv)))
    row={}
    for a in ARMS:
        errs=[]; nav=0
        for t in V.TARGETS:
            tv={i:float(truth[i]["city"][V.YEARS.index(t)]) for i in truth}
            ct=V.cpi(tv)
            vals={i:(pub[i]["city"][t]["v"] if t in pub[i]["city"] else None) for i in truth}
            for (i,tt),v in est[a].items():
                if tt!=t: continue
                if v is not None: vals[i]=v; nav+=1
            c=V.cpi(vals)
            if c is not None: errs.append(abs(c-ct))
        row[a]=dict(cpi=float(np.mean(errs)) if errs else float('nan'),
                    cov=nav/max(len(cases),1),
                    inst=float(np.mean(inst[a])) if inst[a] else float('nan'),
                    n_inst=len(inst[a]))
    return row

def ms(x):
    x=np.asarray(x,float); x=x[np.isfinite(x)]
    return (float(x.mean()), float(x.std(ddof=1)/math.sqrt(len(x))), len(x)) if len(x)>1 else (float(x.mean()) if len(x) else float('nan'), float('nan'), len(x))

out={}
for sid in "ABCDE":
    rows=[rep(sid,r) for r in range(REPS)]
    out[sid]={}
    for a in ARMS:
        m,se,n=ms([x[a]["cpi"] for x in rows])
        out[sid][a]=dict(cpi=round(m,3),se=round(se,3),n=n,
                         cov=round(float(np.mean([x[a]["cov"] for x in rows])),4),
                         inst=round(float(np.nanmean([x[a]["inst"] for x in rows])),3),
                         n_inst=rows[0][a]["n_inst"])
    # paired gaps vs M4A (D)
    for a in ["A","B","C","R"]:
        d=np.array([x["D"]["cpi"]-x[a]["cpi"] for x in rows])
        d=d[np.isfinite(d)]
        out[sid]["D_minus_"+a]=dict(gap=round(float(d.mean()),3), se=round(float(d.std(ddof=1)/math.sqrt(len(d))),3))
    print(sid, "done", flush=True)
print("MODE", MODE)
for sid in "ABCDE":
    print("==",sid)
    for a in ARMS:
        r=out[sid][a]
        print(f"  {a}: cpi {r['cpi']:.3f} (se {r['se']:.3f}, n {r['n']}) cov {r['cov']*100:.1f}%  inst {r['inst']:.3f} (cells {r['n_inst']})")
    for a in ["A","B","C","R"]:
        g=out[sid]["D_minus_"+a]
        print(f"  D-{a}: {g['gap']:+.3f} (se {g['se']:.3f})")
json.dump(out, open(f"two_by_two_{MODE}.json","w"), indent=1)

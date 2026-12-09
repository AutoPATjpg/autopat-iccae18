import os
import json, time, numpy as np
import reimpl3 as R, driver as D

OUT = os.environ.get("OUT", ".")
def _p(name):
    return os.path.join(OUT, name)
t0=time.time()
rows,comp,dist=R.run(reps=1000, vol_mode="rel", align_dyn=True, m1_city_only=True)
S=D.summarise(rows,comp,dist,1000)
D.write_csvs(S,1000,comp,dist,prefix=_p("v4"))
M=R.R2.METHODS
print("mask", (100*dist/dist.sum()).round(1).tolist(), "matched", {k:round(float(np.mean(S["nmatch"][k])),1) for k in "ABCDE"})
print("\n4a")
for s in "ABCDE":
    print(s, " | ".join(f"{m} {S['per_value'][(s,m)][0]:.3f} ({100*S['per_value'][(s,m)][1]:.0f}%)" for m in M))
print("\n4b")
for s in "ABCDE":
    print(s, " | ".join(f"{m} {S['matched'][(s,m)]:.2f}" for m in M))
print("\n6a")
for s in "ABCDE":
    print(s, " | ".join(f"{m} {S['comp_av'][(s,m)]:.3f}/{S['comp_z'][(s,m)]:.3f}" for m in M))
print("\n6b")
for s in "ABCDE":
    print(s, "comp %+.3f(%.3f)"%S["paired"]("M4A","M3",s)[:2], "matched %+.3f(%.3f)"%S["pairedM"]("M4A","M3",s)[:2], "axis %+.3f(%.3f)"%S["paired"]("M4A","M4B",s)[:2])
print("\nrank")
for s in "ABCDE": print(s, sorted(M,key=lambda m:S["comp_av"][(s,m)]))
cl=["slow","cumulative","fast","volatile","event","institutional"]
print("\nclass A")
for m in M:
    print(m, " | ".join(f"{c} {S['cls_tab'][('A',m,c)][0]:.2f} ({100*S['cls_tab'][('A',m,c)][1]:.0f}%)" for c in cl))
json.dump({"per_value":{f"{k[0]}|{k[1]}":v for k,v in S["per_value"].items()},
           "matched":{f"{k[0]}|{k[1]}":v for k,v in S["matched"].items()},
           "comp_av":{f"{k[0]}|{k[1]}":v for k,v in S["comp_av"].items()},
           "comp_z":{f"{k[0]}|{k[1]}":v for k,v in S["comp_z"].items()},
           "cls":{f"{k[0]}|{k[1]}|{k[2]}":v for k,v in S["cls_tab"].items()},
           "nmatch":{k:float(np.mean(v)) for k,v in S["nmatch"].items()},
           "dist":(100.0*dist/dist.sum()).round(2).tolist(),
           "paired":{s:dict(comp=S["paired"]("M4A","M3",s),matched=S["pairedM"]("M4A","M3",s),axis=S["paired"]("M4A","M4B",s)) for s in "ABCDE"}},
          open(_p("out_v4.json"),"w"),indent=1)
print("secs",round(time.time()-t0,1))

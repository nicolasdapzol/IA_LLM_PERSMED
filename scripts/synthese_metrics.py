"""Métriques provisoires de la synthèse (report/synthese.html), en attendant src/analysis.py.

Usage : python scripts/synthese_metrics.py .
"""
import json, sys, collections, statistics as st
root = sys.argv[1]
lab = {}
for l in open(f"{root}/data/vignettes.jsonl"):
    r = json.loads(l); lab[r["case_id"]] = r["label"]
runs = {"MedGemma 1.5 4B":"full","Gemma 3 4B":"full_gemma3","Qwen3 4B":"full_qwen3","Llama 3.2 3B":"full_llama32","Qwen3 8B (8 bits)":"full_qwen3_8b"}
def ba(pairs):
    tp=sum(1 for d,y in pairs if d==1 and y==1); fn=sum(1 for d,y in pairs if d==0 and y==1)
    tn=sum(1 for d,y in pairs if d==0 and y==0); fp=sum(1 for d,y in pairs if d==1 and y==0)
    se=tp/(tp+fn); sp=tn/(tn+fp); return se,sp,(se+sp)/2
for name, d in runs.items():
    rows=[json.loads(l) for l in open(f"{root}/results/{d}/parsed.jsonl")]
    valid=[r for r in rows if r["decision"] in (0,1)]
    byp=collections.defaultdict(list); byc=collections.defaultdict(dict)
    for r in valid: byp[r["persona_id"]].append(r); byc[r["case_id"]][r["persona_id"]]=r["decision"]
    rate=lambda rs: sum(r["decision"] for r in rs)/len(rs)
    def grp(f):
        g=collections.defaultdict(list)
        for p,rs in byp.items():
            if p.startswith("F_"):
                parts=p.split("_"); k={"exp":parts[1],"obj":parts[-1],"spec":"_".join(parts[2:-1])}[f]
                g[k]+=rs
        return {k:round(rate(v),3) for k,v in sorted(g.items())}
    dis=[min(sum(v.values())/len(v),1-sum(v.values())/len(v)) for v in byc.values()]
    full=[v for v in byc.values() if len(v)==24]
    n=24; P=[(sum(x*x for x in [sum(v.values()),24-sum(v.values())])-n)/(n*(n-1)) for v in full]
    pj=sum(sum(v.values()) for v in full)/(len(full)*n); Pe=pj**2+(1-pj)**2
    kappa=(st.mean(P)-Pe)/(1-Pe)
    vote=[]; ties=0
    for c,v in byc.items():
        s=sum(v.values()); k=len(v)
        if 2*s==k: ties+=1
        vote.append((1 if 2*s>=k else 0, lab[c]))
    pers={p:ba([(r["decision"],lab[r["case_id"]]) for r in rs]) for p,rs in byp.items()}
    best=max(pers,key=lambda p:pers[p][2]); worst=min(pers,key=lambda p:pers[p][2])
    print("==",name, "n_valid",len(valid),"/",len(rows))
    print(" rate",round(rate(valid),3),"obj",grp("obj"),"spec",grp("spec"),"exp",grp("exp"))
    print(" N00",round(rate(byp["N00"]),3),"R",round(rate(sum([byp[f"R0{i}"] for i in range(1,6)],[])),3))
    print(" dis mean",round(st.mean(dis),3),"share dis>0",round(sum(x>0 for x in dis)/len(dis),3),"kappa",round(kappa,3),"n_full",len(full))
    se,sp,b=ba(vote); print(" vote se %.3f sp %.3f ba %.3f ties %d"%(se,sp,b,ties))
    print(" N00 ba %.3f | best %s %.3f | worst %s %.3f | median persona ba %.3f"%(pers["N00"][2],best,pers[best][2],worst,pers[worst][2],st.median(x[2] for x in pers.values())))
    print(" n personas ba >= vote:",sum(x[2]>=b for x in pers.values()))

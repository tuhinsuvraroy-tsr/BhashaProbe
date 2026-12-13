#!/usr/bin/env python3
"""Independent verification of the final-programme headline numbers.

Shares no code with final_statistics.py.  Recomputes corpus BPB from the
per-sentence files (checking count, order, ids and text against the base),
the 5-seed transfer means, E2 (with and without the first token) and E4,
compares them with results/phase7/statistics/final/final_statistics.json, and
checks that every Phase 7 adapter's SHA-256 on disk equals the hash recorded by
its evaluation and its representation extraction.

Output: results/phase7/integrity/independent_verification.json
"""
import argparse, json, math, statistics as S, hashlib
from scipy import stats
argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
R="results/phase7/evaluation/"
L=("en","hi","bn"); SEEDS=(42,123,2026,7,3407)
def load(p):
    rows=[json.loads(l) for l in open(p)]
    assert len(rows)==1012 and [r["position"] for r in rows]==list(range(1012))
    return rows
base={l:load(f"{R}base_extended/base_{l}_per_example.jsonl") for l in L}
def bpb(rows,ex=False):
    n=sum(r["nll_nats"]-(r["first_token_nll_nats"] if ex else 0) for r in rows)
    b=sum(r["utf8_bytes"]-(r["first_token_utf8_bytes"] if ex else 0) for r in rows)
    return n/(math.log(2)*b)
def path(g,c,s,l):
    if g=="A": return f"{R}schedule_matched/p7A_{c}_s{s}_{l}_per_example.jsonl"
    if g=="B": return f"{R}multilingual_reference/{'p5' if s in (42,123,2026) else 'p7B'}_multi_s{s}_{l}_per_example.jsonl"
    return f"{R}shuffled_control/p7C_shufmulti_s{s}_{l}_per_example.jsonl"
out={"T":{}, "E2":{}, "E2_excl_first":{}, "E4":{}}
T={}
for g,cs in (("A",L),("B",("multi",)),("C",("shuf",))):
    for c in cs:
        for s in SEEDS:
            for l in L:
                rows=load(path(g,c,s,l))
                assert [r["example_id"] for r in rows]==[r["example_id"] for r in base[l]]
                assert [r["text"] for r in rows]==[r["text"] for r in base[l]]
                T[(g,c,s,l,0)]=bpb(base[l])-bpb(rows)
                T[(g,c,s,l,1)]=bpb(base[l],1)-bpb(rows,1)
def tt(d):
    m=S.mean(d); sd=S.stdev(d); t=m/(sd/math.sqrt(len(d))); p=2*stats.t.sf(abs(t),len(d)-1); return round(m,5),round(sd,5),p
for l in L:
    out["E2"][l]=tt([T[("B","multi",s,l,0)]-T[("A",l,s,l,0)] for s in SEEDS])
    out["E2_excl_first"][l]=tt([T[("B","multi",s,l,1)]-T[("A",l,s,l,1)] for s in SEEDS])
    out["E4"][l]=tt([T[("C","shuf",s,l,0)] for s in SEEDS])
    for g,c in (("A","en"),("A","hi"),("A","bn"),("B","multi"),("C","shuf")):
        out["T"][f"{g}:{c}->{l}"]=round(S.mean(T[(g,c,s,l,0)] for s in SEEDS),5)
import glob, os
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()
def find(d,k):
    if isinstance(d,dict):
        for kk,v in d.items():
            if kk==k: return v
            r=find(v,k)
            if r is not None: return r
hashes=[]
for root,name in (("schedule_matched",None),("multilingual_reference","multi"),("shuffled_control","C_shufmulti")):
    for d in sorted(glob.glob(f"results/phase7/{root}/p7*")):
        run=os.path.basename(d); ad=glob.glob(d+"/final_*")[0]; c=run.split("_")[1]; s=run.split("_")[-1][1:]
        h=sha(ad+"/adapter_model.safetensors")
        eh=find(json.load(open(f"{R}{root}/{run}_summary.json")),"adapter_model_sha256")
        rh=find(json.load(open(f"results/phase7/representations/{name or 'A_'+c}/seed_{s}/metadata.json")),"adapter_model_sha256")
        hashes.append({"run":run,"sha256":h,"matches_eval":h==eh,"matches_representations":h==rh})
out["adapter_hashes"]={"n":len(hashes),"all_match":all(x["matches_eval"] and x["matches_representations"] for x in hashes),"runs":hashes}
fs=json.load(open("results/phase7/statistics/final/final_statistics.json"))
cmp={}
for l,x in zip(L,fs["tests"]["E2_matched_exposure"]): cmp[f"E2_{l}"]=abs(x["mean"]-out["E2"][l][0])<1e-5
for l,x in zip(L,fs["tests"]["E4_control_gain"]): cmp[f"E4_{l}"]=abs(x["mean"]-out["E4"][l][0])<1e-5
for l,x in zip(L,fs["robustness"]["T_excluding_first_token"]["E2"]): cmp[f"E2_excl_first_{l}"]=abs(x["mean"]-out["E2_excl_first"][l][0])<1e-5
out["agrees_with_final_statistics"]=cmp
out["all_agree"]=all(cmp.values()) and out["adapter_hashes"]["all_match"]
o="results/phase7/integrity/independent_verification.json"
if os.path.exists(o): raise FileExistsError(o)
open(o,"w").write(json.dumps(out,indent=1))
print("all_agree:",out["all_agree"],cmp)

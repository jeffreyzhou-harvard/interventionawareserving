#!/usr/bin/env python3
"""Compare the BranchServe full run (job 64557587) with the sequential baseline (job 63508559), per shard.

Reports answer identity by (branch, step, agent, call) via a hash of fixtest_check.answer, memo counts,
prompt/cached/output tokens on calls that reached the server, and item wall time. Streams records to bound memory.
Writes <fullsys run>/prelim_vs_seq.json.

Usage: python3 branchserve/fullsys_vs_seq.py BASELINE_RUN BRANCHSERVE_RUN
"""
import glob, hashlib, json, os, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fixtest_check import answer, jsonl
B, F = sys.argv[1], sys.argv[2]  # baseline run dir, BranchServe run dir
def load(bdir):
    d={}
    for f in glob.glob(f"{bdir}/calls/*.jsonl"):
        for r in jsonl(f):
            if r.get("kind")!="call" or r.get("status")!=200 or r.get("arm") in ("warmup","probe"): continue
            u=r.get("usage") or {}
            d[(r["branch"],r["step"],r["agent"],r["call"])]=(hashlib.sha1(answer(r).encode()).digest(), r.get("memo"),
               u.get("prompt_tokens") or 0, (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0, u.get("completion_tokens") or 0)
    return d
def wall(run):
    return sum(r["m_end"]-r["m_start"] for r in jsonl(f"{run}/phases.jsonl") if r.get("do") in ("rounds","adaptive") and r.get("m_end"))
tot=Counter(); out={}
for i in range(4):
    ref=load(f"{B}/s{i}/lru"); new=load(f"{F}/s{i}/sys")
    same=sum(1 for k,v in new.items() if k in ref and v[0]==ref[k][0])
    diff=Counter(k[1] for k,v in new.items() if k in ref and v[0]!=ref[k][0])
    srv=[v for v in new.values() if v[1]!="wait"]
    o=dict(ref_calls=len(ref),new_calls=len(new),identical=same,new_not_in_ref=sum(k not in ref for k in new),ref_not_in_new=sum(k not in new for k in ref),
      differ_by_step=dict(diff),memo=dict(Counter(v[1] for v in new.values())),
      p_base=sum(v[2] for v in ref.values()),c_base=sum(v[3] for v in ref.values()),d_base=sum(v[4] for v in ref.values()),
      p_sys=sum(v[2] for v in srv),c_sys=sum(v[3] for v in srv),d_sys=sum(v[4] for v in srv),
      wall_base_s=round(wall(f"{B}/s{i}")),wall_sys_s=round(wall(f"{F}/s{i}")))
    out[i]=o; print(i,json.dumps(o),flush=True)
    for k,v in o.items():
        if isinstance(v,int): tot[k]+=v
    del ref,new
print("TOTAL",json.dumps(tot))
json.dump({"shards":out,"total":tot},open(f"{F}/prelim_vs_seq.json","w"),indent=1)

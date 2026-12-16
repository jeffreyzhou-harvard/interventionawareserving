#!/usr/bin/env python3
"""Attribute answer mismatches between the BranchServe full run (job 64557587) and the baseline (job 63508559) to
calls one run lost. A lost call (proxy 500) makes the agent skip its action, so the branch diverges from that step on.
Prints, per shard, the lost calls and the mismatches outside a lost branch (true same-prompt differences).

Usage: python3 branchserve/fullsys_divergence.py
"""
import json, glob, hashlib, sys
from collections import defaultdict
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from fixtest_check import jsonl, answer
B="/n/netscratch/hoffman_lab/Lab/michelleliu/ias/w250_full_seq"; F="/n/netscratch/hoffman_lab/Lab/michelleliu/ias/w250_fullsys"
def idx(bdir):
    d={}
    for f in glob.glob(f"{bdir}/calls/*.jsonl"):
        for r in jsonl(f):
            if r.get("kind")!="call" or r.get("status")!=200 or r.get("arm") in ("warmup","probe"): continue
            d[(r["branch"],r["step"],r["agent"],r["call"])]=hashlib.sha1(answer(r).encode()).digest()
    return d
tot_diff=tot_in=0; rows=[]
for i in range(4):
    ri=idx(f"{B}/s{i}/lru"); ni=idx(f"{F}/s{i}/sys")
    lost={}  # branch -> (step, which run lost it)
    for k in ri:
        if k not in ni: lost[k[0]]=(k[1],"optimized",k)
    for k in ni:
        if k not in ri: lost[k[0]]=(k[1],"baseline",k)
    diff=[k for k in ni if k in ri and ni[k]!=ri[k]]
    inb=[k for k in diff if k[0] in lost and k[1]>=lost[k[0]][0]]
    other=[k for k in diff if k not in inb]
    tot_diff+=len(diff); tot_in+=len(inb)
    print(f"s{i} lost={list(lost.values())} diffs={len(diff)} in_lost_branch_after_loss={len(inb)} other={other}")
print("TOTAL diffs",tot_diff,"explained",tot_in)

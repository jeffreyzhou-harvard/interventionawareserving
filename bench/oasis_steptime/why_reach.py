import json, glob, os, collections
run="/n/netscratch/hoffman_lab/Lab/michelleliu/ias/w250_full_seq"
out=[]
for f in sorted(glob.glob(run+"/s[0-9]/lru/platform_actions/iso_int.r0.b*.jsonl")):
    seed_pid=None; seed=int(os.path.basename(f).split(".b")[1].split(".")[0])
    seen=collections.defaultdict(set); reposts=[]; feed22=None
    for l in open(f):
        a=json.loads(l)
        if a["step"]==6 and a["action"]=="create_post" and a["agent"]==seed:
            seed_pid=(a.get("result") or {}).get("post_id")
        if a["action"]=="refresh" and (a.get("result") or {}).get("success") and seed_pid is not None:
            ids=[p["post_id"] for p in a["result"]["posts"]]
            if seed_pid in ids: seen[a["step"]].add(a["agent"])
            if a["agent"]==22 and a["step"]==7: feed22=ids
        if a["action"] in ("repost","quote_post") and a["step"] is not None and a["step"]<=8:
            reposts.append((a["step"],a["agent"],a["args"]))
    out.append(dict(seed=seed,seed_pid=seed_pid,seen7=sorted(seen[7]),saw22=22 in seen[7],feed22_len=len(feed22 or []),
        r22=any(s==7 and ag==22 and str(seed_pid) in json.dumps(ar) for s,ag,ar in reposts)))
json.dump(out,open(run+"/analysis_full/why_reach.json","w"))
print(len(out))

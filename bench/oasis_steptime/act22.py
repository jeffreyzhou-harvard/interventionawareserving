import json, glob, collections
run="/n/netscratch/hoffman_lab/Lab/michelleliu/ias/w250_full_seq"
cnt=collections.Counter(); ex={}
for f in glob.glob(f"{run}/s[0-9]/lru/platform_actions/iso_int.r0.b*.jsonl"):
    b=int(f.split(".b")[-1].split(".")[0])
    if b<36: continue
    acts=[]
    for l in open(f):
        a=json.loads(l)
        if a["agent"]==22 and a["step"]==7 and a["action"] not in ("refresh","listen_from_group"):
            acts.append(a["action"]+("("+str(a["args"])[:60]+")" if a["action"]!="repost" else f"({a['args']})"))
    k=" + ".join(sorted(acts)); cnt[k]+=1; ex.setdefault(k,b)
for k,v in cnt.most_common(): print(v, ex[k], k[:200])

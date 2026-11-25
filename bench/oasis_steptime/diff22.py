import json, glob, difflib, ast
run="/n/netscratch/hoffman_lab/Lab/michelleliu/ias/w250_full_seq"
def get(b):
    f=glob.glob(f"{run}/s[0-9]/lru/calls/iso_int.r0.b{b}.jsonl")[0]
    for l in open(f):
        c=json.loads(l)
        if c.get("kind")=="call" and c["agent"]==22 and c["step"]==7:
            return c
out={}
for b in (103,193,117,219):
    c=get(b); req=c["request"]
    try: req=ast.literal_eval(req)
    except Exception: pass
    msgs=req["messages"] if isinstance(req,dict) else req
    text="\n".join(m["content"] if isinstance(m["content"],str) else json.dumps(m["content"]) for m in msgs)
    resp=c["response"]
    out[b]=(text,c.get("seed"),resp[resp.find("tool_calls"):][:300] if isinstance(resp,str) else str(resp)[:300])
base=out[117][0]
for b in (103,193,219):
    print("== 117 vs",b,"seed",out[117][1],out[b][1])
    for l in difflib.unified_diff(base.splitlines(),out[b][0].splitlines(),lineterm="",n=0):
        if l.startswith(("+","-")) and not l.startswith(("+++","---")): print(l[:300])
for b in out: print(b,"response:",out[b][2][:250])

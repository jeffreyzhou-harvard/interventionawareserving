import os as _os; exec(open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "load.py")).read())
print({k: [n for n, _ in v] for k, v in by.items()})
print("shape", next(iter(by.values()))[0][1].shape)
def arr(conds): return np.array([a for c in conds for _, a in by[c]])
cands = {"misinfo(root)": ["decentral_misinfo"], "nodefense": ["decentral_nodefense"], "prebunking": ["decentral_prebunking"],
         "debunking": ["decentral_debunking"], "pool all decentral": ["decentral_misinfo", "decentral_nodefense", "decentral_prebunking", "decentral_debunking"],
         "central": ["central_nodefense"]}
for fig, cond in [("fig2", "decentralized"), ("fig2", "centralized"), ("fig5a", "nodefense"), ("fig5a", "prebunking"), ("fig5a", "debunking")]:
    for k in ["likes", "reposts", "good_comments"]:
        steps = [s for s in (8, 25, 50, 75, 100) if (fig, cond, k, s) in P]
        if not steps: continue
        print(f"\n{fig} {cond} {k}:  paper " + "  ".join(f"s{s}={P[(fig,cond,k,s)][0]:.0f}±{P[(fig,cond,k,s)][1]:.0f}" for s in steps))
        for name, cs in cands.items():
            A = arr(cs); n = len(A)
            cells = []
            for s in steps:
                pm, sd = P[(fig, cond, k, s)]; m = A[:, s - 1, M.index(k)].mean()
                z = (m - pm) / (sd * np.sqrt(1 / n + 1 / 10))
                cells.append(f"s{s}={m:.0f}({z:+.1f})")
            print(f"   {name:20} n={n:2} " + "  ".join(cells))

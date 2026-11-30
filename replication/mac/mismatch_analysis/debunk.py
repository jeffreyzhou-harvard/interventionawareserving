import os as _os; exec(open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "load.py")).read())
# paper good-comment means at sampled steps
pp = {c: {s: P[("fig5a", c, "good_comments", s)][0] for s in (25, 50, 75, 100) if ("fig5a", c, "good_comments", s) in P} for c in ("nodefense", "debunking", "prebunking")}
print("paper per-step increments (good comments):")
for c, d in pp.items():
    print(f"  {c:11}", "  ".join(f"{a}-{b}: {(d[b]-d[a])/(b-a):5.1f}/step" for a, b in ((25, 50), (50, 75), (75, 100)) if a in d and b in d))
print("ours (mean over runs):")
win = [(25, 50), (50, 55), (55, 60), (60, 75), (75, 100)]
for c in ("decentral_nodefense", "decentral_debunking", "decentral_prebunking"):
    A = np.array([a for _, a in by[c]])
    for k in ("good_comments", "likes", "reposts"):
        g = A[:, :, M.index(k)].mean(0)
        print(f"  {c:21} {k:13}", "  ".join(f"{a}-{b}: {(g[b-1]-g[a-1])/(b-a):5.1f}" for a, b in win))
# ratio debunk/nodefense per window
A = np.array([a for _, a in by["decentral_nodefense"]]); B = np.array([a for _, a in by["decentral_debunking"]])
for k in ("good_comments", "likes", "reposts"):
    i = M.index(k); ga, gb = A[:, :, i].mean(0), B[:, :, i].mean(0)
    print(f"ratio debunk/nodefense rate {k:13}", "  ".join(f"{a}-{b}: {((gb[b-1]-gb[a-1])/(ga[b-1]-ga[a-1])):.2f}" for a, b in win))
d, n = pp["debunking"], pp["nodefense"]
print("paper ratio debunk/nodefense rate good_comments", "  ".join(f"{a}-{b}: {(d[b]-d[a])/(n[b]-n[a]):.2f}" for a, b in ((25, 50), (50, 75), (75, 100))))

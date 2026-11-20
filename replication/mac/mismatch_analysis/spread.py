import os as _os; exec(open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "load.py")).read())
paper_of = {"decentral_misinfo": ("fig2", "decentralized"), "central_nodefense": ("fig2", "centralized"),
            "decentral_nodefense": ("fig5a", "nodefense"), "decentral_prebunking": ("fig5a", "prebunking"),
            "decentral_debunking": ("fig5a", "debunking")}
for c, runs in by.items():
    print(f"\n{c}")
    for n, a in runs:
        print(f"   {n:45} s100 likes {a[99,0]:5.0f} reposts {a[99,1]:4.0f} good {a[99,2]:5.0f} bad {a[99,3]:4.0f}   s50 good {a[49,2]:5.0f}")
    A = np.array([a for _, a in runs])
    for k in ["likes", "reposts", "good_comments"]:
        p = P.get(paper_of[c] + (k, 100))
        if p: print(f"   SD {k:13} ours {A[:,99,M.index(k)].std(ddof=1):7.1f}   paper {p[1]:7.1f}")
# misinfo vs nodefense, same-condition test (Welch)
for k in ["likes", "reposts", "good_comments"]:
    a = np.array([x[99, M.index(k)] for _, x in by["decentral_misinfo"]]); b = np.array([x[99, M.index(k)] for _, x in by["decentral_nodefense"]])
    t = st.ttest_ind(a, b, equal_var=False)
    print(f"misinfo vs nodefense {k}: {a.mean():.0f} vs {b.mean():.0f}  p={t.pvalue:.3f}")

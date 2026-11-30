import glob, json, os, sys
import numpy as np
from scipy import stats as st
R = sys.argv[1]
T9 = st.t.ppf(0.95, 9)
M = ["likes", "reposts", "good_comments", "bad_comments"]
by = {}
for d in sorted(glob.glob(f"{R}/results/full_*/*_r*")):
    f = sorted(glob.glob(f"{d}/results/post_stats_data_*.npy"))
    if f:
        by.setdefault(os.path.basename(d).rsplit("_r", 1)[0], []).append((os.path.basename(os.path.dirname(d)) + "/" + os.path.basename(d), np.load(f[-1])))
P = {}
for r in json.load(open(f"{R}/paper_fig_values.json")):
    if r.get("value") is None: continue
    v = r["label_at_100"] or r["value"]; h = (r["band_high"] - r["band_low"]) / 2
    P[(r["fig"], r["condition"], r["metric"], r["step"])] = (v, h * np.sqrt(10) / T9 * np.sqrt(10 / 9))

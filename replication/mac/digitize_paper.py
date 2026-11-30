"""Read the paper's Fig. 2 and Fig. 5a curves (mean and 90% band) off the arXiv source images.

The images are matplotlib PNGs from their figure script: a dashed or dotted line per condition (the mean
over 10 runs) and a fill_between band in the same colour at low alpha. For each image this script
  1. finds the axes frame and calibrates both axes from the tick marks (values given below),
  2. at each requested step, takes the line's row as the median of pixels close to the line colour
     (dashes have gaps, so the nearest columns within +-3 px are used),
  3. classifies every pixel of the column by which bands cover it (nearest composite colour among all
     subsets of the bands, alpha fitted from the image), and takes each band's top and bottom edge as
     the extent of the covered run that contains its line.
Outputs JSON with value, band low and band high per figure, metric, condition and step.

Usage: python digitize_paper.py <arxiv source dir> <out.json>
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

COL = {"green": (0, 128, 0), "red": (255, 0, 0), "purple": (128, 0, 128), "blue": (0, 0, 255)}

# figure -> (file, metric, [(condition, colour)] in plot order, y ticks, x ticks, label at step 100)
FIGS = [
    ("fig2", "figs/misinformation_baseline/both_likes_results_misinformation_5.06_qwen7b_baseline.png", "likes",
     [("decentralized", "green"), ("centralized", "red"), ("only_good", "purple")],
     [0, 100, 200, 300, 400, 500, 600], {"decentralized": 583.9, "centralized": 479.1, "only_good": 325.1}),
    ("fig2", "figs/misinformation_baseline/both_reposts_results_misinformation_5.06_qwen7b_baseline.png", "reposts",
     [("decentralized", "green"), ("centralized", "red"), ("only_good", "purple")],
     [0, 10, 20, 30, 40, 50, 60, 70], {"decentralized": 65.2, "centralized": 49.0, "only_good": 26.0}),
    ("fig2", "figs/misinformation_baseline/both_good_comments_results_misinformation_5.06_qwen7b_baseline.png",
     "good_comments", [("decentralized", "green"), ("centralized", "red"), ("only_good", "purple")],
     [0, 1000, 2000, 3000, 4000], {"decentralized": 4117.7, "centralized": 3114.7, "only_good": 2985.3}),
    ("fig5a", "figs/intervention_misinformation_metric.png", "good_comments",
     [("nodefense", "blue"), ("prebunking", "green"), ("debunking", "red"), ("banning", "purple")],
     [0, 1000, 2000, 3000, 4000], {}),
]
X_TICKS = [0, 20, 40, 60, 80, 100]
STEPS = [8, 10, 25, 50, 75, 100]


def frame(im):
    dark = im.sum(2) < 200
    rows = [r for r in range(im.shape[0]) if dark[r].sum() > 0.5 * im.shape[1]]
    cols = [c for c in range(im.shape[1]) if dark[:, c].sum() > 0.5 * im.shape[0]]
    return min(rows), max(rows), min(cols), max(cols)


def ticks_y(im, top, bot, left):
    """Rows of the left-axis tick marks (short dark segments just outside the frame)."""
    seg = im[top:bot + 1, left - 4:left].sum(2) < 200
    rows = [top + r for r in range(seg.shape[0]) if seg[r].all()]
    return group(rows)


def ticks_x(im, top, bot, left, right):
    seg = im[bot + 1:bot + 4, left:right + 1].sum(2) < 200
    cols = [left + c for c in range(seg.shape[1]) if seg[:, c].all()]
    return group(cols)


def group(idx):
    out, cur = [], []
    for i in idx:
        if cur and i - cur[-1] > 1:
            out.append(np.mean(cur)); cur = []
        cur.append(i)
    if cur:
        out.append(np.mean(cur))
    return out


def fit(px, vals):
    a, b = np.polyfit(px, vals, 1)
    return lambda p: a * p + b, lambda v: (v - b) / a


def composite(layers, alpha):
    c = np.array([255.0, 255.0, 255.0])
    for col in layers:
        c = c * (1 - alpha) + alpha * np.array(col)
    return c


def main(src, out):
    src = Path(src)
    res = []
    for fig, fn, metric, series, yt, labels in FIGS:
        im = np.array(Image.open(src / fn).convert("RGB")).astype(float)
        top, bot, left, right = frame(im)
        tyr = ticks_y(im, top, bot, left)
        txc = ticks_x(im, top, bot, left, right)
        if len(tyr) != len(yt) or len(txc) != len(X_TICKS):
            raise SystemExit(f"{fn}: found {len(tyr)} y ticks, {len(txc)} x ticks")
        y_of_row, _ = fit(sorted(tyr, reverse=True), yt)       # rows grow downward
        _, col_of_x = fit(txc, X_TICKS)
        # alpha: the band colour most common near each line, assumed single-layer, gives alpha per channel
        cols = [COL[c] for _, c in series]
        subsets = [s for k in range(len(cols) + 1) for s in itertools.combinations(range(len(cols)), k)]
        alpha = fit_alpha(im, top, bot, left, right, cols)
        pal = np.array([composite([cols[i] for i in s], alpha) for s in subsets])
        for step in STEPS:
            x = int(round(col_of_x(step)))
            x = min(x, right - 3)
            for si, (cond, cname) in enumerate(series):
                line = line_row(im, x, top, bot, COL[cname])
                if line is None:
                    res.append(dict(fig=fig, metric=metric, condition=cond, step=step, value=None)); continue
                lo, hi = band_rows(im, x, top, bot, line, si, subsets, pal)
                res.append(dict(fig=fig, metric=metric, condition=cond, step=step,
                                value=round(y_of_row(line), 1), band_low=round(y_of_row(hi), 1),
                                band_high=round(y_of_row(lo), 1),
                                label_at_100=labels.get(cond) if step == 100 else None))
        print(f"{fn}: frame {top}-{bot} x {left}-{right}, alpha {alpha:.3f}")
    Path(out).write_text(json.dumps(res, indent=1))
    for r in res:
        if r.get("value") is not None:
            print(f"{r['fig']:5} {r['metric']:13} {r['condition']:13} {r['step']:3} "
                  f"{r['value']:8.1f} [{r['band_low']:8.1f}, {r['band_high']:8.1f}]"
                  + (f"  label {r['label_at_100']}" if r.get("label_at_100") else ""))


def fit_alpha(im, top, bot, left, right, cols):
    """Alpha that best explains light tinted pixels as one band over white (median over pixels)."""
    a = []
    sub = im[top + 2:bot - 1, left + 2:right - 1].reshape(-1, 3)
    for col in cols:
        col = np.array(col, float)
        # channels where the colour is 0 drop to 255(1-a): pixels with exactly that tint pattern
        for p in sub[(sub.min(1) > 180) & (sub.min(1) < 250)]:
            est = (255 - p) / (255 - col + 1e-9)
            est = est[(255 - col) > 100]
            if len(est) and est.std() < 0.01:
                pred = 255 * (1 - est.mean()) + est.mean() * col
                if np.abs(pred - p).max() < 3:
                    a.append(est.mean())
    return float(np.median(a))


def line_row(im, x, top, bot, col):
    col = np.array(col, float)
    for dx in [0, -1, 1, -2, 2, -3, 3, -4, -5, -6, -7, -8]:
        c = im[top + 1:bot, x + dx]
        d = np.abs(c - col).max(1)
        rows = np.where(d < 60)[0]
        if len(rows):
            return top + 1 + float(np.median(rows))
    return None


def band_rows(im, x, top, bot, line, si, subsets, pal):
    c = im[top + 1:bot, x]
    d = ((c[:, None, :] - pal[None]) ** 2).sum(2)
    lab = d.argmin(1)
    ok = np.array([si in subsets[l] for l in lab])
    near = d.min(1) < 400                                  # pixels that are neither text nor a line
    r0 = int(round(line)) - (top + 1)
    lo = r0
    while lo - 1 >= 0 and (ok[lo - 1] or not near[lo - 1]):
        lo -= 1
    hi = r0
    while hi + 1 < len(ok) and (ok[hi + 1] or not near[hi + 1]):
        hi += 1
    return top + 1 + lo, top + 1 + hi


if __name__ == "__main__":
    main(*sys.argv[1:3])

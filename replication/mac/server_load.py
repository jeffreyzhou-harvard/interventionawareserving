"""Where the vLLM server's time goes in MAC jobs, from each job's Prometheus dump (telemetry/vllm_metrics.prom.gz).

  load   generated and prompt tokens per second and KV use, by number of requests in flight
  model  least-squares fit over the 10 s scrapes with the server busy:
         seconds = a * engine iterations + b * prompt tokens
         and the share of busy time each term explains. Prompt tokens include cache hits, which are 2-3% of
         them in the B20 runs.

Usage: python server_load.py OUT [OUT ...]
"""
import os
import sys

import numpy as np
from scipy.optimize import nnls

import analyze

BUSY = 10  # requests in flight above which a scrape interval counts as busy
BANDS = [(0, 2), (2, 6), (6, 12), (12, 18), (18, 22), (22, 30), (30, 38), (38, 1000)]


def intervals(out):
    """Per scrape interval: seconds, mean requests in flight, mean KV use, iterations, prompt and generated tokens."""
    ser = analyze.parse_prom(os.path.join(out, "telemetry", "vllm_metrics.prom.gz"))
    names = ["vllm:num_requests_running", "vllm:gpu_cache_usage_perc", "vllm:iteration_tokens_total_count",
             "vllm:iteration_tokens_total_sum", "vllm:generation_tokens_total"]
    n = min(len(ser[k]) for k in names)
    if n < 2:
        sys.exit(f"{out}: no server metrics")
    t = np.array([x[0] for x in ser[names[0]][:n]])
    run, kv, iters, toks, gen = (np.array([x[1] for x in ser[k][:n]]) for k in names)
    mid = lambda a: (a[:-1] + a[1:]) / 2
    d_gen = np.diff(gen)
    # iteration_tokens counts every token an iteration handles, so prompt tokens = total - generated
    return {"dt": np.diff(t), "running": mid(run), "kv": mid(kv), "iters": np.diff(iters),
            "prompt": np.diff(toks) - d_gen, "gen": d_gen}


def main():
    rows = []
    for out in sys.argv[1:]:
        v = intervals(out)
        rows.append(v)
        print(f"== {os.path.basename(out.rstrip('/'))}: {v['gen'].sum() / v['dt'].sum():.0f} generated and "
              f"{v['prompt'].sum() / v['dt'].sum():.0f} prompt tokens/s, "
              f"{v['running'].mean():.1f} requests in flight, KV max {v['kv'].max():.2f}")
        print("   in flight  intervals  gen tok/s  per request  prompt tok/s    KV")
        for lo, hi in BANDS:
            m = (v["running"] >= lo) & (v["running"] < hi)
            if m.sum() < 5:
                continue
            g = v["gen"][m].sum() / v["dt"][m].sum()
            print(f"   {lo:>3}-{min(hi, 99):<5} {m.sum():>9} {g:>10.0f} {g / v['running'][m].mean():>12.1f} "
                  f"{v['prompt'][m].sum() / v['dt'][m].sum():>13.0f} {v['kv'][m].mean():>5.2f}")
    v = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    busy = v["running"] >= BUSY
    X, y = np.column_stack([v["iters"][busy], v["prompt"][busy]]), v["dt"][busy]
    coef, _ = nnls(X, y)
    share = (X * coef).sum(0) / y.sum()
    err = np.abs((X * coef).sum(1) - y).mean() / y.mean()
    print(f"\ntime model over {busy.sum()} busy intervals: {coef[0] * 1e3:.1f} ms per iteration + "
          f"{coef[1] * 1e3:.3f} ms per prompt token (mean error {err:.0%})")
    print(f"share of busy time: decode iterations {share[0]:.0%}, prompt processing {share[1]:.0%}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build the public figure page for the full w250 run from figures/figures.json (captions and numbers live there).
  python page_w250_full.py --figures outputs/w250_full_seq/figures --out <site>/w250-branch-serving
Copies the PNG/SVG figures and small CSVs next to index.html.
"""
import argparse, html, json, os, shutil

CSS = """
:root{--bg:#fbfaf7;--card:#ffffff;--ink:#1d1d1b;--mute:#6b6a65;--line:#e6e5e0;--accent:#2a78d6}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#17171a;--card:#232326;--ink:#e8e6e1;--mute:#9a978f;--line:#33332f;--accent:#3987e5}}
:root[data-theme="dark"]{--bg:#17171a;--card:#232326;--ink:#e8e6e1;--mute:#9a978f;--line:#33332f;--accent:#3987e5}
*{box-sizing:border-box}
body{background:var(--bg);color:var(--ink);font:16px/1.6 system-ui,-apple-system,sans-serif;max-width:880px;margin:40px auto;padding:0 16px}
h1{font-size:26px;line-height:1.25;margin:0 0 6px}h2{font-size:18px;margin:36px 0 8px}
.sub{color:var(--mute);margin:0 0 20px}
a{color:var(--accent)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:18px 0}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px}
.tile b{display:block;font-size:22px;font-variant-numeric:tabular-nums}.tile span{color:var(--mute);font-size:13px}
figure{margin:22px 0;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
figure img{width:100%;height:auto;background:#fff;border-radius:6px;display:block}
figcaption{font-size:14.5px;margin-top:10px}figcaption .dl{color:var(--mute);font-size:13px}
table{border-collapse:collapse;font-size:13.5px;width:100%;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid var(--line);padding:4px 6px;text-align:right}th:first-child,td:first-child{text-align:left}
.scroll{overflow-x:auto}
ul{padding-left:20px}li{margin:3px 0}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = json.load(open(os.path.join(a.figures, "figures.json")))
    h = d["headline"]
    F = {f["name"]: f for f in d["figures"]}
    for f in os.listdir(a.figures):
        if f.endswith((".png", ".svg", ".csv", ".json")):
            shutil.copy(os.path.join(a.figures, f), os.path.join(a.out, f))
    n5 = F["fig5_reuse"]["numbers"]
    n3 = F["fig3_a100_vs_mig"]["numbers"]
    n4 = F["fig4_latency"]["numbers"]
    tiles = [
        (f"{h['branches']}", "branches (control + 250 seeded), 10 LLM steps each"),
        (f"{h['llm_calls']:,}", "LLM calls"),
        (f"{h['prompt_tokens'] / 1e6:.0f}M", "prompt tokens"),
        (f"{h['job_makespan_h']:.2f} h", "job time on 4 × A100"),
        (f"{h['branch_median_s']:.0f} s", "median time per branch"),
        (f"{n3['speedup_total']:.1f}×", "faster than a MIG 3g.20gb slice"),
        (f"{n5['achieved_pct']:.0f}%", "prompt tokens served from cache"),
        (f"{n5['cross_branch_best_pct']:.0f}%", "prompt tokens another branch already computed"),
    ]
    order = ["fig1_workload", "fig2_branch_time", "fig3_a100_vs_mig", "fig4_latency", "fig5_reuse",
             "fig6_anatomy", "fig7_utilisation"]
    titles = {"fig1_workload": "1. Workload", "fig2_branch_time": "2. Time per branch and stability",
              "fig3_a100_vs_mig": "3. A100 vs MIG slice", "fig4_latency": "4. Where request time goes",
              "fig5_reuse": "5. Prefix reuse: achieved vs available",
              "fig6_anatomy": "6. Anatomy of one branch", "fig7_utilisation": "7. GPU hardware counters"}
    figs = []
    for name in order:
        f = F[name]
        figs.append(f"""<h2 id="{name}">{titles[name]}</h2>
<figure><a href="{name}.png"><img src="{name}.png" alt="{html.escape(titles[name])}" loading="lazy"></a>
<figcaption>{html.escape(f['caption'])} <span class="dl">(<a href="{name}.svg">SVG</a>, <a href="{name}.png">PNG</a>)</span></figcaption></figure>""")
    rows = "".join(
        f"<tr><td>{s}</td><td>{v['achieved']}</td><td>{v['host']}</td><td>{v['within']}</td><td>{v['ctrl']}</td>"
        f"<td>{v['other']}</td><td>{n4['mean_queue_s'][s]}</td><td>{n4['mean_prefill_s'][s]}</td>"
        f"<td>{n4['mean_decode_s'][s]}</td></tr>" for s, v in n5["by_step"].items())
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Branching Simulation Serving</title><style>{CSS}</style></head><body>
<p class="sub"><a href="../">← Michelle Liu</a></p>
<h1>Serving a branching LLM-agent simulation: 251 counterfactual branches on 4 × A100</h1>
<p class="sub">Baseline run for a systems study of intervention-aware LLM serving. Branches run one at a time per GPU, with the prefix cache flushed before each. Run of 2026-11-25 (Slurm job 63508559).</p>
<div class="tiles">{''.join(f'<div class="tile"><b>{v}</b><span>{html.escape(t)}</span></div>' for v, t in tiles)}</div>

<h2>Setup</h2>
<ul>
<li><b>Workload.</b> An OASIS social-media simulation with 250 LLM agents (36 well-connected "core" users). After a warm-up, the world is forked at step 6: a control branch, plus one branch per agent in which that agent posts the same rumour. Each branch then runs steps 7–16. Agents are activated by a seeded draw, so the same agents act at the same step in every branch. Only the content they see differs.</li>
<li><b>Model and server.</b> Qwen3-4B-Instruct-2507 on SGLang 0.5.10.post1 with deterministic inference (Triton attention), the <code>lpm</code> schedule, chunked prefill of 4,096 tokens, and HiCache (host KV tier at 1.5× the GPU pool, write-through, LRU). The GPU KV pool holds 431k tokens. Every call returns top-5 logprobs.</li>
<li><b>Hardware.</b> One whole node, held exclusively: 4 × A100-SXM4-80GB (NVLink), 2 × 32-core Ice Lake, 1 TB RAM. One server per GPU. Each server runs about 63 branches in sequence, with its client's cores and memory bound to that GPU's NUMA node. All 36 nodes of the partition are this type.</li>
<li><b>Comparison run.</b> The MIG comparison (figure 3) uses an earlier test on one MIG 3g.20gb slice of an A100, with the same server settings and the same four branches.</li>
</ul>

{''.join(figs)}

<h2>Per-step numbers</h2>
<div class="scroll"><table><thead><tr><th>step</th><th>achieved hit %</th><th>from host tier %</th><th>within-branch prefix %</th><th>prefix shared with control %</th><th>prefix shared with best other branch %</th><th>queued s</th><th>prefill s</th><th>decode s</th></tr></thead><tbody>{rows}</tbody></table></div>
<p class="sub">Percentages are shares of all prompt tokens at that step. Times are means per request. Download: <a href="per_step.csv">per_step.csv</a>, <a href="branches.csv">branches.csv</a> (one row per branch), <a href="figures.json">figures.json</a> (every number and caption).</p>

<h2>Caveats</h2>
<ul>
<li>Extra GPU and node telemetry (DCGM counters, 1-s PCIe, per-core CPU) was attached 2.1 h into the 5.7 h job, so figures 6 and 7 cover only the last 3.6 h. That monitor ran as one extra process on core 0. Branches took 327.7 s on average before it attached (93 branches) and 325.5 s after (155 branches).</li>
<li>The MIG and A100 runs are separate jobs on different nodes, though they use the same code, server flags and branches.</li>
<li>Cross-branch reuse is measured offline, as the longest common token prefix with other branches' prompts for the same agent and step. It is an upper bound on what running branches together could reuse, not a measured speed-up.</li>
<li>{n4['aborted_requests']} of {h['llm_calls']:,} requests (0.35%) ended in an abort. 248 of these are one call, agent 147 at step 7, which aborted in 248 of the 251 branches. So the aborts are a property of that prompt, not of load.</li>
<li>The concurrent counterpart of this run, which would test cross-branch reuse directly, has not been run yet.</li>
</ul>
<p class="sub">Simulated agents and content only. No personal data. Figures and code: Michelle Liu.</p>
</body></html>"""
    open(os.path.join(a.out, "index.html"), "w").write(page)
    print("wrote", os.path.join(a.out, "index.html"))


if __name__ == "__main__":
    main()

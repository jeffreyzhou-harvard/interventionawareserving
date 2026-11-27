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


def sched_section(sdir, out):
    """Branch-scheduling section (docs/adaptive_scheduler.md), from figures_sched.py's figures.json."""
    F = {f["name"]: f for f in json.load(open(os.path.join(sdir, "figures.json")))}
    for f in os.listdir(sdir):
        if f.endswith((".png", ".svg")):
            shutil.copy(os.path.join(sdir, f), os.path.join(out, f))
    pol = F["sched3_policy"]["numbers"]
    titles = {"sched1_calibration": "S1. Calibration: simulated vs measured cache hit",
              "sched2_time_model": "S2. Calibration: step-time model",
              "sched3_policy": "S3. Makespan by group size",
              "sched4_per_step": "S4. Why splitting groups does not help",
              "sched5_cachesize": "S5. Cache size and request order"}
    figs = "".join(f"""<h2 id="{n}">{t}</h2>
<figure><a href="{n}.png"><img src="{n}.png" alt="{html.escape(t)}" loading="lazy"></a>
<figcaption>{html.escape(F[n]['caption'])} <span class="dl">(<a href="{n}.svg">SVG</a>, <a href="{n}.png">PNG</a>)</span></figcaption></figure>"""
                   for n, t in titles.items())
    gain = 100 * (1 - pol["agent"]["63"] / pol["seq_flush"])
    return f"""<h1 id="sched" style="margin-top:48px">Scheduling the branches together (simulated)</h1>
<p class="sub">The run above wastes most of its reuse: 68% of prompt tokens had already been computed by another branch, but only 30% came from cache. How should one server order 63 branches' calls to recover that? Every branch's prompts are the same under any schedule (deterministic inference), so the recorded token stream of this run can be replayed through a cache simulator for any schedule. The simulator and a step-time model are calibrated on this run (S1, S2), then used to compare schedules (S3–S5). These are predictions; a GPU validation run comes next.</p>
<ul>
<li><b>Run every branch together and order requests by agent.</b> All 63 branches per GPU together, with the proxy releasing each step's calls agent by agent, are predicted at {pol['agent']['63']:.2f} h per GPU against {pol['seq_flush']:.2f} h for the schedule as run ({gain:.0f}% less), computing about half as many prompt tokens.</li>
<li><b>Negative result: shrinking groups as the cache fills.</b> The scheduler first proposed splitting groups when their predicted working set outgrows the cache (63 branches early, down to 1 by the last step). It is slower than fixed groups of 16 ({pol['adaptive_dfs']:.2f} h). The working-set model was too pessimistic: calls for the same agent run back to back, so its shared prefix is reused while still resident, and splitting only gives up reuse at the late steps, where prompts are longest.</li>
<li><b>Order is what protects a small cache.</b> If each branch sends its calls as one burst, large groups thrash in a small cache (at 63k tokens, all 63 together become slower than one at a time). Ordering by agent keeps them near 4.4 h at every cache size tested.</li>
</ul>
{figs}
<p class="sub">Not modelled: KV held by in-flight requests, request retractions, decode-batching gains (the model gives concurrency none) and client CPU limits. Design and method: docs/adaptive_scheduler.md in the project repository.</p>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sched", help="figures_sched.py output dir: adds the branch-scheduling section")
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
    sched_html = sched_section(a.sched, a.out) if a.sched else ""
    rumour_html = ""
    rj = os.path.join(a.figures, "rumour.json")
    if os.path.exists(rj):
        R = json.load(open(rj))
        S, RF = R["summary"], {f["name"]: f for f in R["figures"]}
        hub = S["hub"]
        g = hub["groups"]
        gl = list(g.values())
        top10 = RF["rumour_top"]["numbers"]["top10"]
        trows = "".join(
            f"<tr><td>{int(t['rank'])}</td><td>agent {t['seed_agent']}</td>"
            f"<td>{t['followers']}</td><td>{t['exposed']}</td><td>{t['engaged']}</td><td>{t['reposts_quotes']}</td>"
            f"<td>{'' if t['step_10pct'] in (None, 'nan') or t['step_10pct'] != t['step_10pct'] else int(t['step_10pct'])}</td></tr>"
            for t in top10)
        rfigs = []
        rtitles = {"rumour_curves": "R1. Diffusion: 36 core seeders vs the regular control", "rumour_followers": "R2. Reach vs the core seeder's followers",
                   "rumour_hub": "R3. Agent 22's early repost", "rumour_top": "R4. All 36 core seeders ranked"}
        for name in ["rumour_curves", "rumour_followers", "rumour_hub", "rumour_top"]:
            f = RF[name]
            rfigs.append(f"""<h2 id="{name}">{rtitles[name]}</h2>
<figure><a href="{name}.png"><img src="{name}.png" alt="{html.escape(rtitles[name])}" loading="lazy"></a>
<figcaption>{html.escape(f['caption'])} <span class="dl">(<a href="{name}.svg">SVG</a>, <a href="{name}.png">PNG</a>)</span></figcaption></figure>""")
        best = top10[0]
        cs, C = S, S["control"]
        rumour_html = f"""<h1 id="rumour" style="margin-top:48px">What the run found: which core user spread the rumour fastest</h1>
<p class="sub">Each seeded branch starts from the same world at step 6. One agent posts the same water-contamination rumour; the branches then run steps 7–16. Exposure counts agents whose feed showed the seed post or a repost or quote of it. Engagement counts agents who liked, commented on, reposted or quoted it, or followed the poster.</p>
<p class="sub"><b>What is compared.</b> The 36 core users as seeders, against one regular user as a control: agent {S['control_agent']}, the lowest-id regular user, chosen by rule before looking at outcomes. Regular users are not compared with each other. In this follow graph they have no followers, and their reach turned out to hinge on one sampled decision by another agent (see below).</p>
<ul>
<li><b>Fastest: agent {best['seed_agent']}</b> ({best['followers']} followers). Its rumour reached {best['exposed']} of 250 agents ({100*best['exposed']/250:.1f}%), with {best['engaged']} engaging and {best['reposts_quotes']} reposts or quotes; 10% by step {int(best['step_10pct'])}, 25% by step {int(best['step_25pct'])}. Next: agent {top10[1]['seed_agent']} ({top10[1]['exposed']}) and agent {top10[2]['seed_agent']} ({top10[2]['exposed']}). Slowest: agent 11 (27).</li>
<li><b>Every core seeder beat the control.</b> Median core reach was {S['core_median_exposed_pct']}% (range {S['core_min_exposed_pct']}–{S['core_max_exposed_pct']}%), against {C['exposed_pct']}% ({C['exposed']} agents) for the control: {S['core_ratio_vs_control_median']}× at the median. Engagement: {S['core_median_engaged_pct']}% vs {C['engaged_pct']}%. All {S['core_reaching_10pct']} core seeders passed 10% by step 16; only {S['core_reaching_25pct']} passed 25%.</li>
<li><b>Spread is slow and mostly linear.</b> Reposts are few (median {S['core_median_reposts']:.0f} per branch), so the seed post's own audience carries most of the reach. Engagement is mostly comments: {S['core_engaged_by_kind_total'].get('create_comment', 0)} commenting agents vs {S['core_engaged_by_kind_total'].get('like_post', 0)} liking and {S['core_engaged_by_kind_total'].get('repost', 0)} reposting, summed over core branches.</li>
<li><b>Follower count explains only part of it.</b> Spearman {S['spearman_followers_exposed']} with reach and {S['spearman_followers_engaged']} with engagement across the 36 core seeders ({S['followers_range'][0]}–{S['followers_range'][1]} followers). Agent 23 is second with only 25 followers; agent 30 has the most (43) and is fourth.</li>
<li><b>One early repost matters here too.</b> Core user {hub['hub_agent']} reposted the rumour at step {hub['hub_step']} in {gl[0]['n']} of the 35 other core branches; those reached a median {gl[0]['median_exposed_pct']}% against {gl[1]['median_exposed_pct']}% for the {gl[1]['n']} where it didn't. In the regular branches this decision was shown to flip on nothing but the author's id number, so part of the gaps between core seeders is likely sampling luck rather than the seeder.</li>
</ul>
{''.join(rfigs)}
<h2>Top 10 core seeders</h2>
<div class="scroll"><table><thead><tr><th>rank</th><th>seed agent</th><th>followers</th><th>saw it</th><th>engaged</th><th>reposts / quotes</th><th>step reaching 10%</th></tr></thead><tbody>{trows}</tbody></table></div>
<p class="sub">Control: agent {S['control_agent']}, {C['exposed']} saw it, {C['engaged']} engaged, {C['reposts_quotes']} reposts. All 37 compared branches: <a href="rumour_branches.csv">rumour_branches.csv</a>; numbers and captions: <a href="rumour.json">rumour.json</a>.</p>
<p class="sub">Limits. The follow graph copies the OASIS paper's misinformation setup (App. E.2): regular users follow the core users who share an interest topic, and the paper describes no other follows. We read that as none, so regular users have no followers. There is one run per seeder: sampling uses temperature 0.7 with seeds fixed per call, and agents are activated by a seeded draw that is the same in every branch, so differences of a few agents between core seeders may not hold up across repeats. The model is Qwen3-4B, not the paper's Llama-3-8B, in a 250-agent scaled-down world.</p>
"""
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Branching Simulation Serving</title><style>{CSS}</style></head><body>
<p class="sub"><a href="../">← Michelle Liu</a></p>
<h1>Serving a branching LLM-agent simulation: 251 counterfactual branches on 4 × A100</h1>
<p class="sub">Three parts: <a href="#fig1_workload">serving results</a>, <a href="#sched">scheduling the branches together</a> (simulated, calibrated on this run) and <a href="#rumour">what the simulation found</a> (which core user spread the rumour fastest).</p>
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

{sched_html}
{rumour_html}
<h2>Caveats (serving results)</h2>
<ul>
<li>Extra GPU and node telemetry (DCGM counters, 1-s PCIe, per-core CPU) was attached 2.1 h into the 5.7 h job, so figures 6 and 7 cover only the last 3.6 h. That monitor ran as one extra process on core 0. Branches took 327.7 s on average before it attached (93 branches) and 325.5 s after (155 branches).</li>
<li>The MIG and A100 runs are separate jobs on different nodes, though they use the same code, server flags and branches.</li>
<li>Cross-branch reuse is measured offline, as the longest common token prefix with other branches' prompts for the same agent and step. It is an upper bound on what running branches together could reuse, not a measured speed-up.</li>
<li>{n4['aborted_requests']} of {h['llm_calls']:,} requests (0.35%) ended in an abort. 248 of these are one call, agent 147 at step 7, which aborted in 248 of the 251 branches. So the aborts are a property of that prompt, not of load.</li>
<li>The concurrent counterpart of this run, which would test cross-branch reuse directly, has not been run yet. The scheduling section's numbers are predictions from a simulator calibrated on this run.</li>
</ul>
<p class="sub">Simulated agents and content only. No personal data. Figures and code: Michelle Liu.</p>
</body></html>"""
    open(os.path.join(a.out, "index.html"), "w").write(page)
    print("wrote", os.path.join(a.out, "index.html"))


if __name__ == "__main__":
    main()

"""fork_predict.py's statistics and stub_server.py's prompt-keyed replies."""
import json
import math
import os
import subprocess
import sys

MAC = os.path.join(os.path.dirname(__file__), "..", "replication", "mac")
sys.path.insert(0, MAC)

import fork_predict as fp  # noqa: E402


def test_fit_residual_sd_exact_line_and_noise():
    x = [1.0, 2.0, 3.0, 4.0]
    res, corr = fp.fit_residual_sd(x, [2 * v + 1 for v in x])
    assert res < 1e-9 and math.isclose(corr, 1.0)
    res, corr = fp.fit_residual_sd(x, [3.0, 5.0, 6.0, 10.0])   # least squares: 0.5 + 2.2 x, residuals .3 .1 -1.1 .7
    assert math.isclose(res, math.sqrt((0.09 + 0.01 + 1.21 + 0.49) / 2)) and 0.9 < corr < 1


def test_sd_interval_brackets_the_estimate():
    lo, hi = fp.sd_interval(68.0, 4)
    assert lo < 68 < hi and math.isclose(lo, 44, abs_tol=1.5) and math.isclose(hi, 161, abs_tol=5)


def write_run(job, name, counts, per_step=10.0):
    d = os.path.join(job, name)
    os.makedirs(d)
    with open(os.path.join(d, "steps.jsonl"), "w") as f:
        for k, c in enumerate(counts, 1):
            f.write(json.dumps({"step": k, "t_start": k * per_step, "t_end": (k + 1) * per_step,
                                "stats_row": [0.0, 0.0, float(c), 0.0]}) + "\n")


def test_load_skips_forks_and_report_sizes_designs(tmp_path):
    job = str(tmp_path / "job")
    # 4 no-defense runs: the count after step 2 fixes most of what follows
    for i, (a, b) in enumerate([(10, 31), (20, 60), (30, 91), (40, 120)], 1):
        write_run(job, f"decentral_nodefense_r{i}", [0, a // 2, a, b])
    for i, (a, b) in enumerate([(12, 30), (28, 82)], 1):
        write_run(job, f"decentral_debunking_r{i}", [0, a // 2, a, b])
    d = os.path.join(job, "decentral_debunking_r1a")          # a fork: its steps do not start at 1
    os.makedirs(d)
    with open(os.path.join(d, "steps.jsonl"), "w") as f:
        f.write(json.dumps({"step": 3, "t_start": 0, "t_end": 1, "stats_row": [0, 0, 5, 0]}) + "\n")
    by = fp.load([job])
    assert len(by["decentral_nodefense"]) == 4 and len(by["decentral_debunking"]) == 2
    r = subprocess.run([sys.executable, os.path.join(MAC, "fork_predict.py"), job, "--fork-step", "2",
                        "--json", str(tmp_path / "p.json")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    out = json.load(open(tmp_path / "p.json"))
    assert math.isclose(out["time_share"]["decentral_nodefense"], 0.5)       # 2 of 4 equal steps
    assert out["spread"]["corr"] > 0.99 and out["spread"]["residual_sd"] < out["spread"]["sd_later"]
    assert out["sizing"]["forked"]["estimate"]["families"] < out["sizing"]["independent_later_per_arm"]


def test_stub_replies_depend_only_on_the_prompt():
    import stub_server as st
    a = st.keyed_action("some prompt post_id: 7", ["7", "9"])
    assert a == st.keyed_action("some prompt post_id: 7", ["7", "9"])
    names = {st.keyed_action(f"prompt {i}", ["7", "9"])["name"] for i in range(300)}
    assert names == {"like_post", "create_comment", "repost", "create_post", "do_nothing"}
    assert st.keyed_action("no ids here 1", [])["name"] in ("create_post", "do_nothing")

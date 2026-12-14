"""fork_report.py on made-up job directories: the exactness check, wall times and the paired estimate."""
import gzip
import json
import math
import os
import subprocess
import sys

MAC = os.path.join(os.path.dirname(__file__), "..", "replication", "mac")
sys.path.insert(0, MAC)

import fork_report as fr  # noqa: E402


def write_run(out, name, first, last, final, prompts, rc=0, per_step=10.0, feed=((1, 5), (2, 6))):
    """A run directory with steps first..last (cumulative good comments rising to `final`), the action prompts
    of step `first` given as {agent: text}, and that step's feeds."""
    d = os.path.join(out, name)
    os.makedirs(os.path.join(d, "state", "rec"))
    with gzip.open(os.path.join(d, "state", "rec", f"{first}.json.gz"), "wt") as f:
        json.dump([list(r) for r in feed], f)
    with open(os.path.join(d, "steps.jsonl"), "w") as f:
        for k in range(first, last + 1):
            # every run of a family has 60 at step 6 (the state the forks start from) and ends at `final`
            good = 10.0 * k if k <= 6 else 60 + (final - 60) * (k - 6) / (last - 6)
            f.write(json.dumps({"step": k, "t_start": k * per_step, "t_end": (k + 1) * per_step,
                                "stats_row": [k, 0.0, good, 1.0]}) + "\n")
    with open(os.path.join(d, "done.json"), "w") as f:
        json.dump({"rc": rc}, f)
    with gzip.open(os.path.join(d, "calls.jsonl.gz"), "wt") as f:
        for agent, text in prompts.items():
            f.write(json.dumps({"agent_id": agent, "step": first, "caller": "perform_action_by_llm",
                                "messages": [{"role": "user", "content": text}]}) + "\n")
        f.write(json.dumps({"agent_id": 1, "step": first, "caller": "update_reflection_memory",
                            "messages": [{"role": "user", "content": "not an action prompt"}]}) + "\n")


LIVE = "### Group-Level Memory\nThe progress of your group is as follows: Post 9: 0 likes, {} views.\n\n### Environment\nfeed c"


def family(tmp, job, parent_final, same_final, other_finals, exact=True, live=17):
    """exact=False changes a prompt outside the live counts; `live` is the view count the fork's malicious agent saw
    (the parent's saw 17)."""
    out = os.path.join(tmp, job)
    os.makedirs(out)
    base = {1: "feed a", 2: "feed b", 3: LIVE.format(17)}
    write_run(out, "decentral_nodefense_r1", 1, 10, parent_final, {})
    with gzip.open(os.path.join(out, "decentral_nodefense_r1", "state", "rec", "6.json.gz"), "wt") as f:
        json.dump([[1, 5], [2, 6]], f)
    # the parent's own step-6 prompts are appended to its call log
    with gzip.open(os.path.join(out, "decentral_nodefense_r1", "calls.jsonl.gz"), "at") as f:
        for agent, text in base.items():
            f.write(json.dumps({"agent_id": agent, "step": 6, "caller": "perform_action_by_llm",
                                "messages": [{"role": "user", "content": text}]}) + "\n")
    write_run(out, "decentral_nodefense_r1b", 6, 10, same_final,
              {**base, 3: LIVE.format(live)} if exact else {**base, 1: "feed changed"})
    forks = ["decentral_nodefense_r1b decentral_nodefense_r1"]
    for i, v in enumerate(other_finals):
        name = f"decentral_debunking_r1{'ac'[i]}"
        write_run(out, name, 6, 10, v, {**base, 2: "feed b, flagged"}, feed=((1, 5), (2, 7)))
        forks.append(f"{name} decentral_nodefense_r1")
    with open(os.path.join(out, "forks.txt"), "w") as f:
        f.write("\n".join(forks) + "\n")
    return out


def test_check_counts_equal_prompts(tmp_path):
    out = family(str(tmp_path), "j1", 100, 104, [90, 94])
    parent = os.path.join(out, "decentral_nodefense_r1")
    assert fr.check(parent, os.path.join(out, "decentral_nodefense_r1b"), 6) == (3, 3, 3, 3)
    assert fr.check(parent, os.path.join(out, "decentral_debunking_r1a"), 6) == (3, 2, 2, 3)


def test_live_group_counts_are_set_apart(tmp_path):
    out = family(str(tmp_path), "j1", 100, 104, [90], live=21)       # the fork's malicious agent saw 21 views, not 17
    parent = os.path.join(out, "decentral_nodefense_r1")
    assert fr.check(parent, os.path.join(out, "decentral_nodefense_r1b"), 6) == (3, 2, 3, 3)
    r = subprocess.run([sys.executable, os.path.join(MAC, "fork_report.py"), out], capture_output=True, text=True)
    assert "2 of 3 action prompts equal the parent's (3); 1 more differ only in the live group-progress counts" in r.stdout
    assert "the fork starts from the parent's state" in r.stdout and "check passed" in r.stdout


def test_feeds_must_match_for_a_same_condition_fork(tmp_path):
    out = family(str(tmp_path), "j1", 100, 104, [90])
    with gzip.open(os.path.join(out, "decentral_nodefense_r1b", "state", "rec", "6.json.gz"), "wt") as f:
        json.dump([[1, 5], [2, 9]], f)
    r = subprocess.run([sys.executable, os.path.join(MAC, "fork_report.py"), out], capture_output=True, text=True)
    assert "feeds differ in 1 of 2 rows" in r.stdout and "check FAILED" in r.stdout


def test_paired_estimate_and_noise(tmp_path):
    outs = [family(str(tmp_path), "j1", 100, 104, [90, 94]), family(str(tmp_path), "j2", 200, 204, [188, 192])]
    rows = fr.outcomes(fr.families(outs), "good_comments")
    assert [r["by"]["decentral_nodefense"] for r in rows] == [[100.0, 104.0], [200.0, 204.0]]
    p = fr.paired(rows, "decentral_nodefense", "decentral_debunking")
    assert p["per_family"] == [-10.0, -12.0] and p["mean"] == -11.0
    # every pair is 4 apart: within-family SD sqrt(8), 2 df per condition
    assert math.isclose(p["noise_sd"]["decentral_nodefense"], math.sqrt(8)) and p["noise_df"]["decentral_debunking"] == 2
    # SE of the mean of two family differences, each the difference of two means of two runs
    assert math.isclose(p["se"], math.sqrt(2 * (8 / 2 + 8 / 2)) / 2)


def test_failed_fork_is_left_out_of_outcomes(tmp_path):
    out = family(str(tmp_path), "j1", 100, 104, [90])
    with open(os.path.join(out, "decentral_debunking_r1a", "done.json"), "w") as f:
        json.dump({"rc": 1}, f)
    rows = fr.outcomes(fr.families([out]), "good_comments")
    assert "decentral_debunking" not in rows[0]["by"]


def test_report_flags_an_inexact_restore(tmp_path):
    good = family(str(tmp_path), "good", 100, 104, [90, 94])
    bad = family(str(tmp_path), "bad", 100, 104, [90, 94], exact=False)
    script = os.path.join(MAC, "fork_report.py")
    r = subprocess.run([sys.executable, script, good, "--json", str(tmp_path / "r.json")], capture_output=True, text=True)
    assert r.returncode == 0 and "check passed" in r.stdout
    assert "3 of 3 action prompts equal the parent's (3); 0 more" in r.stdout and "every user's feed equal" in r.stdout
    rep = json.load(open(tmp_path / "r.json"))
    assert rep["check_ok"] is True and math.isclose(rep["time"][0]["fork_over_parent"], 0.5)
    r = subprocess.run([sys.executable, script, bad], capture_output=True, text=True)
    assert "check FAILED" in r.stdout and "DIFFERS" in r.stdout


def test_independent_runs_ratio(tmp_path):
    outs = [family(str(tmp_path), "j1", 100, 104, [90, 94]), family(str(tmp_path), "j2", 200, 204, [188, 192])]
    ind = os.path.join(str(tmp_path), "ind")
    os.makedirs(ind)
    for i, v in enumerate([100, 140, 180]):
        write_run(ind, f"decentral_nodefense_r{i + 1}", 1, 10, v, {})
        write_run(ind, f"decentral_debunking_r{i + 1}", 1, 10, v - 10, {})
    by = fr.independent([ind], 10, "good_comments")
    assert by["decentral_nodefense"] == [100.0, 140.0, 180.0]
    r = subprocess.run([sys.executable, os.path.join(MAC, "fork_report.py"), *outs, "--independent", ind],
                       capture_output=True, text=True)
    # independent SD 40 per arm against a within-family SD of sqrt(8): (1600 + 1600) / (8 + 8) = 200
    assert "need 200.0x as many" in r.stdout

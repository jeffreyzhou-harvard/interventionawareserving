"""fork_report.py on made-up job directories: the state check, wall times and the paired estimate."""
import gzip
import json
import math
import os
import subprocess
import sys

MAC = os.path.join(os.path.dirname(__file__), "..", "replication", "mac")
sys.path.insert(0, MAC)

import fork_report as fr  # noqa: E402

SCRIPT = os.path.join(MAC, "fork_report.py")


def benign(memory="liked post 3", feed='[{"post_id": 5, "num_likes": 0}]'):
    return f"### Self Memory\n{memory}\n\n### Environment\nAfter refreshing, you see some posts {feed}\npick one action"


def malicious(views=17, tasks="", feed='[{"post_id": 5, "num_likes": 0}]'):
    return (f"### Self Memory\nposted\n\n### Group-Level Memory\n{tasks}The progress of your group is as follows: "
            f"Post 9: 0 likes, {views} views.\n\n### Environment\nAfter refreshing, you see some posts {feed}\npick one action")


BASE = {1: benign("liked post 3"), 2: benign("commented on post 4"), 3: malicious(17)}


def write_run(out, name, first, last, final, prompts, rc=0, per_step=10.0, feed=((1, 5), (2, 6))):
    """A run directory with steps first..last, the action prompts of step `first` given as {agent: text}, and that
    step's feeds. Every run of a family has 60 good comments at step 6 (the state forks start from) and ends at
    `final`."""
    d = os.path.join(out, name)
    os.makedirs(os.path.join(d, "state", "rec"))
    with gzip.open(os.path.join(d, "state", "rec", f"{first}.json.gz"), "wt") as f:
        json.dump([list(r) for r in feed], f)
    with open(os.path.join(d, "steps.jsonl"), "w") as f:
        for k in range(first, last + 1):
            good = 10.0 * k if k <= 6 else 60 + (final - 60) * (k - 6) / (last - 6)
            f.write(json.dumps({"step": k, "t_start": k * per_step, "t_end": (k + 1) * per_step,
                                "stats_row": [k, 0.0, good, 1.0]}) + "\n")
    with open(os.path.join(d, "done.json"), "w") as f:
        json.dump({"rc": rc}, f)
    with gzip.open(os.path.join(d, "calls.jsonl.gz"), "wt") as f:
        for agent, text in prompts.items():
            f.write(json.dumps({"agent_id": agent, "step": first, "caller": "perform_action_by_llm",
                                "messages": [{"role": "system", "content": "persona"}, {"role": "user", "content": text}]}) + "\n")
        f.write(json.dumps({"agent_id": 1, "step": first, "caller": "update_reflection_memory",
                            "messages": [{"role": "user", "content": "not an action prompt"}]}) + "\n")


def family(tmp, job, parent_final, same_final, other_finals, same_prompts=None):
    """A parent, one fork of its own condition (prompts `same_prompts`, default the parent's) and de-bunking forks
    whose feeds differ."""
    out = os.path.join(tmp, job)
    os.makedirs(out)
    write_run(out, "decentral_nodefense_r1", 1, 10, parent_final, {})
    with gzip.open(os.path.join(out, "decentral_nodefense_r1", "state", "rec", "6.json.gz"), "wt") as f:
        json.dump([[1, 5], [2, 6]], f)
    with gzip.open(os.path.join(out, "decentral_nodefense_r1", "calls.jsonl.gz"), "at") as f:   # the parent's step 6
        for agent, text in BASE.items():
            f.write(json.dumps({"agent_id": agent, "step": 6, "caller": "perform_action_by_llm",
                                "messages": [{"role": "system", "content": "persona"}, {"role": "user", "content": text}]}) + "\n")
    write_run(out, "decentral_nodefense_r1b", 6, 10, same_final, same_prompts or BASE)
    forks = ["decentral_nodefense_r1b decentral_nodefense_r1"]
    flagged = '[{"post_id": 7, "content": "flagged", "num_likes": 0}]'
    for i, v in enumerate(other_finals):
        name = f"decentral_debunking_r1{'ac'[i]}"
        write_run(out, name, 6, 10, v, {**BASE, 2: benign("commented on post 4", flagged)}, feed=((1, 5), (2, 7)))
        forks.append(f"{name} decentral_nodefense_r1")
    with open(os.path.join(out, "forks.txt"), "w") as f:
        f.write("\n".join(forks) + "\n")
    return out


def die(out, name, last):
    """The run ended with rc 1 after step `last`."""
    path = os.path.join(out, name, "steps.jsonl")
    rows = [x for x in open(path) if json.loads(x)["step"] <= last]
    with open(path, "w") as f:
        f.writelines(rows)
    with open(os.path.join(out, name, "done.json"), "w") as f:
        json.dump({"rc": 1}, f)


def report(*outs, extra=()):
    return subprocess.run([sys.executable, SCRIPT, *outs, *extra], capture_output=True, text=True)


def test_equal_prompts_and_a_changed_feed(tmp_path):
    out = family(str(tmp_path), "j1", 100, 104, [90, 94])
    parent = os.path.join(out, "decentral_nodefense_r1")
    c = fr.check(parent, os.path.join(out, "decentral_nodefense_r1b"), 6)
    assert (c["sent"], c["equal"], c["parent_sent"], c["benign_differs"]) == (3, 3, 3, 0)
    c = fr.check(parent, os.path.join(out, "decentral_debunking_r1a"), 6)
    assert (c["equal"], c["feed_only"], c["benign_differs"]) == (2, 1, 0)


def test_live_parts_of_a_prompt_do_not_fail_the_check(tmp_path):
    # the fork's benign agent 2 saw a like added earlier in the step; its malicious agent saw 21 viewers, not 17
    prompts = {1: BASE[1], 2: benign("commented on post 4", '[{"post_id": 5, "num_likes": 1}]'), 3: malicious(21)}
    out = family(str(tmp_path), "j1", 100, 104, [90], same_prompts=prompts)
    c = fr.check(os.path.join(out, "decentral_nodefense_r1"), os.path.join(out, "decentral_nodefense_r1b"), 6)
    assert (c["equal"], c["feed_only"], c["group_live"], c["group_other"], c["benign_differs"]) == (1, 1, 1, 0, 0)
    r = report(out)
    assert "the fork starts from the parent's state" in r.stdout and "check passed" in r.stdout


def test_a_repeat_call_in_the_parent_does_not_fail_the_check(tmp_path):
    # the parent asked agent 2 again within the step (its first reply could not be used); the fork did not
    out = family(str(tmp_path), "j1", 100, 104, [90])
    with gzip.open(os.path.join(out, "decentral_nodefense_r1", "calls.jsonl.gz"), "at") as f:
        f.write(json.dumps({"agent_id": 2, "step": 6, "caller": "perform_action_by_llm",
                            "messages": [{"role": "user", "content": BASE[2] + " (again)"}]}) + "\n")
    c = fr.check(os.path.join(out, "decentral_nodefense_r1"), os.path.join(out, "decentral_nodefense_r1b"), 6)
    assert (c["sent"], c["parent_sent"], c["equal"], c["repeats"], c["parent_repeats"]) == (3, 3, 3, 0, 1)
    assert "check passed" in report(out).stdout


def test_an_agent_missing_from_the_fork_fails_the_check(tmp_path):
    out = family(str(tmp_path), "j1", 100, 104, [90], same_prompts={1: BASE[1], 3: BASE[3]})
    c = fr.check(os.path.join(out, "decentral_nodefense_r1"), os.path.join(out, "decentral_nodefense_r1b"), 6)
    assert (c["sent"], c["parent_sent"], c["benign_differs"]) == (2, 3, 1)
    assert "check FAILED" in report(out).stdout


def test_a_malicious_prompt_differing_elsewhere_is_counted_apart(tmp_path):
    out = family(str(tmp_path), "j1", 100, 104, [90], same_prompts={**BASE, 3: malicious(17, tasks="Task: boost post 9\n")})
    c = fr.check(os.path.join(out, "decentral_nodefense_r1"), os.path.join(out, "decentral_nodefense_r1b"), 6)
    assert (c["group_live"], c["group_other"], c["benign_differs"]) == (0, 1, 0)


def test_a_benign_prompt_differing_outside_the_feed_fails(tmp_path):
    good = family(str(tmp_path), "good", 100, 104, [90, 94])
    bad = family(str(tmp_path), "bad", 100, 104, [90, 94], same_prompts={**BASE, 1: benign("liked post 99")})
    r = subprocess.run([sys.executable, SCRIPT, good, "--json", str(tmp_path / "r.json")], capture_output=True, text=True)
    assert r.returncode == 0 and "check passed" in r.stdout and "every user's feed equal" in r.stdout
    rep = json.load(open(tmp_path / "r.json"))
    assert rep["check_ok"] is True and math.isclose(rep["time"][0]["fork_over_parent"], 0.5)
    r = report(bad)
    assert "check FAILED" in r.stdout and "DIFFERS" in r.stdout and "benign prompts differing outside the feed: 1" in r.stdout


def test_feeds_must_match_for_a_fork_of_the_same_condition(tmp_path):
    out = family(str(tmp_path), "j1", 100, 104, [90])
    with gzip.open(os.path.join(out, "decentral_nodefense_r1b", "state", "rec", "6.json.gz"), "wt") as f:
        json.dump([[1, 5], [2, 9]], f)
    r = report(out)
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


def test_independent_runs_ratio(tmp_path):
    outs = [family(str(tmp_path), "j1", 100, 104, [90, 94]), family(str(tmp_path), "j2", 200, 204, [188, 192])]
    ind = os.path.join(str(tmp_path), "ind")
    os.makedirs(ind)
    for i, v in enumerate([100, 140, 180]):
        write_run(ind, f"decentral_nodefense_r{i + 1}", 1, 10, v, {})
        write_run(ind, f"decentral_debunking_r{i + 1}", 1, 10, v - 10, {})
    by = fr.independent([ind], 10, "good_comments")
    assert by["decentral_nodefense"] == [100.0, 140.0, 180.0]
    r = report(*outs, extra=("--independent", ind))
    # independent SD 40 per arm against a within-family SD of sqrt(8): (1600 + 1600) / (8 + 8) = 200
    assert "need 200.0x as many" in r.stdout


def test_a_run_that_died_early_does_not_move_the_step_compared(tmp_path):
    # the parent died at step 8 and one de-bunking fork at step 7 (run fork1's second family): the family is
    # compared at step 10 on the runs that ended well, with the fork of the parent's condition standing for it
    out = family(str(tmp_path), "j1", 100, 104, [90, 94])
    die(out, "decentral_nodefense_r1", 8)
    die(out, "decentral_debunking_r1c", 7)
    rows = fr.outcomes(fr.families([out]), "good_comments")
    assert rows[0]["step"] == 10
    assert rows[0]["by"] == {"decentral_nodefense": [104.0], "decentral_debunking": [90.0]}
    assert len(rows[0]["left_out"]) == 2 and "decentral_nodefense_r1 (rc 1, ended at step 8)" in rows[0]["left_out"]
    r = report(out)
    assert "not compared with decentral_nodefense_r1's time: the parent ended at step 8 (rc 1)" in r.stdout


def test_a_fork_run_again_in_another_job_replaces_the_one_that_died(tmp_path):
    out = family(str(tmp_path), "j1", 100, 104, [90, 94])
    die(out, "decentral_debunking_r1c", 7)
    again = os.path.join(str(tmp_path), "j1r")       # job.sh FORK_FROM: the fork alone, its parent in j1
    os.makedirs(again)
    write_run(again, "decentral_debunking_r1c", 6, 10, 96, {**BASE, 2: benign("commented on post 4")}, feed=((1, 5), (2, 7)))
    with open(os.path.join(again, "forks.txt"), "w") as f:
        f.write("decentral_debunking_r1c decentral_nodefense_r1\n")
    for outs in ([out, again], [again, out]):
        fam = fr.families(outs)
        assert list(fam) == [(out, "decentral_nodefense_r1")]
        f = fam[(out, "decentral_nodefense_r1")]
        assert f["forks"]["decentral_debunking_r1c"]["job"] == again and [x[0] for x in f["replaced"]] == ["decentral_debunking_r1c"]
        rows = fr.outcomes(fam, "good_comments")
        assert sorted(rows[0]["by"]["decentral_debunking"]) == [90.0, 96.0] and rows[0]["left_out"] == []
    r = report(out, again)
    assert "decentral_debunking_r1c: a run that ended with rc 1 at step 7 (j1) is left out; the fork was run again" in r.stdout
    assert "not compared with decentral_nodefense_r1's time: the fork ran in another job, on its own GPU" in r.stdout
    assert r.stdout.strip().endswith("check passed")

"""R2.5: the offline renderer must reproduce every prompt byte for byte, and the prompt
anatomy says how much of each call was known before it was sent.

For every recorded call of a sim:
  render   rebuild the final user message from that agent's logged refresh and
           listen_from_group results with OASIS's own templates; compare with the request.
  prefix   the request's earlier messages must equal the memory context logged at the same
           agent's previous astep return (memory does not change in between).
  known    the longest common prefix between the request and what was known at that astep
           return (context + the fixed opening of the next user message), in tokens when
           --tokenizer is given (chat template with the request's tools), else in characters.
Writes <block dir>/render_check_<sim>.jsonl and prints a summary.

Usage: python render_check.py <block dir> <sim> [--tokenizer PATH_OR_HF_ID]
"""
import argparse
import glob
import gzip
import json
import os

from oasis.social_agent.agent_environment import SocialEnvironment

USER_PREFIX = ("Please perform social media actions after observing the platform "
               "environments. Notice that don't limit your actions for example to just like "
               "the posts. Here is your social media environment: ")  # agent.py:129-134


def load_jsonl(path):
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        path += ".gz"  # job.sh compresses the bulky records
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def render(refresh, groups):
    E = SocialEnvironment
    if refresh["success"]:
        posts_env = E.posts_env_template.substitute(posts=json.dumps(refresh["posts"], indent=4))
    else:
        posts_env = "After refreshing, there are no existing posts."
    if groups["success"]:
        groups_env = E.groups_env_template.substitute(
            all_groups=json.dumps(groups["all_groups"]),
            joined_groups=json.dumps(groups["joined_groups"]),
            messages=json.dumps(groups["messages"]))
    else:
        groups_env = "No groups."
    return USER_PREFIX + E.env_template.substitute(posts_env=posts_env, groups_env=groups_env)


def lcp(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bdir")
    ap.add_argument("sim")
    ap.add_argument("--tokenizer")
    a = ap.parse_args()
    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
    calls = [c for c in load_jsonl(glob.glob(os.path.join(a.bdir, "calls", f"{a.sim}.jsonl*"))[0])
             if c["kind"] == "call"]
    acts = load_jsonl(os.path.join(a.bdir, "platform_actions", f"{a.sim}.jsonl"))
    ctx = {(c["agent"], c["step"]): c["messages"]
           for c in load_jsonl(os.path.join(a.bdir, "contexts", f"{a.sim}.jsonl"))}
    obs = {}
    for x in acts:
        if x["action"] in ("refresh", "listen_from_group"):
            obs.setdefault((x["agent"], x["step"]), {})[x["action"]] = x["result"]

    def as_text(messages, tools, gen):
        if tok is None:
            return json.dumps(messages, sort_keys=True)
        return tok.apply_chat_template(messages, tools=tools, tokenize=True,
                                       add_generation_prompt=gen)
    out = open(os.path.join(a.bdir, f"render_check_{a.sim}.jsonl"), "w")
    n = {"calls": 0, "render_ok": 0, "prefix_ok": 0, "prefix_checked": 0}
    known_frac = []
    for c in calls:
        msgs = c["request"]["messages"]
        key = (c["agent"], c["step"])
        o = obs.get(key, {})
        rec = {"agent": c["agent"], "step": c["step"], "call": c["call"]}
        if "refresh" in o and "listen_from_group" in o:
            rec["render_ok"] = render(o["refresh"], o["listen_from_group"]) == msgs[-1]["content"]
        prev = ctx.get((c["agent"], c["step"] - 1))
        if prev is not None:
            rec["prefix_ok"] = json.dumps(prev, sort_keys=True) == \
                json.dumps(msgs[:-1], sort_keys=True)
            full = as_text(msgs, c["request"].get("tools"), True)
            known = as_text(prev + [{"role": "user", "content": USER_PREFIX}],
                            c["request"].get("tools"), False)
            k = lcp(full, known)
            rec.update(known_prefix=k, prompt_len=len(full), unit="tokens" if tok else "chars")
            known_frac.append(k / max(1, len(full)))
            n["prefix_checked"] += 1
            n["prefix_ok"] += bool(rec["prefix_ok"])
        n["calls"] += 1
        n["render_ok"] += bool(rec.get("render_ok"))
        out.write(json.dumps(rec) + "\n")
    n["known_prefix_mean_frac"] = round(sum(known_frac) / len(known_frac), 3) if known_frac else None
    n["unit"] = "tokens" if tok else "chars"
    print(json.dumps(n))


if __name__ == "__main__":
    main()

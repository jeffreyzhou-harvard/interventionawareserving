"""Answer identity between w250 runs, computed on this machine from the call records on the Modal volume (the
volume CLI still works when the workspace cannot start functions). Same logic as vs_seq_w250 in scripts/modal_oasis.py.

  python -I local_vs_seq.py table <label> <volume dir with calls/>     download, reduce to a per-call table, delete
  python -I local_vs_seq.py compare <ref label>:<new label> ...        one or more pairs

Tables and the temporary download go under $CALLTABLES (default ./calltables). $MODAL names the modal CLI.
"""
import collections
import glob
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys

TABLES = os.environ.get("CALLTABLES") or os.path.join(os.getcwd(), "calltables")
MODAL = os.environ.get("MODAL") or "modal"


def jsonl(path):
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue


def answer(r):  # bench/oasis_steptime/fixtest_check.py
    ch = ((r.get("response") or {}).get("choices") or [{}])[0]
    m = ch.get("message") or {}
    tcs = [(t.get("id"), (t.get("function") or {}).get("name"), (t.get("function") or {}).get("arguments"))
           for t in m.get("tool_calls") or []]
    lp = [(t.get("token"), t.get("logprob"), [(x.get("token"), x.get("logprob")) for x in t.get("top_logprobs") or []])
          for t in ((ch.get("logprobs") or {}).get("content") or [])]
    return json.dumps([m.get("content"), tcs, ch.get("finish_reason"), lp])


def text_only(r):
    ch = ((r.get("response") or {}).get("choices") or [{}])[0]
    m = ch.get("message") or {}
    tcs = [((t.get("function") or {}).get("name"), (t.get("function") or {}).get("arguments"))
           for t in m.get("tool_calls") or []]
    return json.dumps([m.get("content"), tcs, ch.get("finish_reason")])


def table(label, vol_dir):
    dl = os.path.join(TABLES, "dl_calls", label)
    shutil.rmtree(dl, ignore_errors=True)
    os.makedirs(dl)
    subprocess.run([MODAL, "volume", "get", "--force", "iaserve-runs", vol_dir.rstrip("/") + "/calls", dl],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    d, n_files = {}, 0
    for f in glob.glob(os.path.join(dl, "**", "*.jsonl*"), recursive=True):
        n_files += 1
        for r in jsonl(f):
            if r.get("kind") != "call" or r.get("status") != 200 or r.get("arm") in ("warmup", "probe"):
                continue
            u = r.get("usage") or {}
            d["|".join(str(r[k]) for k in ("branch", "step", "agent", "call"))] = [
                hashlib.sha1(answer(r).encode()).hexdigest(), r.get("memo"), u.get("prompt_tokens") or 0,
                (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0, u.get("completion_tokens") or 0,
                hashlib.sha1(text_only(r).encode()).hexdigest()]
    os.makedirs(TABLES, exist_ok=True)
    json.dump(d, open(os.path.join(TABLES, label + ".json"), "w"))
    shutil.rmtree(dl, ignore_errors=True)
    print(f"{label}: {len(d)} calls from {n_files} files of {vol_dir}", flush=True)


def compare(pairs):
    for p in pairs:
        a, b = p.split(":")
        ref, new = (json.load(open(os.path.join(TABLES, x + ".json"))) for x in (a, b))
        common = [k for k in new if k in ref]
        same = sum(1 for k in common if new[k][0] == ref[k][0])
        same_text = sum(1 for k in common if new[k][5] == ref[k][5])
        diff = collections.Counter(int(k.split("|")[1]) for k in common if new[k][0] != ref[k][0])
        first = {}
        for k in common:
            if new[k][0] != ref[k][0]:
                br, st = k.split("|")[0], int(k.split("|")[1])
                first[br] = min(first.get(br, 99), st)
        srv = [v for v in new.values() if v[1] != "wait"]
        print(f"{b} against {a}: {same} of {len(common)} answers identical ({same_text} identical in text and tool "
              f"calls); {len(new) - len(common)} not in {a}, {sum(k not in new for k in ref)} of {a} missing; "
              f"differ by step {dict(sorted(diff.items()))}; first differing step per branch {dict(sorted(first.items()))}; "
              f"memo {dict(collections.Counter(str(v[1]) for v in new.values()))}; tokens {a} prompt "
              f"{sum(v[2] for v in ref.values())} cached {sum(v[3] for v in ref.values())} output "
              f"{sum(v[4] for v in ref.values())}; {b} (calls that reached the server) prompt {sum(v[2] for v in srv)} "
              f"cached {sum(v[3] for v in srv)} output {sum(v[4] for v in srv)}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table(sys.argv[2], sys.argv[3])
    else:
        compare(sys.argv[2:])

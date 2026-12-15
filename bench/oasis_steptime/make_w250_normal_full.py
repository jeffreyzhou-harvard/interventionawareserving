"""Normal-server (non-deterministic) copies of the two full w250 runs (Michelle, 2026-12-14: "run on the 4 A100s, and
run the 250 agent world"; "all you need to change is turning SGLang from deterministic to non-deterministic. The
branches can still use the same random seed").

Every speed-up measured so far on this workload ran with --enable-deterministic-inference. These plans are the
saved plans of the sequential baseline (job 63508559, full_s*.json) and the all-optimizations run (job 64557587,
fullsys_s*.json) with exactly one change: enable-deterministic-inference false, on the top-level server and on every
block's server. Branches, shards, snapshot, rng keys ("crn": the proxy still sends each call the same seed in
every branch), memo, dispatch, eviction/prefetch, triton, chunked prefill 4096, cuda-graph-max-bs and job settings
are unchanged.

Note: SGLang 0.5.10 applies the request seed only under --enable-deterministic-inference (sampling_batch_info.py;
README decision 4), so on a normal server the seed is sent but sampling uses the server's RNG. The proxy memo still
serves byte-identical calls once, so branches whose prompts match still get the same answer.

--seeded (2026-12-14, Michelle: "Can we make the same seed work on SGLang without deterministic mode?"): also turn
on the seeded-sampling hook (mw-seeded-sampling, sglang_hooks/sitecustomize.py) with --sampling-backend pytorch, so
the request seed picks the sample again on the normal server. Written as normal_seeded_*; use it once seed_test.py
shows the hook works on a GPU.

Usage: python make_w250_normal_full.py [--seeded] [--stub] -> plans/w250/normal[_seeded]_full_s<i>.json and
       normal[_seeded]_fullsys_s<i>.json (--stub: from full_stub_s*/fullsys_stub_s*, names with _stub)
"""
import argparse
import copy
import glob
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
W = os.path.join(HERE, "plans/w250")
NORMAL = {"enable-deterministic-inference": False}
SEEDED = {"mw-seeded-sampling": True, "sampling-backend": "pytorch"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stub", action="store_true")
    ap.add_argument("--seeded", action="store_true", help="add mw-seeded-sampling + sampling-backend pytorch")
    a = ap.parse_args()
    tag = "normal_seeded" if a.seeded else "normal"
    flags = {**NORMAL, **SEEDED} if a.seeded else NORMAL
    st = "_stub" if a.stub else ""
    for kind in ("full", "fullsys"):
        srcs = sorted(glob.glob(os.path.join(W, f"{kind}{st}_s[0-9]*.json")))
        assert srcs, f"no {kind}{st}_s*.json"
        for src in srcs:
            i = re.search(r"_s(\d+)\.json$", src)[1]
            p = copy.deepcopy(json.load(open(src)))
            p["name"] = p["name"].replace(f"w250_{kind}", f"w250_{tag}_{kind}", 1)
            p["_doc"] = __doc__.split("\n\nUsage")[0] + f"\n\nSource plan {os.path.basename(src)}:\n" + p.get("_doc", "")
            p["server"].update(NORMAL)  # the seeded flags go on the block server only
            for b in p["blocks"]:
                b["server"].update(flags)
            out = os.path.join(W, f"{tag}_{kind}{st}_s{i}.json")
            json.dump(p, open(out, "w"), indent=1)
            print(out, len(p["branches"]), "branches")


if __name__ == "__main__":
    main()

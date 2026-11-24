# Prompt-sensitivity edit test, job 63405557 (2026-11-24)

The job ran `prompt_sensitivity.py run` from branch `near-identical-reuse` on the lru iso arm of the w250 systems test (`w250_sys_a/lru`).

- **Partition and hardware:** gpu_test, 1 MIG 3g.20gb slice.
- **Runtime:** 73 min.
- **Workload:** 1,357 requests, none failed.
- **Model and server:** Qwen3-4B-Instruct-2507 on SGLang with deterministic inference and the radix cache off.
- **Sampling:** top-5 logprobs stored.

## Files

- `report.txt` and `report.json`: agreement of each edit with its unedited prompt.
- `plan.json`: the request plan.
- `pairs.txt`: the offline `pairs` step.
- `run.log`: progress log.

Not committed:
- the raw responses with logprobs (`results.jsonl.gz`, 12 MB);
- `sglang.log`;
- `pairs.json`.

They stay on Cannon at `/n/netscratch/hoffman_lab/Lab/michelleliu/ias/w250_sys_a/lru/prompt_sensitivity_63405557/` until they can be uploaded to Azure Blob. Netscratch is purged, so they will be lost if not archived first.

## Result

- The server is deterministic: the identity control matched every reply exactly.
- Reseed noise floor: 97% same action, 96% same action+target.
- Agreement on action+target falls 10–60 points below that floor under edits. Rumour and post edits do the most damage, so copying outputs across branches is not viable.
- History edits keep only 17–21% of the prompt as an exact shared prefix, yet 70–81% of decisions stay the same. Approximate KV reuse of those history segments could therefore save much more than exact reuse. It is untested.

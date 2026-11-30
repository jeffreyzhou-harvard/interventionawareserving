# Run branches concurrently, grouped by seed distance (2026-11-21)

Status: implemented and tested on CPU. **No GPU run yet.** The first run is the plan under
"How to run". Two checks so far:

- **Unit tests:** `tests/test_branch_grouping.py`, 15 tests.
- **End-to-end stub run on real OASIS ca8caa5:** `orchestrate.py --stub`, 12 agents, the
  `ring:k=4,p=0.1,seed=7` graph, near and far pairs. It confirmed:
  - the warm-up seeded 48 follow rows with matching counts, every branch DB inherited them, and
    every branch passed the snapshot spec check;
  - every arm ran, `analyze.py` gave same work 1.0 in all four group arms, and `crossover.py`
    compared each pair with its own two isolated branches;
  - `group_reuse.py`'s spread table showed the follow channel working: distance 1 diverged at the
    first LLM step in 17 of 17 agent-branches, distance 2 in 5 of 17 (the rest one step later).

  The stub has no prefix cache and answers with random likes and posts, so that run's reuse and
  wall numbers say nothing about the question.

## Question

In the local-intervention rumour workload, branch `b<k>` means agent *k* posts the rumour at
t\*. Suppose we run seeder branches concurrently, grouping branches whose seed agents are close
in the social graph. Does reuse across branches go up?

Why it might: two branches send the same prompt for an agent only until that agent sees
something either intervention touched (docs/branch_overlap.md). A post reaches its author's
followers first, then the followers of whoever reposts or quotes it. So seeds that are close
together touch the same agents first. Their union of touched agents is smaller, more agents
stay identical in both branches, and the prefix cache can serve more of one branch from the
other.

## What had to change first: the worlds had no follow graph

- `gen_profiles.py` writes a follow list per agent (uniform random, mean out-degree 7).
- OASIS ca8caa5's `generate_twitter_agent_graph`, which `world.build_env` calls, never reads that
  column. Only the older `generate_agents` inserted follow rows.
- So every run so far had an empty follow table. The rumour travelled only through the random
  recommender and comments, and "distance from the seed agent" was undefined. This is why the
  midterm found that "it barely matters which agent posts it".

The fix has two parts:

1. **`run_sim.py --follow-graph SPEC`.** It seeds follow rows, plus the follower and following
   counts agents see in their prompts, into a fresh world after sign-up
   (`world.seed_follows`). Branches inherit them through the snapshot's DB and refuse to run if
   their spec differs from the snapshot's. Specs are defined in `follow_graph.py`:
   - `none` (old behaviour);
   - `profile` (the CSV lists);
   - `ring:k=4,p=0.1,seed=7`: a directed Watts-Strogatz graph. Each agent follows its 4 nearest
     ring neighbours, and 10% of edges are rewired at random. This gives near and far seeds in
     a small world.
2. **`--follow-feed recent`** (default whenever a graph is given). OASIS fills the in-network
   part of a refresh with followees' posts ordered by likes alone. Likes are about 2% of
   actions, so nearly every post ties at 0, and SQLite then returns them in scan order, oldest
   first. A new rumour post would almost never reach followers through the follow edge.
   `recent` orders by time step, then likes, then post id. That is newest first, and it is a
   total order, so it is the same in every branch. It is patched into `Platform.refresh` at
   import, and the patch was checked against the ca8caa5 source (exactly one match, and the
   patched method compiles).

Both change the world, so a run with a graph compares only with itself, not with `evict2` or
`warmfork*`.

## Design

`follow_graph.py plan` picks seeds and groupings.

- **Seeds:** four tight pairs spread around the graph. Anchors come from a farthest-point
  traversal, and each anchor takes its nearest unused neighbour. Agent 0 is excluded because it
  posts the warm-up message.
- **Groupings:** two ways of splitting the same 8 seeder branches into pairs:
  - `near` minimises the summed seed distance inside groups;
  - `far` maximises it.

  The two differ only in who shares the server.

Default graph (30 agents):

| | seeds | groups | seed distance inside groups | audience overlap (Jaccard, 1 hop / 2 hops) |
|---|---|---|---|---|
| near | 1, 2, 10, 12, 17, 19, 22, 24 | (1,2) (10,12) (17,19) (22,24) | 1 each | 0.67-0.8 / 0.8+ |
| far | same | (1,12) (2,22) (10,19) (17,24) | 3-5 | 0 / ≤ 0.06 |

**Arms** (one server; `--arms` takes `branches=b1+b2` per arm now):
- `iso_int`: every branch including `ctrl`, one after another, cache flushed before each. This is
  the same-work reference and the "own cache only" baseline.
- `near0..3_int` and `far0..3_int`: one pair at a time, both branches concurrent, cache flushed
  before each pair.

`crossover.py` now compares a group arm with the isolated runs of its own branches only.

**Measurement** (`group_reuse.py`, run automatically after `analyze.py` on Modal):

1. **Spread.** Does the graph steer the rumour at all? For each seeder branch against `ctrl` in
   the isolated arm, find the step at which each agent's prompt first differs, grouped by the
   agent's exposure distance from the seed. If distance 1 does not diverge before distance 3,
   grouping by distance cannot help, and the run says so.
2. **Offline overlap** (no server effects), for every pair of seeder branches in the isolated
   arm, by seed distance and step:
   - the share of identical prompts;
   - the cross-branch gain: the shared prefix with the other branch's prompt for the same agent,
     beyond what the branch's own previous prompt already shares. This is measured in
     characters of the rendered messages.

   The gain is then summed over the pairs each grouping puts together.
3. **Online reuse** (what the server actually got), per grouping and step: cached prompt tokens
   in the group arms minus the same branches' cached tokens when run alone. The excess is reuse
   across branches. The report also gives walls (pair makespans summed, against the same
   branches' isolated spans) and same work. Same work must be 1.0, or the comparison is void.

## Predictions, written before any run

- **Spread is monotone but blurred.** The seed's followers diverge at the first LLM step.
  Distance 2 follows a step later, through quotes and reposts. The random recommender (3 of 6
  feed slots) and comments carry the rumour to a few agents at any distance from the first step
  on. As in `rumour1`, every agent has diverged within about 4 steps.
- **Offline: near pairs share more, only in the first 2-3 steps.**
  - Identical prompts at the first step: about 0.8 (near) against 0.7 (far). One step later:
    about 0.45 against 0.3. Both are near 0 from the fourth step.
  - The cross-branch gain is concentrated in the same steps. The pre-fork history is shared by
    every pair whatever the distance, and from about the third step the branch's own cache
    already holds it.
- **Online: near beats far on cross-branch tokens by 10-25%, and on wall by 1-3%.**
  - The first post-fork step's reuse comes mostly from the shared snapshot history, so it is
    large for every pair.
  - Grouping changes only the post-fork part of steps 2-3.
  - As in `warmfork*`, concurrency itself costs more than it saves once two branches outgrow the
    KV pool. That is why the plan stops at 4 LLM steps.

If the spread table shows no distance effect, the answer is no, and the reason is the platform:
the random recommender, not the graph, decides who sees the post. The next lever would then be
a smaller random share of the feed, which is a world change and so a separate experiment.

## How to run

```bash
python bench/oasis_steptime/follow_graph.py plan --graph "ring:k=4,p=0.1,seed=7"   # prints --branches and --arms
modal run scripts/modal_oasis.py --smoke
modal run --detach scripts/modal_oasis.py --run-id group1 --profiles-from evict2 --no-output-cache \
  --steps 4 --follow-graph "ring:k=4,p=0.1,seed=7" \
  --branches ctrl,b1,b2,b10,b12,b17,b19,b22,b24 \
  --blocks "hic:schedule-policy=lpm,enable-hierarchical-cache,hicache-ratio=1.5,hicache-write-policy=write_through" \
  --arms "iso_int=sequential;flush=each|near0_int=concurrent;flush=before;branches=b1+b2|near1_int=concurrent;flush=before;branches=b10+b12|near2_int=concurrent;flush=before;branches=b17+b19|near3_int=concurrent;flush=before;branches=b22+b24|far0_int=concurrent;flush=before;branches=b1+b12|far1_int=concurrent;flush=before;branches=b2+b22|far2_int=concurrent;flush=before;branches=b10+b19|far3_int=concurrent;flush=before;branches=b17+b24"
python bench/oasis_steptime/group_reuse.py runs/modal/group1/pilot      # also runs on Modal
python bench/oasis_steptime/crossover.py runs/modal/group1/pilot
```

Set `IASERVE_OASIS_MEM_GB="128,176"` for the hierarchical-cache block, as in `warmfork_hic`.

- **Why 4 LLM steps instead of 8:** all cross-branch overlap is gone by the fourth step after the
  fork (docs/branch_overlap.md), and the late steps are 69% of a branch's wall.
- **Estimated run time:** 9 isolated branches plus 8 concurrent pairs at about 30% of an 8-step
  wall is roughly 50-60 minutes on an A100-80GB, plus start-up.
- **Bigger groups:** `--size 4` (with `--groups 2`) gives near and far groups of four. That is a
  stronger contrast, but four branches overflow the device pool sooner.

## Limits

- One graph, one seed set, no repeats. If the gap between near and far is within a few percent,
  repeat the run, or rerun with `--seeds` shuffled, before believing it.
- The rumour text is the same in every branch, but the author differs. An agent who sees the
  rumour in both branches still gets different prompts, so overlap needs agents that saw it in
  neither.
- The collusion workload (MAC, on vLLM) has no follow graph in this harness. The same
  grouping would key on its own network.

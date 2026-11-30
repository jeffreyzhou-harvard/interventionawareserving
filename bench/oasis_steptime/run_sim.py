"""One OASIS process of a pilot arm, instrumented by instrument.py.

Modes
  warmup  fresh world: step 0 is a seed post by agent 0 (manual, no model call), then
          --steps LLM steps; then a snapshot at t* into --snapshot (cross-branch X1.1).
  branch  restore --snapshot, then the intervention step (agent --seed-agent posts a seed
          message; --seed-agent -1 is the no-intervention replicate, which still takes the
          step so step indices stay aligned), then --steps LLM steps.
  stock   fresh world, seed post by --seed-agent, then --steps LLM steps (speculation run).
The manual post's text is --seed-text (branch and stock) or --warmup-text (warmup); both
default to "Breaking: rumour seeded by agent <k>", the placeholder of every run before
2026-11-06. A rumour-spread check (rumour_check.py) wants a believable seed post and a
neutral warm-up post, so the control world holds no rumour before the fork.
--follow-graph seeds follow rows into a fresh world (warmup, stock) after sign-up; branches
inherit them through the snapshot's DB and only check that the spec matches
(follow_graph.py; before 2026-11-21 no world had follows). --follow-feed recent makes the
in-network part of the feed newest-first (world.set_follow_feed); it must be the same in the
warm-up and every branch, so pass it to every mode.
Every LLM step: all agents act, or with --activation P < 1 each agent independently with
probability P (seeded activation, 2026-11-22). The draw is keyed on (--world-seed, step) only, so
the warm-up and every branch of a world share one schedule, known in advance: branches stay
comparable, and the prefetch hints carry the rest of the run's schedule (horizon) for the
server's schedule-aware eviction. Active agents act in agent-id order. The sim id, arm, repeat, branch, agent, step and call
index go to the proxy as X-MW-* headers on each request.

Usage (see orchestrate.py for real arms):
  python run_sim.py --mode stock --profiles P.csv --n-agents 111 --url http://127.0.0.1:30010 \
      --model M --sim s0 --branch b0 --steps 8 --out DIR
"""
import argparse
import asyncio
import json
import os
import random
import re
import shutil
import time

os.makedirs("log", exist_ok=True)  # OASIS writes ./log/*.log at import

from camel.models import ModelFactory  # noqa: E402
from camel.types import ModelPlatformType  # noqa: E402

from oasis import ActionType, LLMAction, ManualAction  # noqa: E402

import follow_graph  # noqa: E402
import instrument  # noqa: E402
import world  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["warmup", "branch", "stock", "continue"], required=True)
    p.add_argument("--checkpoint-dir",
                   help="after every step, a resumable checkpoint of the sim in DIR/s<step> "
                        "(world.snapshot plus the sim's identity and stable-id state) and "
                        "DIR/latest.json; --mode continue --snapshot DIR/s<t> resumes at t + 1")
    p.add_argument("--profiles", required=True)
    p.add_argument("--n-agents", type=int, default=111)
    p.add_argument("--url", required=True, help="proxy base URL, without /v1")
    p.add_argument("--model", required=True)
    p.add_argument("--sim", required=True)
    p.add_argument("--arm", default="none")
    p.add_argument("--repeat", type=int, default=0)
    p.add_argument("--branch", default="b0")
    p.add_argument("--seed-agent", type=int, default=0)
    p.add_argument("--seed-text", help="the intervention post (branch and stock modes); "
                   "default 'Breaking: rumour seeded by agent <k>'. A JSON list of strings "
                   "posts each, in order, all at the intervention step")
    p.add_argument("--warmup-text", help="the fresh world's step-0 post by agent 0 (warmup "
                   "mode); same default; '' = no post")
    p.add_argument("--snapshot")
    p.add_argument("--follow-graph", default="none",
                   help="follow rows seeded into a fresh world after sign-up: none, profile, "
                        "ring:k=4,p=0.1,seed=7 (follow_graph.py); branch mode checks the snapshot's")
    p.add_argument("--follow-feed", choices=["likes", "recent"], default="likes",
                   help="order of followees' posts in a refresh (world.set_follow_feed)")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--activation", type=float, default=1.0,
                   help="probability that an agent acts in an LLM step (seeded by --world-seed and "
                        "the step, the same in every branch); 1 = every agent every step")
    p.add_argument("--core-agents", type=int, default=0,
                   help="agents 0..C-1 are core users and act with --core-activation instead")
    p.add_argument("--core-activation", type=float, default=0.1)
    p.add_argument("--action-set", choices=sorted(world.ACTION_SETS), default="default")
    p.add_argument("--feed", choices=sorted(world.FEEDS), default="default",
                   help="feed sizes (world.FEEDS); oasis-1m = OASIS's 1M-agent script")
    p.add_argument("--world-seed", type=int, default=7)
    p.add_argument("--apply-order", choices=["stock", "fixed"], default="stock")
    p.add_argument("--channel", choices=["poll", "event"],
                   help="platform reply wake-up (default: event with fixed order, else poll)")
    p.add_argument("--rng", choices=["global", "keyed"], default="global")
    p.add_argument("--rng-key", help="branch part of the RNG key (default: --branch)")
    p.add_argument("--stable-ids", action="store_true",
                   help="branch mode: after the fork, ids of rows agents see come from per-agent "
                        "blocks, so they match across branches (see StableIds)")
    p.add_argument("--stable-sample", action="store_true",
                   help="keyed RNG: insertion-stable sampling (lowest keyed hash wins)")
    p.add_argument("--log-rng", action="store_true")
    p.add_argument("--db-snapshots", action="store_true")
    p.add_argument("--log-contexts", action="store_true")
    p.add_argument("--preprefill", choices=["off", "alt"], default="off")
    p.add_argument("--prefetch-hints", action="store_true",
                   help="at the start of each step, send the next LLM step's agent order to the "
                        "server's KV prefetcher (POST /mw/schedule; docs/kv_host_prefetch.md)")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--timeout", type=float, default=3600.0)
    p.add_argument("--start-gate", help="dir: write <sim>.ready once built, then wait for go")
    p.add_argument("--step-gate", help="dir: before each LLM step s write <sim>.at.<s> and wait for <sim>.go.<s> "
                   "(the adaptive scheduler releases branches step by step and parks the rest); after the last "
                   "step write <sim>.at.<last+1>")
    p.add_argument("--local-dir",
                   help="node-local dir for the sim DB and DB snapshots, copied to --out at the end")
    p.add_argument("--out", required=True)
    return p.parse_args()


def preprefill_steps(llm_steps, a):
    """R4.4: of each consecutive pair of LLM steps, one (chosen by a keyed coin) gets its
    prompts' known prefixes pre-filled during the previous step's tail. Only steps whose
    previous step was an LLM step qualify (the prefix comes from that step's astep)."""
    eligible = [s for s in llm_steps if s - 1 in llm_steps]
    rng = random.Random(instrument.key_int(a.world_seed, "preprefill", a.branch))
    return sorted(rng.choice(eligible[i:i + 2]) for i in range(0, len(eligible), 2))


def active_agents(order, step, p, world_seed, core=0, p_core=0.1):
    """The agents (from order, in order) that act at LLM step `step`. Keyed on the world seed
    and the step only, never the branch, so every branch of a world shares the schedule.
    Agents with id < core act with probability p_core, the rest with p (the OASIS paper's
    misinformation run: 0.1 for core users, 0.01 for regular users)."""
    if p >= 1 and core <= 0:
        return list(order)
    rng = random.Random(instrument.key_int(world_seed, "activation", step))
    return [ag for ag in order if rng.random() < (p_core if ag < core else p)]


# the AUTOINCREMENT tables whose ids reach agents (feeds and tool results), with primary keys
ID_TABLES = {"post": "post_id", "comment": "comment_id", "like": "like_id",
             "dislike": "dislike_id", "follow": "follow_id", "mute": "mute_id",
             "comment_like": "comment_like_id", "comment_dislike": "comment_dislike_id",
             "report": "report_id"}
ID_BLOCK = 1000  # ids per (table, owner) after the fork
INSERT_RE = re.compile(r"\s*INSERT INTO '?(\w+)'?\s*\(")


class StableIds:
    """Stable ids across branches. OASIS ids come from global AUTOINCREMENT counters, and
    agents see them: post and comment ids in feeds, and like_id, follow_id, ... in tool
    results kept in memory. With global counters, the intervention post shifts every later
    post id by one, and one action that differs between branches shifts the ids of every
    later action of that kind, by any agent, so prompts differ for reasons that are not
    the intervention's effect. After the fork, each row instead gets an explicit id from a
    block owned by whoever inserted it: block 0 for the fork step (the intervention),
    block 1 + i for agent i. An agent's ids then depend only on its own actions."""

    def __init__(self, platform, tele, fork_step):
        self.tele, self.fork = tele, fork_step
        cur = platform.db.cursor()
        self.base = {t: (cur.execute("SELECT seq FROM sqlite_sequence WHERE name = ?",
                                     (t,)).fetchone() or [0])[0] + 1 for t in ID_TABLES}
        self.used = {}
        pu = platform.pl_utils
        execute = pu._execute_db_command

        def with_ids(command, args=(), commit=False):
            m = INSERT_RE.match(command)
            if m and m.group(1) in ID_TABLES:
                command, args = self.rewrite(m, command, args)
            return execute(command, args, commit)
        pu._execute_db_command = with_ids

    def rewrite(self, m, command, args):
        t = m.group(1)
        if self.tele.step == self.fork:
            owner = 0
        else:
            act = self.tele.inflight_action
            if act is None:
                raise RuntimeError(f"insert into {t} outside an agent action")
            owner = 1 + int(act["agent"])
        n = self.used.get((t, owner), 0)
        if n >= ID_BLOCK:
            raise RuntimeError(f"{t} ids of owner {owner} exceed ID_BLOCK={ID_BLOCK}")
        self.used[(t, owner)] = n + 1
        i = m.end()
        command = command[:i] + f"{ID_TABLES[t]}, " + command[i:]
        command = command.replace("VALUES (", "VALUES (?, ", 1)
        return command, (self.base[t] + owner * ID_BLOCK + n, *args)

    def meta(self):
        return {"block": ID_BLOCK, "base": self.base, "fork_step": self.fork,
                "rows": {f"{t}/{o}": n for (t, o), n in sorted(self.used.items())}}

    def state(self):
        return {"base": dict(self.base), "fork": self.fork,
                "used": [[t, o, n] for (t, o), n in sorted(self.used.items())]}

    def load(self, st):
        """Resume (--mode continue): the fork's id bases and each owner's counts. The DB's
        sqlite_sequence has moved past the explicit ids, so bases must not be re-read."""
        self.base, self.fork = dict(st["base"]), st["fork"]
        self.used = {(t, o): n for t, o, n in st["used"]}


def trim_records(out, sim, last_step):
    """Resume: drop this sim's records of steps after last_step (a step cut off by a kill is
    run again). In place, so a proxy holding the file open in append mode keeps writing to it."""
    dropped = 0
    for kind in sorted(os.listdir(out)):
        path = os.path.join(out, kind, f"{sim}.jsonl")
        if not os.path.isfile(path):
            continue
        with open(path, "r+") as f:
            keep = []
            for line in f:
                try:
                    st = json.loads(line).get("step")
                except ValueError:
                    st = None
                if isinstance(st, int) and st > last_step:
                    dropped += 1
                else:
                    keep.append(line)
            f.seek(0)
            f.writelines(keep)
            f.truncate()
    return dropped


def checkpoint(env, root, step, extra):
    """A resumable snapshot after `step`, written to a temporary dir and renamed into place, so
    a kill never leaves a half-written checkpoint as the latest one."""
    final = os.path.join(root, f"s{step}")
    tmp = final + f".tmp{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    t = time.monotonic()
    world.snapshot(env, tmp, extra={**extra, "next_step": step + 1, "checkpoint_step": step})
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)
    with open(os.path.join(root, "latest.json.tmp"), "w") as f:
        json.dump({"step": step, "path": final, "wall": time.time()}, f)
    os.replace(os.path.join(root, "latest.json.tmp"), os.path.join(root, "latest.json"))
    return round(time.monotonic() - t, 2)


def mark(gate, name, **extra):
    """Atomic marker file (rename), so a poller never sees a half-written one."""
    tmp = os.path.join(gate, f".{name}.tmp")
    with open(tmp, "w") as f:
        f.write(json.dumps({"m": time.monotonic(), "wall": time.time(), **extra}))
    os.replace(tmp, os.path.join(gate, name))


async def step_gate(gate, sim, step, n_calls=None):
    """Park at the boundary before `step` until the scheduler releases this sim for it. The marker carries the
    number of LLM calls this sim will make in `step` (one per active agent), which the orchestrator passes to the
    proxy so agent dispatch can release the step's calls once all of them are in."""
    t = time.monotonic()
    mark(gate, f"{sim}.at.{step}", n_calls=n_calls)
    go = os.path.join(gate, f"{sim}.go.{step}")
    while not os.path.exists(go):
        await asyncio.sleep(0.02)
    return {"m_at": round(t, 4), "wait_s": round(time.monotonic() - t, 4)}


async def main(a):
    os.makedirs(a.out, exist_ok=True)
    if a.stable_sample and a.rng != "keyed":
        raise SystemExit("--stable-sample needs --rng keyed")
    profiles = os.path.join(a.out, f"profiles_{a.n_agents}.csv")
    profile_hash = world.subset_profiles(a.profiles, a.n_agents, profiles)
    ids = {"sim": a.sim, "arm": a.arm, "repeat": a.repeat, "branch": a.branch}
    seed_k = 0 if a.mode == "warmup" else a.seed_agent
    seed_text = a.warmup_text if a.mode == "warmup" else a.seed_text
    if seed_text is None:
        seed_text = f"Breaking: rumour seeded by agent {seed_k}"
    if a.mode == "warmup" and seed_text == "":
        seed_k = -1  # a warm-up without a post (the fork is the start of the run)
    seed_posts = json.loads(seed_text) if seed_text.lstrip().startswith("[") else [seed_text]
    world.configure(a.action_set, a.feed)

    follow_graph.parse_spec(a.follow_graph)  # a bad spec fails before the world is built
    if a.mode in ("branch", "continue"):
        with open(os.path.join(a.snapshot, "snapshot.json")) as f:
            snap_meta = json.load(f)
        first = snap_meta["next_step"]
        if a.mode == "continue":
            for k, mine in (("sim", a.sim), ("branch", a.branch), ("world_seed", a.world_seed),
                            ("rng_key", a.rng_key or a.branch)):
                if k in snap_meta and snap_meta[k] != mine:
                    raise SystemExit(f"continue: {k} {mine!r} but the checkpoint is {snap_meta[k]!r}")
        # the graph lives in the snapshot's DB; a branch run with other settings would be a
        # different world than the plan says
        for k, mine in (("follow_graph", a.follow_graph), ("follow_feed", a.follow_feed),
                        ("activation", a.activation), ("core_agents", a.core_agents),
                        ("core_activation", a.core_activation), ("action_set", a.action_set),
                        ("feed", a.feed)):
            theirs = snap_meta.get(k, {"follow_graph": "none", "follow_feed": "likes",
                                       "activation": 1.0, "core_agents": 0,
                                       "core_activation": 0.1, "action_set": "default",
                                       "feed": "default"}[k])
            if theirs != mine:
                raise SystemExit(f"--{k.replace('_', '-')} {mine!r} but the snapshot was made with {theirs!r}")
    else:
        snap_meta, first = None, 0
    world.set_follow_feed(a.follow_feed)
    # step `first` is manual (seed post or intervention); the LLM steps follow it. A continued
    # sim has no manual step: it resumes with LLM step `first`.
    if a.mode == "continue":
        llm_steps = list(range(first, first + a.steps))
        trimmed = trim_records(a.out, a.sim, first - 1)
    else:
        llm_steps = list(range(first + 1, first + 1 + a.steps))
        trimmed = 0
    pre = preprefill_steps(llm_steps, a) if a.preprefill == "alt" else []
    tele = instrument.Telemetry(
        a.out, ids, apply_order=a.apply_order, rng_mode=a.rng, rng_key=a.rng_key,
        world_seed=a.world_seed, log_rng=a.log_rng, db_snapshots=a.db_snapshots,
        log_contexts=a.log_contexts or a.preprefill != "off", preprefill_steps=pre,
        proxy_base=a.url, db_root=a.local_dir,
        channel=a.channel or ("event" if a.apply_order == "fixed" else "poll"),
        stable_sample=a.stable_sample)
    model = ModelFactory.create(
        model_platform=ModelPlatformType.OPENAI_COMPATIBLE_MODEL, model_type=a.model,
        url=a.url + "/v1", api_key=a.sim, model_config_dict={"temperature": a.temperature},
        timeout=a.timeout, max_retries=0)  # X0.2: no silent retries
    model._async_client = tele.model_client(a.url + "/v1", a.sim, a.timeout)

    # OASIS commits to sqlite on every platform action; on Cannon's NFS home each commit took
    # 0.1-0.3 s (w30 timing pilot, job 56900853: about 12 s of platform time per 30-agent step),
    # so the sim DB lives on node-local disk and is copied to --out after the last step
    db_dir = os.path.join(a.local_dir or a.out, "db")
    os.makedirs(db_dir, exist_ok=True)
    db = os.path.join(db_dir, f"{a.sim}.db")
    if os.path.exists(db):
        os.remove(db)
    if a.mode in ("branch", "continue"):
        env, _ = await world.restore(profiles, a.snapshot, db, model)
    else:
        random.seed(a.world_seed)
        env = await world.build_env(profiles, db, model)
    tele.attach_platform(env.platform)
    tele.attach_agents(env)
    if a.mode in ("branch", "continue"):
        env.platform_task = asyncio.create_task(env.platform.running())
    else:
        await env.reset()
    follows = None
    if a.mode not in ("branch", "continue") and a.follow_graph != "none":
        edges = follow_graph.build(a.follow_graph, a.n_agents, profiles)
        follows = {"spec": a.follow_graph, "edges": world.seed_follows(env.platform, edges),
                   "sha": follow_graph.sha(edges), "list": edges}

    meta = {**ids, "mode": a.mode, "n_agents": a.n_agents, "profile_sha": profile_hash,
            "world_seed": a.world_seed, "rng_key": tele.rng_key, "seed_agent": a.seed_agent,
            "seed_text": seed_posts if seed_k >= 0 else None,
            "snapshot": a.snapshot, "snapshot_meta": snap_meta, "first_step": first,
            "llm_semaphore": getattr(env, "mw_semaphore", None),
            "llm_steps": llm_steps, "preprefill_steps": pre, "apply_order": a.apply_order,
            "prefetch_hints": a.prefetch_hints, "activation": a.activation,
            "core_agents": a.core_agents, "core_activation": a.core_activation,
            "action_set": a.action_set, "feed": a.feed,
            "follow_graph": a.follow_graph, "follow_feed": a.follow_feed, "follows": follows,
            "rng": a.rng, "stable_sample": a.stable_sample, "channel": tele.channel_mode, "log_rng": a.log_rng, "db_snapshots": a.db_snapshots,
            "temperature": a.temperature, "timeout_s": a.timeout, "max_retries": 0,
            "platform": world.PLATFORM_PARAMS, "oasis_patches": world.OASIS_PATCHES, "actions": [x.value for x in world.ACTIONS],
            "oasis_db_path": os.environ.get("OASIS_DB_PATH"),
            "recsys_globals": "unused (RANDOM recsys)", "pid": os.getpid(),
            "wall_start": time.time()}
    os.makedirs(os.path.join(a.out, "sim_meta"), exist_ok=True)
    meta_path = os.path.join(a.out, "sim_meta", f"{a.sim}.json")
    seg = {"mode": a.mode, "from_step": llm_steps[0] if a.mode == "continue" else first,
           "to_step": llm_steps[-1] if llm_steps else first, "snapshot": a.snapshot,
           "trimmed_records": trimmed, "wall_start": meta["wall_start"], "pid": os.getpid(),
           "slurm_job": os.environ.get("SLURM_JOB_ID")}
    if a.mode == "continue":
        # one sim, several processes: keep the first segment's identity (fork step, seed posts)
        # and extend its LLM steps; analyses read one sim
        if not os.path.exists(meta_path):
            raise SystemExit(f"continue: no {meta_path} (the sim's earlier segments are elsewhere)")
        with open(meta_path) as f:
            meta0 = json.load(f)
        meta = {**meta0, "llm_steps": [x for x in meta0["llm_steps"] if x < llm_steps[0]] + llm_steps,
                "segments": meta0.get("segments", []) + [seg]}
    else:
        meta["segments"] = [seg]
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=1)

    if a.start_gate:
        # concurrent arms: every client builds its world first and all start step `first`
        # together, so client start-up skew stays out of the concurrent wall
        open(os.path.join(a.start_gate, f"{a.sim}.ready"), "w").close()
        go = os.path.join(a.start_gate, "go")
        while not os.path.exists(go):
            await asyncio.sleep(0.02)
        meta["m_gate_open"] = time.monotonic()
        with open(os.path.join(a.out, "sim_meta", f"{a.sim}.json"), "w") as f:
            json.dump(meta, f, indent=1)
    stable = (StableIds(env.platform, tele, first)
              if a.stable_ids and a.mode in ("branch", "continue") else None)
    if stable and a.mode == "continue":
        if "stable_ids_state" not in snap_meta:
            raise SystemExit("continue with --stable-ids: the checkpoint has no stable-id state")
        stable.load(snap_meta["stable_ids_state"])
    lag = asyncio.create_task(tele.loop_lag())
    agents = [ag for _, ag in env.agent_graph.get_agents()]
    order = [ag.social_agent_id for ag in agents]
    by_id = {ag.social_agent_id: ag for ag in agents}
    sched = {s: active_agents(order, s, a.activation, a.world_seed, a.core_agents,
                              a.core_activation) for s in llm_steps}
    meta["active"] = {**meta.get("active", {}), **{str(s): len(v) for s, v in sched.items()}}
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=1)
    ck_extra = {"sim": a.sim, "branch": a.branch, "world_seed": a.world_seed,
                "rng_key": a.rng_key or a.branch, "n_agents": a.n_agents, "profile_sha": profile_hash,
                "apply_order": a.apply_order, "rng": a.rng, "seed_agent": a.seed_agent,
                "follow_graph": a.follow_graph, "follow_feed": a.follow_feed,
                "activation": a.activation, "core_agents": a.core_agents,
                "core_activation": a.core_activation, "action_set": a.action_set, "feed": a.feed,
                "warmup_sim": (snap_meta or {}).get("warmup_sim", a.sim if a.mode == "warmup" else None)}
    key_sim = (snap_meta or {}).get("warmup_sim") if a.mode == "branch" else None
    manual = a.mode != "continue"
    gate_log = []
    for step in ([first] if manual else []) + llm_steps:
        nxt = step + 1
        if a.prefetch_hints and nxt in llm_steps:
            # the schedule is known ahead (every agent, or the seeded active set, in agent order).
            # Sent before this step's calls, so the server can bring each agent's prefix back as
            # soon as its call for this step is done (the step's tail and the gap after it).
            # With seeded activation the rest of the run goes along as the horizon (eviction only).
            horizon = ({s: sched[s] for s in llm_steps if s > nxt}
                       if a.activation < 1 or a.core_agents > 0 else None)
            tele.send_prefetch_hint(nxt, sched[nxt], key_sim if step == first and manual else None,
                                    horizon)
        if a.step_gate and not (step == first and manual):
            gate_wait = await step_gate(a.step_gate, a.sim, step, len(sched[step]))
            gate_log.append({"step": step, **gate_wait})
        if step == first and manual:
            actions = {} if seed_k < 0 else {env.agent_graph.get_agent(seed_k): [ManualAction(
                action_type=ActionType.CREATE_POST, action_args={"content": t})
                for t in seed_posts]}
            tele.begin_step(step, [])
        else:
            actions = {by_id[i]: LLMAction() for i in sched[step]}
            tele.begin_step(step, list(sched[step]))
        await env.step(actions)
        r = tele.end_step()
        ck_s = None
        if a.checkpoint_dir:
            ck_s = checkpoint(env, a.checkpoint_dir, step, {
                **ck_extra, "stable_ids_state": stable.state() if stable else None})
        print(json.dumps({"sim": a.sim, "step": step, "step_s": round(r["m_end"] - r["m_start"], 2),
                          "checkpoint_s": ck_s}), flush=True)
    if a.step_gate:
        mark(a.step_gate, f"{a.sim}.at.{llm_steps[-1] + 1}")
        meta["step_gate"] = gate_log
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=1)
    await tele.drain()
    lag.cancel()
    if stable:
        meta["stable_ids"] = stable.meta()
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=1)
    if a.mode == "warmup":
        world.snapshot(env, a.snapshot, extra={
            "next_step": first + 1 + a.steps, "world_seed": a.world_seed, "n_agents": a.n_agents,
            "profile_sha": profile_hash, "apply_order": a.apply_order, "rng": a.rng,
            "warmup_sim": a.sim, "follow_graph": a.follow_graph, "follow_feed": a.follow_feed,
            "activation": a.activation, "core_agents": a.core_agents,
            "core_activation": a.core_activation, "action_set": a.action_set, "feed": a.feed,
            "follow_graph_sha": follows["sha"] if follows else None})
    await env.close()
    tele.close()
    if a.local_dir:  # outside every timing: after the last step and the snapshot
        os.makedirs(os.path.join(a.out, "db"), exist_ok=True)
        shutil.copy(db, os.path.join(a.out, "db", f"{a.sim}.db"))
        snaps = os.path.join(a.local_dir, "db_snaps", a.sim)
        if os.path.isdir(snaps):
            shutil.copytree(snaps, os.path.join(a.out, "db_snaps", a.sim), dirs_exist_ok=True)


if __name__ == "__main__":
    asyncio.run(main(parse_args()))

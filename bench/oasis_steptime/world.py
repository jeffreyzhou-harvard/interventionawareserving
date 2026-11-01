"""OASIS world construction and the fork layer (snapshot at a step boundary, restore into a
branch), ported from spikes/oasis_fork/fork_spike.py (exact restore verified there).

A snapshot holds the SQLite DB, every agent's raw memory records, the Twitter clock, the
global RNG state and the recsys module globals. Restoring builds a fresh env over a copy
of the DB, re-attaches agents without signing them up again, and rewrites their memories.
"""
import copy
import csv
import hashlib
import inspect
import json
import os
import pickle
import random
import shutil
import sqlite3
import textwrap

from camel.memories import MemoryRecord

import oasis
from oasis import ActionType, Platform, generate_twitter_agent_graph
from oasis.social_agent.agents_generator import connect_platform_channel
from oasis.social_platform import recsys
from oasis.social_platform.channel import Channel
from oasis.social_platform.platform_utils import PlatformUtils
from oasis.social_platform.typing import RecsysType

RECSYS_GLOBALS = ["user_previous_post_all", "user_previous_post", "user_profiles", "t_items",
                  "u_items", "date_score"]
# R5.3: the interactions that can change other agents' feeds (like, repost, quote, comment,
# follow), on top of OASIS's default Twitter set.
ACTIONS = [ActionType.CREATE_POST, ActionType.LIKE_POST, ActionType.REPOST, ActionType.FOLLOW,
           ActionType.DO_NOTHING, ActionType.QUOTE_POST, ActionType.CREATE_COMMENT]
PLATFORM_PARAMS = {"recsys_type": "random", "refresh_rec_post_count": 3, "max_rec_post_len": 3,
                   "following_post_count": 3}


def _patch_quote_reports():
    """OASIS ca8caa5 bug: PlatformUtils._add_comments_to_posts sets num_reports only for common
    posts and reposts, so a feed holding a quote post raises UnboundLocalError (the whole
    refresh fails; 59 of 120 refreshes in smoke job 56941866, 13-22 of 60 per sim in timing
    pilot 56915450), or, after another post in the same feed, shows that post's count. Fix:
    read num_reports for every post first; reposts and common posts still overwrite it as
    before. Patched in the source at import, so a changed OASIS fails here, not mid-run."""
    f = PlatformUtils._add_comments_to_posts
    src = textwrap.dedent(inspect.getsource(f))
    old = """        if post_type_result is None:
            continue
"""
    new = old + """        self.db_cursor.execute("SELECT num_reports FROM post WHERE post_id = ?", (post_id, ))
        num_reports = self.db_cursor.fetchone()[0]
"""
    if src.count(old) != 1:
        raise RuntimeError("OASIS _add_comments_to_posts changed; check the quote-post patch")
    ns = {}
    exec(compile(src.replace(old, new), inspect.getsourcefile(f), "exec"), f.__globals__, ns)
    PlatformUtils._add_comments_to_posts = ns[f.__name__]


_patch_quote_reports()
OASIS_PATCHES = ["quote_post_num_reports"]  # recorded in each sim's meta


def subset_profiles(src, n, dst):
    """First n profiles of src (their follow lists may name later agents, as in the spike).
    Parsed as CSV: profile fields span several lines, so taking the first n + 1 lines keeps
    fewer than n agents (why the spike made 28 calls per step for "30" agents)."""
    with open(src, newline="") as f:
        rows = list(csv.reader(f))
    if len(rows) - 1 < n:
        raise ValueError(f"{src} has {len(rows) - 1} profiles, fewer than {n}")
    # concurrent clients of one block share dst: write a private file and rename it into place,
    # so no client reads a half-written file
    tmp = f"{dst}.{os.getpid()}"
    with open(tmp, "w", newline="") as f:
        csv.writer(f).writerows(rows[:n + 1])
    with open(tmp, "rb") as f:
        h = hashlib.sha256(f.read()).hexdigest()[:16]
    os.replace(tmp, dst)
    return h


async def build_env(profiles, db_path, model):
    os.environ["OASIS_DB_PATH"] = os.path.abspath(db_path)  # read by followers/follows env
    graph = await generate_twitter_agent_graph(profile_path=profiles, model=model,
                                               available_actions=ACTIONS)
    p = PLATFORM_PARAMS
    platform = Platform(db_path=db_path, channel=Channel(),
                        recsys_type=RecsysType(p["recsys_type"]),
                        refresh_rec_post_count=p["refresh_rec_post_count"],
                        max_rec_post_len=p["max_rec_post_len"],
                        following_post_count=p["following_post_count"])
    # OasisEnv holds a 128-slot semaphore across each agent's whole step. With fixed apply order
    # every agent must render before any acts, so above 128 agents the holders wait on agents
    # that cannot get a slot (deadlock, seen on the stub at 222 agents). One slot per agent;
    # unchanged at <= 128 agents.
    n = max(128, len(list(graph.get_agents())))
    env = oasis.make(agent_graph=graph, platform=platform, semaphore=n)
    env.mw_semaphore = n
    return env


def snapshot(env, path, extra=None):
    os.makedirs(path, exist_ok=True)
    env.platform.db.commit()
    dst = sqlite3.connect(os.path.join(path, "sim.db"))
    env.platform.db.backup(dst)
    dst.close()
    state = {
        # raw storage, not memory.retrieve(), which applies the window
        "memories": {aid: copy.deepcopy(a.memory._chat_history_block.storage.load())
                     for aid, a in env.agent_graph.get_agents()},
        "time_step": env.platform.sandbox_clock.time_step,
        "py_random": random.getstate(),
        "recsys_globals": {k: copy.deepcopy(getattr(recsys, k)) for k in RECSYS_GLOBALS},
        "extra": extra or {},
    }
    with open(os.path.join(path, "state.pkl"), "wb") as f:
        pickle.dump(state, f)
    with open(os.path.join(path, "snapshot.json"), "w") as f:
        json.dump({"time_step": state["time_step"], **(extra or {})}, f, indent=1)


async def restore(profiles, snap, db_path, model):
    """The caller starts the platform task (after attaching telemetry to the channel):
    env.platform_task = asyncio.create_task(env.platform.running())."""
    shutil.copy(os.path.join(snap, "sim.db"), db_path)
    with open(os.path.join(snap, "state.pkl"), "rb") as f:
        state = pickle.load(f)
    env = await build_env(profiles, db_path, model)
    connect_platform_channel(env.channel, env.agent_graph)
    for aid, agent in env.agent_graph.get_agents():
        agent.memory.clear()
        agent.memory.write_records([MemoryRecord.from_dict(d) for d in state["memories"][aid]])
    env.platform.sandbox_clock.time_step = state["time_step"]
    random.setstate(state["py_random"])
    for k, v in state["recsys_globals"].items():
        setattr(recsys, k, copy.deepcopy(v))
    return env, state

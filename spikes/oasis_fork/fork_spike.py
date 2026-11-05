"""Spike: can an OASIS run be snapshotted at step t* and restored into K branches?

Runs a small Twitter simulation with a scripted (no-LLM) model:
  1. warm-up: one seed post, then WARMUP steps of LLM actions
  2. snapshot at t* = WARMUP (SQLite DB, agent memories, clock, RNG, recsys globals)
  3. check A: keep running the original for HORIZON steps
  4. check B: restore the snapshot into a fresh env, run the same HORIZON steps;
     B must equal A exactly (fork fidelity)
  5. branches: restore K times, each with a different agent posting a new
     message at t* (the "different starting agent" intervention); report how
     far each branch diverges from A

Usage: python fork_spike.py <profiles.csv> <workdir>
"""
import asyncio
import copy
import hashlib
import json
import os
import pickle
import random
import re
import shutil
import sqlite3
import sys
import time
import uuid

from camel.memories import MemoryRecord
from camel.models.stub_model import StubModel
from camel.types import ModelType
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_message_tool_call import (
    ChatCompletionMessageToolCall, Function)
from openai.types.completion_usage import CompletionUsage

import oasis
from oasis import (ActionType, LLMAction, ManualAction, Platform,
                   generate_twitter_agent_graph)
from oasis.social_agent.agents_generator import connect_platform_channel
from oasis.social_platform import recsys
from oasis.social_platform.channel import Channel
from oasis.social_platform.typing import RecsysType

N_AGENTS = 30
WARMUP = 3
HORIZON = 3
K = 4
SEED = 7
ACTIONS = [ActionType.CREATE_POST, ActionType.LIKE_POST, ActionType.REPOST,
           ActionType.DO_NOTHING]
CALLS = []  # (branch, agent system prompt hash, prompt hash) per model call


class ScriptedModel(StubModel):
    """Picks an action from the prompt and the global `random` stream.

    Using the global RNG on purpose: a real run's sampling state (sampler
    seeds, recsys random.sample) must also be carried across the fork.
    """
    branch = "A"

    async def _arun(self, messages, response_format=None, tools=None):
        prompt = json.dumps(messages, sort_keys=True)
        CALLS.append((ScriptedModel.branch,
                      hashlib.sha1(messages[0]["content"].encode()).hexdigest()[:8],
                      hashlib.sha1(prompt.encode()).hexdigest()[:12], prompt))
        post_ids = [int(x) for x in re.findall(r'\\?"post_id\\?": (\d+)',
                                               messages[-1]["content"])]
        r = random.random()
        if post_ids and r < 0.45:
            name, args = "repost", {"post_id": random.choice(post_ids)}
        elif post_ids and r < 0.8:
            name, args = "like_post", {"post_id": random.choice(post_ids)}
        elif r < 0.9:
            name, args = "create_post", {"content": f"thought {random.randint(0, 999)}"}
        else:
            name, args = "do_nothing", {}
        call = ChatCompletionMessageToolCall(
            id=f"call_{uuid.UUID(int=random.getrandbits(128)).hex[:8]}",
            type="function",
            function=Function(name=name, arguments=json.dumps(args)))
        return ChatCompletion(
            id="scripted", model="scripted", object="chat.completion",
            created=0,
            choices=[Choice(finish_reason="tool_calls", index=0,
                            message=ChatCompletionMessage(
                                role="assistant", content=None,
                                tool_calls=[call]))],
            usage=CompletionUsage(completion_tokens=1, prompt_tokens=1,
                                  total_tokens=2))


async def build_env(profiles, db_path):
    model = ScriptedModel(ModelType.STUB)
    graph = await generate_twitter_agent_graph(profile_path=profiles,
                                               model=model,
                                               available_actions=ACTIONS)
    platform = Platform(db_path=db_path, channel=Channel(),
                        recsys_type=RecsysType.RANDOM,
                        refresh_rec_post_count=3, max_rec_post_len=3)
    return oasis.make(agent_graph=graph, platform=platform)


async def run_steps(env, n):
    for _ in range(n):
        await env.step({a: LLMAction() for _, a in env.agent_graph.get_agents()})


# --- fork layer -----------------------------------------------------------

def snapshot(env, path):
    """Capture everything a branch needs at a step boundary."""
    os.makedirs(path, exist_ok=True)
    dst = sqlite3.connect(os.path.join(path, "sim.db"))
    env.platform.db.commit()
    env.platform.db.backup(dst)
    dst.close()
    # Raw storage, not memory.retrieve(): retrieve() applies the window
    memories = {aid: copy.deepcopy(agent.memory._chat_history_block.storage.load())
                for aid, agent in env.agent_graph.get_agents()}
    state = {
        "memories": memories,
        "time_step": env.platform.sandbox_clock.time_step,
        "py_random": random.getstate(),
        "recsys_globals": {k: copy.deepcopy(getattr(recsys, k)) for k in
                           ["user_previous_post_all", "user_previous_post",
                            "user_profiles", "t_items", "u_items",
                            "date_score"]},
    }
    with open(os.path.join(path, "state.pkl"), "wb") as f:
        pickle.dump(state, f)
    return os.path.getsize(os.path.join(path, "sim.db")), len(pickle.dumps(state))


async def restore(profiles, snap, branch_db):
    """Fresh env on a copy of the snapshot DB, agents re-attached, no sign-up."""
    shutil.copy(os.path.join(snap, "sim.db"), branch_db)
    with open(os.path.join(snap, "state.pkl"), "rb") as f:
        state = pickle.load(f)
    env = await build_env(profiles, branch_db)
    env.platform_task = asyncio.create_task(env.platform.running())
    connect_platform_channel(env.channel, env.agent_graph)
    for aid, agent in env.agent_graph.get_agents():
        agent.memory.clear()
        agent.memory.write_records(
            [MemoryRecord.from_dict(d) for d in state["memories"][aid]])
    env.platform.sandbox_clock.time_step = state["time_step"]
    random.setstate(state["py_random"])
    for k, v in state["recsys_globals"].items():
        setattr(recsys, k, copy.deepcopy(v))
    return env


# --- comparison -----------------------------------------------------------

def db_rows(db_path):
    con = sqlite3.connect(db_path)
    out = {}
    for t in ["user", "post", "follow", "like", "trace", "rec"]:
        out[t] = sorted(map(repr, con.execute(f"SELECT * FROM {t}").fetchall()))
    con.close()
    return out


def memory_dump(env):
    return {aid: [(d["role_at_backend"], json.dumps(d["message"], sort_keys=True,
                                                    default=str))
                  for d in a.memory._chat_history_block.storage.load()]
            for aid, a in env.agent_graph.get_agents()}


def strip_volatile(mem):
    # MemoryRecord carries a uuid and wall-clock timestamp per record
    return {aid: [(r, re.sub(r'"(uuid|timestamp|created_at)": [^,}]+', "", m))
                  for r, m in recs] for aid, recs in mem.items()}


async def main(profiles, work):
    os.makedirs(work, exist_ok=True)
    # First N_AGENTS profiles only (their follow lists may name later agents)
    with open(profiles) as f:
        lines = f.readlines()[:N_AGENTS + 1]
    profiles = os.path.join(work, "profiles.csv")
    with open(profiles, "w") as f:
        f.writelines(lines)
    random.seed(SEED)
    env = await build_env(profiles, os.path.join(work, "A.db"))
    await env.reset()
    await env.step({env.agent_graph.get_agent(0): ManualAction(
        action_type=ActionType.CREATE_POST,
        action_args={"content": "Breaking: seed rumour"})})
    await run_steps(env, WARMUP)
    snap = os.path.join(work, "snap")
    db_bytes, state_bytes = snapshot(env, snap)
    n_before = len(CALLS)
    await run_steps(env, HORIZON)
    a_rows, a_mem = db_rows(os.path.join(work, "A.db")), memory_dump(env)
    await env.close()

    ScriptedModel.branch = "B"
    t1 = time.time()
    envb = await restore(profiles, snap, os.path.join(work, "B.db"))
    restore_s = time.time() - t1
    await run_steps(envb, HORIZON)
    b_rows, b_mem = db_rows(os.path.join(work, "B.db")), memory_dump(envb)
    await envb.close()

    same_db = {t: a_rows[t] == b_rows[t] for t in a_rows}
    same_mem = strip_volatile(a_mem) == strip_volatile(b_mem)
    calls_a = [c[2] for c in CALLS[n_before:] if c[0] == "A"]
    calls_b = [c[2] for c in CALLS if c[0] == "B"]
    report = {"snapshot_db_bytes": db_bytes, "snapshot_state_bytes": state_bytes,
              "restore_seconds": round(restore_s, 2),
              "fidelity_db_tables_equal": same_db,
              "fidelity_memory_equal_ignoring_uuid_timestamp": same_mem,
              "fidelity_prompts_equal": calls_a == calls_b,
              "branches": []}

    for k in range(1, K + 1):
        ScriptedModel.branch = f"S{k}"
        envk = await restore(profiles, snap, os.path.join(work, f"S{k}.db"))
        await envk.step({envk.agent_graph.get_agent(k): ManualAction(
            action_type=ActionType.CREATE_POST,
            action_args={"content": f"Breaking: rumour seeded by agent {k}"})})
        await run_steps(envk, HORIZON)
        await envk.close()
        prompts = [c[2] for c in CALLS if c[0] == f"S{k}"]
        report["branches"].append({
            "seed_agent": k,
            "calls": len(prompts),
            "prompts_identical_to_A_same_position":
                sum(p == q for p, q in zip(prompts, calls_a)),
            "distinct_prompts_shared_with_A": len(set(prompts) & set(calls_a)),
        })
    with open(os.path.join(work, "prompts.json"), "w") as f:
        json.dump(CALLS, f)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main(os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])))

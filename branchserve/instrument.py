"""Client-side telemetry and controls for OASIS pilot runs (docs/*_pilot_telemetry.md).

Everything here patches a live OASIS env from outside; OASIS itself is unmodified.
Times are time.monotonic() (CLOCK_MONOTONIC, shared by every process on the node), with
(wall, monotonic) anchor pairs written at start and at every step so server wall-clock
records can be joined.

Controls
  apply order  stock: actions apply as calls complete (OASIS default).
               fixed: every agent renders its observation first, then tool actions apply
               in ascending agent id (cross-branch X0.1). The order applied is logged.
  channel      poll: agents poll for platform replies every 100 ms (OASIS default,
               channel.py:70). event: replies wake the waiting agent at once. Fixed apply
               order serialises the apply phase, so with polling it would add about 0.1 s per
               agent per step; fixed-order arms use event.
  RNG          global: OASIS's draws use the global `random` (default); draws are counted
               by caller module.
               keyed: refresh and the RANDOM recsys draw from Random(key(world seed,
               rng key, stream, agent or user, step, n)) (X0.1); the global stream is
               still counted. With stable_sample, keyed `sample` keeps the k elements with
               the lowest keyed hash, so one inserted post changes a draw only if it ranks
               among them (README decision 3).
Records (one JSON line each, under <out>/<kind>/<sim>.jsonl)
  agent_steps      per agent and step: render, platform round trips, HTTP send/receive,
                   tools, astep return, gate wait, outcome or exception (R2.3, R3, X3)
  steps            per step: boundaries, recsys time and table counts, apply order, RNG
                   draw counts, rusage, snapshot times (R1.1, R1.4, X3)
  platform_actions every message the platform dequeues, with args and full result (R1.2)
  loop_lag         per second: 10 ms ticker lateness (R3)
  contexts         per agent and step: the memory context at astep return (R2.5)
  rng_states       pickles of random.getstate() at step start and before each refresh (R1.4)
"""
import asyncio
import contextvars
import hashlib
import json
import os
import pickle
import random
import resource
import sqlite3
import sys
import time

import httpx

SLOT = contextvars.ContextVar("mw_slot", default=None)  # the agent-step record being filled


def mono():
    return time.monotonic()


def key_int(*parts):
    return int.from_bytes(hashlib.sha256(json.dumps(parts).encode()).digest()[:8], "big")


class Sink:
    """Append-only JSONL files per record kind for one sim."""

    def __init__(self, out, sim):
        self.out, self.sim, self.files = out, sim, {}

    def write(self, kind, rec):
        f = self.files.get(kind)
        if f is None:
            os.makedirs(os.path.join(self.out, kind), exist_ok=True)
            f = self.files[kind] = open(os.path.join(self.out, kind, f"{self.sim}.jsonl"), "a")
        f.write(json.dumps(rec, default=str) + "\n")
        f.flush()

    def close(self):
        for f in self.files.values():
            f.close()


# --- RNG ------------------------------------------------------------------------------

class DrawCounter:
    """Counts draws on the global `random` functions by calling module (R1.4)."""
    NAMES = ("random", "choice", "choices", "sample", "uniform", "randint", "randrange",
             "shuffle", "getrandbits", "gauss")

    def __init__(self):
        self.counts = {}
        self.orig = {}

    def install(self):
        for n in self.NAMES:
            f = getattr(random, n)
            self.orig[n] = f
            setattr(random, n, self._wrap(n, f))

    def _wrap(self, name, f):
        def counted(*a, **k):
            mod = sys._getframe(1).f_globals.get("__name__", "?")
            key = f"{mod}.{name}"
            self.counts[key] = self.counts.get(key, 0) + 1
            return f(*a, **k)
        return counted

    def take(self):
        c, self.counts = self.counts, {}
        return c


class KeyedRandom:
    """Stand-in for the `random` module inside one OASIS module: every call draws from a
    fresh Random keyed on (world seed, rng key, stream, context, n), where the context is
    set by the platform hooks (agent and step for refresh, step for the recsys)."""

    def __init__(self, stream, seed_parts, counter, stable_sample=False):
        self.stream, self.seed_parts, self.counter = stream, seed_parts, counter
        self.stable_sample = stable_sample
        self.ctx, self.n = None, 0

    def set_ctx(self, ctx):
        self.ctx, self.n = ctx, 0

    def _rng(self):
        self.n += 1
        k = f"keyed.{self.stream}"
        self.counter.counts[k] = self.counter.counts.get(k, 0) + 1
        return random.Random(key_int(*self.seed_parts, self.stream, self.ctx, self.n))

    def sample(self, population, k):
        if not self.stable_sample:
            return self._rng().sample(population, k)
        # Insertion-stable: rank every element by a keyed hash and keep the k lowest (a
        # uniform k-subset, like random.sample). Adding one element (an intervention post)
        # changes the result only if it ranks among the k lowest, instead of reshuffling
        # every user's draw as random.sample over a longer list does.
        self.n += 1
        c = f"keyed.{self.stream}"
        self.counter.counts[c] = self.counter.counts.get(c, 0) + 1
        h0 = hashlib.sha256(json.dumps([*self.seed_parts, self.stream, self.ctx, self.n])
                            .encode()).digest()
        return sorted(population, key=lambda x: hashlib.blake2b(
            h0 + json.dumps(x).encode(), digest_size=8).digest())[:k]

    def random(self):
        return self._rng().random()

    def choice(self, seq):
        return self._rng().choice(seq)

    def shuffle(self, x):
        return self._rng().shuffle(x)

    def uniform(self, a, b):
        return self._rng().uniform(a, b)

    def randint(self, a, b):
        return self._rng().randint(a, b)


# --- fixed apply order ----------------------------------------------------------------

class ApplyGate:
    """fixed mode: tool actions wait until every acting agent has rendered its observation
    and every lower-id acting agent has finished acting (or failed)."""

    def __init__(self, enabled):
        self.enabled = enabled
        self.active = False

    def begin(self, agent_ids):
        self.active = self.enabled and bool(agent_ids)
        self.order = sorted(agent_ids)
        self.prev = {a: (self.order[i - 1] if i else None) for i, a in enumerate(self.order)}
        self.done = {a: asyncio.Event() for a in self.order}
        self.rendered = 0
        self.all_rendered = asyncio.Event()
        self.applied = []  # agent ids in the order their first tool action ran

    def mark_rendered(self):
        if not self.active:
            return
        self.rendered += 1
        if self.rendered >= len(self.order):
            self.all_rendered.set()

    async def wait_turn(self, aid):
        if self.active and aid in self.done:
            await self.all_rendered.wait()
            p = self.prev[aid]
            if p is not None:
                await self.done[p].wait()
        self.applied.append(aid)

    def release(self, aid):
        if self.active and aid in self.done:
            self.done[aid].set()


# --- the telemetry object -------------------------------------------------------------

class Telemetry:
    def __init__(self, out, ids, apply_order="stock", rng_mode="global", rng_key=None,
                 world_seed=7, log_rng=False, db_snapshots=False, log_contexts=True,
                 preprefill_steps=(), proxy_base=None, channel="poll", db_root=None,
                 stable_sample=False):
        self.ids = ids  # sim, arm, repeat, branch: stamped on every record
        self.sink = Sink(out, ids["sim"])
        self.out = out
        self.db_root = db_root or out  # where DB snapshots go (node-local disk on Cannon)
        self.gate = ApplyGate(apply_order == "fixed")
        self.apply_order, self.rng_mode = apply_order, rng_mode
        self.rng_key = rng_key if rng_key is not None else ids["branch"]
        self.world_seed = world_seed
        self.stable_sample = stable_sample
        self.log_rng, self.db_snapshots, self.log_contexts = log_rng, db_snapshots, log_contexts
        self.preprefill_steps = set(preprefill_steps)
        self.proxy_base = proxy_base
        self.channel_mode = channel
        self.step = None
        self.counter = DrawCounter()
        self.counter.install()
        self.keyed = {}
        self.pending = set()
        self.platform_seq = 0
        self.inflight_action = None
        self.step_rec = {}
        self.rng_file = open(os.path.join(out, f"rng_states_{ids['sim']}.pkl"), "ab") \
            if log_rng else None
        self.anchor("start")

    def rec(self, **kw):
        return {**self.ids, **kw}

    def anchor(self, label):
        self.sink.write("anchors", self.rec(label=label, wall=time.time(), mono=mono(),
                                            step=self.step))

    # ---- model client: per-call headers and HTTP timing ----
    def model_client(self, base_url, api_key, timeout):
        from openai import AsyncOpenAI

        async def on_request(request):
            slot = SLOT.get()
            h = request.headers
            h["X-MW-Sim"] = self.ids["sim"]
            h["X-MW-Arm"] = str(self.ids["arm"])
            h["X-MW-Repeat"] = str(self.ids["repeat"])
            h["X-MW-Branch"] = str(self.ids["branch"])
            h["X-MW-RNG-Key"] = json.dumps([self.world_seed, self.rng_key])
            if slot is not None:
                slot["n_http"] += 1
                h["X-MW-Agent"] = str(slot["agent"])
                h["X-MW-Step"] = str(slot["step"])
                h["X-MW-Call"] = str(slot["n_http"] - 1)
                slot["http"].append({"m_send": mono(),
                                     "retry_count": h.get("x-stainless-retry-count")})

        async def on_response(response):
            slot = SLOT.get()
            if slot is not None and slot["http"]:
                slot["http"][-1].update(m_resp_headers=mono(), status=response.status_code)

        http = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout), limits=httpx.Limits(max_connections=None,
                                                                max_keepalive_connections=None),
            event_hooks={"request": [on_request], "response": [on_response]})
        return AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=timeout,
                           max_retries=0, http_client=http)

    # ---- platform side: dequeue log, keyed RNG context, refresh RNG states ----
    def attach_platform(self, platform):
        import oasis.social_platform.platform as pmod
        import oasis.social_platform.recsys as rmod
        self.platform = platform
        if self.rng_mode == "keyed":
            parts = (self.world_seed, self.rng_key)
            self.keyed = {"platform": KeyedRandom("platform", parts, self.counter,
                                                  self.stable_sample),
                          "recsys": KeyedRandom("recsys", parts, self.counter,
                                                self.stable_sample)}
            pmod.random = self.keyed["platform"]
            rmod.random = self.keyed["recsys"]
        ch = platform.channel
        recv, send = ch.receive_from, ch.send_to

        async def receive_from():
            message_id, data = await recv()
            agent_id, message, action = data
            # OASIS sends quote_post as the ActionType itself, every other action as its value;
            # log the value, so the log reads "quote_post" and replay_check can dispatch it
            action = getattr(action, "value", action)
            self.platform_seq += 1
            self.inflight_action = {"seq": self.platform_seq, "step": self.step,
                                    "agent": agent_id, "action": action, "args": message,
                                    "m_dequeue": mono()}
            if "platform" in self.keyed:
                self.keyed["platform"].set_ctx([action, agent_id, self.step])
            if self.rng_file and action == "refresh":
                pickle.dump({"step": self.step, "seq": self.platform_seq, "agent": agent_id,
                             "state": random.getstate()}, self.rng_file)
            return message_id, data

        async def send_to(msg):
            a = self.inflight_action
            if a is not None:
                a["m_finish"] = mono()
                a["result"] = msg[2]
                self.sink.write("platform_actions", self.rec(**a))
                self.inflight_action = None
            return await send(msg)

        ch.receive_from, ch.send_to = receive_from, send_to
        if self.channel_mode == "event":
            self._event_channel(ch)

        rec = platform.update_rec_table

        async def update_rec_table():
            r = self.step_rec
            r["m_rec_start"] = mono()
            if "recsys" in self.keyed:
                self.keyed["recsys"].set_ctx(["rec", self.step])
            out = await rec()
            r["m_rec_end"] = mono()
            cur = platform.db.cursor()
            r["rows_after_rec"] = {t: cur.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
                                   for t in ("user", "post", "trace", "rec", "follow", "like",
                                             "comment")}
            if self.db_snapshots:
                r["snapshot_post_rec_s"] = self.snapshot_db(f"s{self.step}_post_rec")
            return out
        platform.update_rec_table = update_rec_table

    @staticmethod
    def _event_channel(ch):
        waiters = {}
        send = ch.send_to

        async def send_to(msg):
            await send(msg)
            waiters.setdefault(msg[0], asyncio.Event()).set()

        async def read_from_send_queue(message_id):
            ev = waiters.setdefault(message_id, asyncio.Event())
            await ev.wait()
            waiters.pop(message_id, None)
            return await ch.send_dict.pop(message_id, None)

        ch.send_to, ch.read_from_send_queue = send_to, read_from_send_queue

    def snapshot_db(self, label):
        t0 = mono()
        d = os.path.join(self.db_root, "db_snaps", self.ids["sim"])
        os.makedirs(d, exist_ok=True)
        self.platform.db.commit()
        dst = sqlite3.connect(os.path.join(d, f"{label}.db"))
        self.platform.db.backup(dst)
        dst.close()
        return round(mono() - t0, 4)

    # ---- agent side ----
    def attach_agents(self, env):
        for aid, agent in env.agent_graph.get_agents():
            self._attach_agent(aid, agent)

    def _attach_agent(self, aid, agent):
        tele = self
        action = agent.env.action
        perform = action.perform_action

        async def perform_action(message, type):
            slot = SLOT.get()
            entry = {"type": type, "m_send": mono()}
            if slot is not None and slot.get("acting"):
                if not slot["gate_passed"]:
                    t = mono()
                    await tele.gate.wait_turn(aid)
                    slot["gate_wait_s"] = round(mono() - t, 4)
                    slot["gate_passed"] = True
                    slot["apply_index"] = len(tele.gate.applied) - 1
                entry["m_send"] = mono()
            out = await perform(message, type)
            entry["m_reply"] = mono()
            if slot is not None:
                slot["platform"].append(entry)
            return out
        action.perform_action = perform_action

        render = agent.env.to_text_prompt

        async def to_text_prompt(*a, **k):
            slot = SLOT.get()
            if slot is not None:
                slot["m_render_start"] = mono()
            try:
                return await render(*a, **k)
            finally:
                if slot is not None:
                    slot["m_render_end"] = mono()
                tele.gate.mark_rendered()
        agent.env.to_text_prompt = to_text_prompt

        astep = agent.astep

        async def astep_w(*a, **k):
            slot = SLOT.get()
            if slot is not None:
                slot["m_astep_start"] = mono()
                slot["acting"] = True
            try:
                return await astep(*a, **k)
            finally:
                if slot is not None:
                    slot["acting"] = False
                    slot["m_astep_return"] = mono()
                    tele._after_astep(aid, agent, slot)
        agent.astep = astep_w

        llm = agent.perform_action_by_llm

        async def perform_action_by_llm():
            slot = {"agent": aid, "step": tele.step, "n_http": 0, "http": [], "platform": [],
                    "m_begin": mono(), "acting": False, "gate_passed": False}
            token = SLOT.set(slot)
            outcome, exc = None, None
            try:
                out = await llm()
                if isinstance(out, BaseException):  # OASIS returns, not raises (agent.py:153)
                    exc = out
                else:
                    tc = (getattr(out, "info", None) or {}).get("tool_calls") or []
                    outcome = [{"tool": t.tool_name, "args": t.args} for t in tc]
                return out
            except BaseException as e:
                exc = e
                raise
            finally:
                tele.gate.release(aid)
                slot.pop("acting", None)
                slot["m_end"] = mono()
                slot["tools"] = outcome
                slot["empty"] = exc is None and not outcome
                slot["exception"] = None if exc is None else f"{type(exc).__name__}: {exc}"
                tele.sink.write("agent_steps", tele.rec(**slot))
                SLOT.reset(token)
        agent.perform_action_by_llm = perform_action_by_llm

    def _after_astep(self, aid, agent, slot):
        if not (self.log_contexts or (self.step + 1) in self.preprefill_steps):
            return
        try:
            messages, n_tok = agent.memory.get_context()
        except Exception as e:  # noqa: BLE001
            slot["context_error"] = repr(e)
            return
        blob = json.dumps(messages, sort_keys=True, default=str)
        slot["context_sha"] = hashlib.sha256(blob.encode()).hexdigest()[:16]
        slot["context_chars"] = len(blob)
        if self.log_contexts:
            self.sink.write("contexts", self.rec(agent=aid, step=self.step,
                                                 m=slot["m_astep_return"], messages=messages,
                                                 camel_tokens=n_tok))
        if (self.step + 1) in self.preprefill_steps and self.proxy_base:
            t = asyncio.ensure_future(self._preprefill(aid, self.step + 1, messages))
            self.pending.add(t)
            t.add_done_callback(self.pending.discard)

    async def _preprefill(self, aid, step, messages):
        """R4.4: prefix-only request for agent aid's next call, sent by the proxy with that
        agent's tools and sampling parameters and max_tokens=1."""
        body = {"sim": self.ids["sim"], "agent": aid, "step": step, "messages": messages,
                "m_client_send": mono()}
        try:
            async with httpx.AsyncClient(timeout=None) as c:
                await c.post(self.proxy_base + "/mw/preprefill", json=body)
        except Exception as e:  # noqa: BLE001
            self.sink.write("errors", self.rec(where="preprefill", agent=aid, step=step,
                                               error=repr(e)))

    def send_prefetch_hint(self, step, agents, key_sim=None, horizon=None):
        """Next-step schedule for the server's host->device KV prefetch (MW_SGL_PREFETCH=hints|both,
        docs/kv_host_prefetch.md): which agents call the model at `step`, in order. key_sim names
        the sim whose prompts hold those agents' prefixes when it is not this one (a branch's
        first step extends the warm-up's last prompts). horizon ({later step: agents}) adds the
        steps after `step` when the client knows them (seeded activation); only the server's
        eviction model reads it. Fire-and-forget; recorded either way."""
        if not self.proxy_base:
            return
        body = {"sim": self.ids["sim"], "step": step, "agents": list(agents), "key_sim": key_sim,
                "m_client_send": mono()}
        if horizon:
            body["horizon"] = {str(s): list(v) for s, v in horizon.items()}

        async def post():
            st, err = None, None
            try:
                async with httpx.AsyncClient(timeout=30) as c:
                    st = (await c.post(self.proxy_base + "/mw/schedule", json=body)).status_code
            except Exception as e:  # noqa: BLE001
                err = repr(e)
            self.sink.write("prefetch_hints", self.rec(step=step, n=len(body["agents"]),
                                                       key_sim=key_sim, status=st, error=err,
                                                       m_send=body["m_client_send"], m_done=mono()))
        t = asyncio.ensure_future(post())
        self.pending.add(t)
        t.add_done_callback(self.pending.discard)

    # ---- steps ----
    def begin_step(self, step, acting_ids):
        self.step = step
        self.anchor("step")
        self.gate.begin(acting_ids if acting_ids else [])
        ru = resource.getrusage(resource.RUSAGE_SELF)
        self.step_rec = {"step": step, "n_llm": len(acting_ids), "m_start": mono(),
                         "apply_order_mode": self.apply_order, "rng_mode": self.rng_mode,
                         "channel": self.channel_mode,
                         "cpu_user_s0": ru.ru_utime, "cpu_sys_s0": ru.ru_stime,
                         "draws_before_step": self.counter.take()}
        if self.rng_file:
            pickle.dump({"step": step, "seq": None, "agent": None, "state": random.getstate()},
                        self.rng_file)
        if self.db_snapshots:
            self.step_rec["snapshot_pre_rec_s"] = self.snapshot_db(f"s{step}_pre_rec")

    def end_step(self):
        r = self.step_rec
        r["m_end"] = mono()
        ru = resource.getrusage(resource.RUSAGE_SELF)
        r["cpu_user_s"] = round(ru.ru_utime - r.pop("cpu_user_s0"), 3)
        r["cpu_sys_s"] = round(ru.ru_stime - r.pop("cpu_sys_s0"), 3)
        r["draws"] = self.counter.take()
        r["apply_order"] = list(self.gate.applied) if self.gate.active else None
        r["clock_time_step"] = self.platform.sandbox_clock.time_step
        self.sink.write("steps", self.rec(**r))
        return r

    async def loop_lag(self, period=0.01):
        """R3: lateness of a 10 ms ticker, aggregated per second."""
        lags, t_sec = [], mono()
        nxt = mono() + period
        while True:
            await asyncio.sleep(max(0.0, nxt - mono()))
            now = mono()
            lags.append(now - nxt)
            nxt += period
            if now < nxt - period:  # fell far behind: resync
                nxt = now + period
            if now - t_sec >= 1.0:
                lags.sort()
                self.sink.write("loop_lag", self.rec(m=now, step=self.step, n=len(lags),
                                                     mean_ms=round(1e3 * sum(lags) / len(lags), 2),
                                                     p99_ms=round(1e3 * lags[int(0.99 * (len(lags) - 1))], 2),
                                                     max_ms=round(1e3 * lags[-1], 2)))
                lags, t_sec = [], now

    async def drain(self):
        if self.pending:
            await asyncio.gather(*self.pending, return_exceptions=True)

    def close(self):
        self.anchor("end")
        if self.rng_file:
            self.rng_file.close()
        self.sink.close()

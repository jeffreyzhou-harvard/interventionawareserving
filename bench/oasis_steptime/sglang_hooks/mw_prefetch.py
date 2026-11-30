"""Schedule-aware host -> device KV prefetch for SGLang's hierarchical cache (MW_SGL_PREFETCH).

Within a branch the order in which agents call the model is fixed and known ahead: every agent
acts every step, and the harness decides who acts next (docs/kv_host_prefetch.md). The
hierarchical cache (--enable-hierarchical-cache, write_through) already streams every cached
prefix to pinned CPU RAM and drops the device copy under pressure instead of deleting it. But it
copies an evicted prefix back only when its request is admitted (PrefillAdder.add_one_req ->
HiRadixCache.init_load_back -> load_back), so the copy runs in the critical path of that
request's prefill: the forward waits layer by layer for the host-to-device copy. This module
starts those copies earlier, on its own CUDA stream, in schedule order, so that they overlap the
batches already running:

  queue   lookahead into the waiting queue: the first MW_PF_LOOKAHEAD requests, in the order the
          scheduler will admit them, get their host-resident prefix copied back while earlier
          prefill / decode batches run (no client change; helps when admission is limited by the
          chunked-prefill budget or batch slots, not by KV room).
  observe no prefetching, same telemetry: the baseline for plain HiCache (how many host tokens
          its admission path copies back in the critical path).
  hints   the next step's schedule, sent by the client (POST /mw/prefetch {"sim", "step",
          "agents": [ids in order], "key_sim"}): during the tail of a step and the gap before
          the next one (no request waiting), each hinted agent's latest prompt, which is the
          prefix of its next prompt, is copied back and pinned, in order, MW_PF_WINDOW agents at
          a time, until that agent's next request is admitted.

The copy is bit-exact (the host copy was written from the same device KV), so outputs are the
same as with a device hit; with MW_SGL_NO_OUTPUT_INSERT only prefilled tokens are cached, so a
prefetched prefix is also identical to a recompute in deterministic mode (same-work 1.0).

Safety (all decisions are made on the scheduler thread, like SGLang's own tree updates):
- A load allocates device slots (evicting unpinned LRU nodes if MW_PF_EVICT=1, never below the
  MW_PF_RESERVE headroom), points the tree nodes at them and locks the path (inc_lock_ref), as
  HiRadixCache.load_back does; the lock is dropped only after the copy finished and the target
  request was admitted (or the pin expired / was released under pressure).
- The copy stream first waits for everything already queued on the forward and schedule streams
  (slots freed by a finished request may still be read by an in-flight batch in overlap mode).
- Before any extend / mixed batch runs, the forward and schedule streams wait for every copy
  still in flight (GPU-side wait, no CPU stall), because a newly admitted request may read
  prefetched slots and a node split can move them to a node this module does not track.
- Pins are capped at MW_PF_MAX_PINNED of the pool; when a prefill finds no room while requests
  wait, hint pins and queue pins past the head are released (pressure valve).
- TP > 1 is not supported (decisions would have to be identical across ranks): disabled there.

Telemetry: $MW_SGL_HOOK_DIR/prefetch_<pid>.jsonl ("config", "op", "done", "admit", "wait",
"valve", "state" lines), summarised by prefetch_report.py. "admit" records, per admitted request,
how many host tokens the stock path still had to load at admission ("sync_load_tokens": the
exposed copies) and whether a prefetch for it had finished in time.

The pure scheduling logic (Prefetcher) talks to the tree only through a TreeOps object, so it is
unit-tested on CPU with a fake (tests/test_mw_prefetch.py); SGLangTreeOps is the real one.
"""
import json
import os
import re
import sys
import time

RID_RE = re.compile(r"^(?P<sim>.+)\.s(?P<step>\d+)\.a(?P<agent>\d+)\.c(?P<call>\d+)"
                    r"\.(?P<kind>[A-Za-z_]+)\.(?P<seq>\d+)$")


def parse_rid(rid):
    """proxy.py's rid `<sim>.s<step>.a<agent>.c<call>.<kind>.<seq>` -> (sim, step, agent, kind)."""
    if not isinstance(rid, str):
        return None
    m = RID_RE.match(rid)
    if m is None:
        return None
    return m.group("sim"), int(m.group("step")), int(m.group("agent")), m.group("kind")


def _len(x):
    """len() of a list or tensor, 0 for None (a tensor has no truth value: `x or []` raises)."""
    return 0 if x is None else len(x)


def _env_float(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return float(default)


class Config:
    def __init__(self, env=None):
        e = os.environ if env is None else env
        mode = (e.get("MW_SGL_PREFETCH") or "").strip().lower()
        self.mode = {"1": "both", "true": "both", "on": "both"}.get(mode, mode)
        if self.mode not in ("queue", "hints", "both", "observe"):  # observe: telemetry only
            self.mode = ""
        g = (lambda k, d: float(e.get(k, d))) if env is not None else _env_float
        self.lookahead = int(g("MW_PF_LOOKAHEAD", 8))
        self.window = int(g("MW_PF_WINDOW", 8))
        self.min_tokens = int(g("MW_PF_MIN_TOKENS", 256))
        self.reserve_frac = g("MW_PF_RESERVE", 0.10)
        self.max_pinned_frac = g("MW_PF_MAX_PINNED", 0.30)
        self.ttl_s = g("MW_PF_TTL_S", 600)
        self.allow_evict = str(e.get("MW_PF_EVICT", "1")) == "1"
        self.state_every_s = g("MW_PF_STATE_EVERY_S", 1.0)
        # a target whose prefix needed nothing is matched again only after this many ticks
        # (a match walks the whole prompt; SGLang's own admission loop pays the same per round)
        self.recheck_ticks = int(g("MW_PF_RECHECK_TICKS", 16))
        self.idle_tick_s = g("MW_PF_IDLE_TICK_S", 0.005)
        # MW_SGL_EVICT=schedule: evict the cached prefix whose next use is furthest away (Belady on
        # the known agent schedule) instead of LRU; independent of MW_SGL_PREFETCH
        ev = (e.get("MW_SGL_EVICT") or "").strip().lower()
        self.evict = "schedule" if ev in ("schedule", "1", "true", "on", "belady") else ""
        # a sim with no request for this long counts as finished (its prefixes have no next use).
        # Must exceed the gap between two steps of one sim; hinted sims also end at their last plan
        self.evict_stale_s = g("MW_EV_STALE_S", 900)

    @property
    def queue(self):
        return self.mode in ("queue", "both")

    @property
    def hints(self):
        return self.mode in ("hints", "both")

    def as_dict(self):
        return {k: v for k, v in vars(self).items()}


class Pin:
    __slots__ = ("target", "node", "loaded", "protected", "op", "t", "src", "step", "reported")

    def __init__(self, target, node, loaded, protected, op, src, step=None):
        self.target, self.node, self.loaded, self.protected = target, node, loaded, protected
        self.op, self.t, self.src, self.step = op, time.monotonic(), src, step
        self.reported = False


class Prefetcher:
    """Scheduling logic. `sched` needs .waiting_queue (Reqs in admission order) and
    .running_batch.reqs; `ops` is a TreeOps."""

    def __init__(self, sched, ops, cfg, log=None):
        self.sched, self.ops, self.cfg = sched, ops, cfg
        self.log = log or (lambda rec: None)
        self.pins = {}          # target -> Pin; target = ("rid", rid) | ("agent", sim, agent)
        self.last = {}          # (sim, agent) -> (step, token ids, extra_key)
        self.plans = {}         # sim -> {"step", "key_sim", "agents"}
        self.parsed = {}        # rid -> parse_rid(rid)
        self.sync_load = {}     # rid -> host tokens the stock path loaded at admission
        self.cooldown = 0       # ticks without new pins after a pressure release
        self.draining = []      # released pins whose copy is still in flight (unlocked when done)
        self.checked = {}       # target -> tick of the last match that pinned nothing
        self.admitted = {}      # rids already logged as admitted (chunked prefills recur)
        self.ticks = 0
        self._t_idle = 0.0
        self.stats = {"ops": 0, "tokens": 0, "hint_ops": 0, "queue_ops": 0, "protect": 0,
                      "waits": 0, "valve": 0, "expired": 0}
        self._t_state = 0.0

    # ---------------- helpers ----------------
    def _parse(self, rid):
        if rid not in self.parsed:
            if len(self.parsed) > 100000:
                self.parsed.clear()
            self.parsed[rid] = parse_rid(rid)
        return self.parsed[rid]

    def _pinned_tokens(self):
        return sum(p.protected for p in self.pins.values())

    def _chunk_need(self):
        """Device tokens the chunked prefill in progress still has to allocate. SGLang budgets a
        long prompt once, at its first chunk; later chunks are allocated even when the budget is
        gone (PrefillAdder.add_chunked_req), counting on the free and evictable tokens it saw
        then. A pin taken mid-prompt takes those tokens away: job 63161490 (2026-11-23) died
        with 'Out of memory ... Available tokens: 480 (evictable_size=0)' while one queue pin
        held 11.7k of 63k tokens during a long chunked prefill."""
        r = getattr(self.sched, "chunked_req", None)
        if r is None:
            return 0
        total = _len(getattr(r, "origin_input_ids", None)) + _len(getattr(r, "output_ids", None))
        return max(0, total - _len(getattr(r, "prefix_indices", None)))

    def _room_for(self, n):
        """Can n more device tokens be pinned now without dipping into the reserve (or into what
        the chunked prefill in progress still needs)?"""
        size = self.ops.pool_size()
        if self._pinned_tokens() + n > self.cfg.max_pinned_frac * size:
            return False
        room = self.ops.free_tokens() + (self.ops.evictable_tokens() if self.cfg.allow_evict else 0)
        return room - n - self._chunk_need() >= self.cfg.reserve_frac * size

    def before_prefill(self):
        """Before a prefill round: if the next chunk of the chunked prefill in progress would not
        fit in free + evictable tokens, release every pin (waiting on the CPU for copies still in
        flight, so their slots are evictable now). See _chunk_need."""
        need = min(self._chunk_need(), int(getattr(self.sched, "chunked_prefill_size", 0) or 4096))
        if need <= 0 or not (self.pins or self.draining):
            return
        if self.ops.free_tokens() + self.ops.evictable_tokens() >= need:
            return
        freed = 0
        for t in list(self.pins):
            p = self.pins.pop(t)
            if p.op is not None and not self.ops.op_done(p.op):
                self.ops.op_wait_cpu(p.op)
            self.ops.unpin(p.node)
            freed += p.protected
        for p in self.draining:
            if not self.ops.op_done(p.op):
                self.ops.op_wait_cpu(p.op)
            self.ops.unpin(p.node)
        self.draining = []
        self.cooldown = 50
        self.stats["valve"] += 1
        self.stats["chunk_valve"] = self.stats.get("chunk_valve", 0) + 1
        self.log({"kind": "valve", "why": "chunk", "need": need, "tokens": freed,
                  "free": self.ops.free_tokens(), "evictable": self.ops.evictable_tokens()})

    def _release(self, target, why):
        p = self.pins.pop(target, None)
        if p is None:
            return None
        if p.op is not None and not self.ops.op_done(p.op):
            self.draining.append(p)  # never unlock slots a copy is still writing
        else:
            self.ops.unpin(p.node)
        return p

    def _active_keys(self):
        """(sim, agent) of every request waiting or running."""
        keys = set()
        for r in list(self.sched.waiting_queue) + list(getattr(self.sched.running_batch, "reqs", [])):
            pr = self._parse(getattr(r, "rid", None))
            if pr:
                keys.add((pr[0], pr[2]))
        return keys

    def _try_pin(self, target, ids, extra_key, src, step=None, protect_device=False):
        """Copy the host-resident part of ids' longest cached prefix back (and pin the path), or
        just pin a device-resident prefix when protect_device. Returns the Pin or None."""
        if not ids:
            return None
        last = self.checked.get(target)
        if last is not None and self.ticks - last < self.cfg.recheck_ticks:
            return None
        m = self.ops.match(ids, extra_key)
        self.checked[target] = self.ticks
        if m["host_len"] >= self.cfg.min_tokens:
            if not self._room_for(m["host_len"] + m["device_len"]):
                return None
            res = self.ops.load(m["last_host_node"], m["host_len"])
            if res is None:
                return None
            op, protected = res
            pin = Pin(target, m["last_host_node"], m["host_len"], protected, op, src, step)
            self.pins[target] = pin
            self.checked.pop(target, None)
            self.stats["ops"] += 1
            self.stats["tokens"] += m["host_len"]
            self.stats[f"{src}_ops"] += 1
            self.log({"kind": "op", "src": src, "target": list(target), "step": step,
                      "host_tokens": m["host_len"], "device_tokens": m["device_len"],
                      "protected": protected, "free": self.ops.free_tokens(),
                      "evictable": self.ops.evictable_tokens(), "op": self.ops.op_id(op)})
            return pin
        if protect_device and m["device_len"] >= self.cfg.min_tokens:
            if not self._room_for(m["device_len"]):
                return None
            protected = self.ops.pin(m["last_device_node"])
            pin = Pin(target, m["last_device_node"], 0, protected, None, src, step)
            self.pins[target] = pin
            self.checked.pop(target, None)
            self.stats["protect"] += 1
            return pin
        return None

    # ---------------- hooks ----------------
    def on_recv(self, obj):
        """A control object from the tokenizer process; True if it was ours."""
        if not (isinstance(obj, dict) and obj.get("__mw__") == "prefetch"):
            return False
        sim, agents = obj.get("sim"), obj.get("agents") or []
        if self.cfg.hints and sim is not None:
            self.plans[sim] = {"step": int(obj.get("step", 0)), "key_sim": obj.get("key_sim") or sim,
                               "agents": [int(a) for a in agents]}
            # pins left from an older plan of this sim that never got used
            for t in [t for t, p in self.pins.items() if t[0] == "agent" and t[1] == sim
                      and p.step is not None and p.step < int(obj.get("step", 0))]:
                self._release(t, "superseded")
        self.log({"kind": "hint", "sim": sim, "step": obj.get("step"), "n": len(agents),
                  "key_sim": obj.get("key_sim"), "accepted": bool(self.cfg.hints)})
        return True

    def on_enqueue(self, req):
        """A request entered the waiting queue: remember its prompt as its agent's latest."""
        pr = self._parse(getattr(req, "rid", None))
        if not pr or pr[3] != "call":
            return
        sim, step, agent, _ = pr
        ids = list(getattr(req, "origin_input_ids", None) or [])
        self.last[(sim, agent)] = (step, ids, getattr(req, "extra_key", None))

    def on_admitted(self, reqs):
        for r in reqs:
            rid = getattr(r, "rid", None)
            if rid in self.admitted:
                continue
            if len(self.admitted) > 100000:
                self.admitted.clear()
            self.admitted[rid] = True
            self.checked.pop(("rid", rid), None)
            pr = self._parse(rid)
            hidden = None
            for target in (("rid", rid),) + ((("agent", pr[0], pr[2]),) if pr else ()):
                p = self.pins.get(target)
                if p is not None:
                    hidden = (p.op is None) or self.ops.op_done(p.op)
                    self._release(target, "admitted")
            self.log({"kind": "admit", "rid": rid, "pinned": hidden is not None,
                      "pin_done": hidden, "sync_load_tokens": self.sync_load.pop(rid, 0),
                      "prefix_tokens": _len(getattr(r, "prefix_indices", None))})
        if reqs:
            self.cooldown = 0

    def on_sync_load(self, rid, n):
        """The stock path loaded n host tokens for rid at admission (in its critical path)."""
        self.sync_load[rid] = self.sync_load.get(rid, 0) + int(n)

    def on_prefill_none(self):
        """A prefill round admitted nothing although requests wait: release pins that are not
        for the head of the queue, and hold off new ones until something is admitted."""
        if not self.sched.waiting_queue or not self.pins:
            return
        head = {("rid", getattr(r, "rid", None)) for r in list(self.sched.waiting_queue)[:2]}
        freed = []
        for t in list(self.pins):
            if t not in head:
                p = self._release(t, "valve")
                freed.append(p.protected)
        if freed:
            self.cooldown = 50
            self.stats["valve"] += 1
            self.log({"kind": "valve", "released": len(freed), "tokens": sum(freed),
                      "waiting": len(self.sched.waiting_queue)})

    def inflight_ops(self):
        return [p.op for p in list(self.pins.values()) + self.draining
                if p.op is not None and not self.ops.op_done(p.op)]

    def before_run(self, is_extend):
        """Before a batch is launched: extend batches wait (GPU-side) for copies in flight."""
        if not is_extend:
            return
        ops = self.inflight_ops()
        if ops:
            self.ops.gpu_wait(ops)
            self.stats["waits"] += 1
            self.log({"kind": "wait", "ops": [self.ops.op_id(o) for o in ops]})

    def tick(self, idle=False):
        now = time.monotonic()
        if idle:  # the idle loop spins; a few hundred ticks a second are plenty
            if now - self._t_idle < self.cfg.idle_tick_s:
                return
            self._t_idle = now
        self.ticks += 1
        still = []
        for p in self.draining:
            if self.ops.op_done(p.op):
                self.ops.unpin(p.node)
            else:
                still.append(p)
        self.draining = still
        for t, p in list(self.pins.items()):
            if p.op is not None and not p.reported and self.ops.op_done(p.op):
                p.reported = True
                self.log({"kind": "done", "op": self.ops.op_id(p.op), "target": list(t),
                          "ms": self.ops.op_ms(p.op)})
            if now - p.t > self.cfg.ttl_s:
                self._release(t, "ttl")
                self.stats["expired"] += 1
        if self.cooldown > 0:
            self.cooldown -= 1
        else:
            if self.cfg.queue:
                self._tick_queue()
            if self.cfg.hints and not self.sched.waiting_queue:
                self._tick_hints()
        if now - self._t_state >= self.cfg.state_every_s:
            self._t_state = now
            self.log({"kind": "state", "pins": len(self.pins), "pinned": self._pinned_tokens(),
                      "inflight": len(self.inflight_ops()), "free": self.ops.free_tokens(),
                      "evictable": self.ops.evictable_tokens(), "size": self.ops.pool_size(),
                      "plans": {s: len(p["agents"]) for s, p in self.plans.items()},
                      **self.stats})

    def _tick_queue(self):
        # admitted requests drop their pins at once (on_admitted); a queue pin whose request left
        # the queue otherwise (aborted) would hold KV until the TTL
        waiting = {getattr(r, "rid", None) for r in self.sched.waiting_queue}
        for t in [t for t in self.pins if t[0] == "rid" and t[1] not in waiting]:
            self._release(t, "gone")
        for r in list(self.sched.waiting_queue)[:self.cfg.lookahead]:
            rid = getattr(r, "rid", None)
            if ("rid", rid) in self.pins:
                continue
            pr = self._parse(rid)
            if pr and ("agent", pr[0], pr[2]) in self.pins:
                continue  # a hint already brought this agent's prefix back
            ids = list(getattr(r, "origin_input_ids", None) or []) + list(getattr(r, "output_ids", None) or [])
            ids = ids[:max(len(ids) - 1, 0)]  # Req.init_next_round_input matches at most len - 1
            if self._try_pin(("rid", rid), ids, getattr(r, "extra_key", None), "queue") is None:
                if not self._room_for(self.cfg.min_tokens):
                    return

    def _tick_hints(self):
        active = None
        for sim, plan in list(self.plans.items()):
            pinned = sum(1 for t in self.pins if t[0] == "agent" and t[1] == sim)
            todo = []
            for agent in plan["agents"]:
                rec = self.last.get((sim, agent))
                if rec is not None and rec[0] >= plan["step"]:
                    continue  # its request for the hinted step already arrived
                if ("agent", sim, agent) in self.pins:
                    continue
                todo.append(agent)
            if not todo:
                if not any(t[0] == "agent" and t[1] == sim for t in self.pins):
                    del self.plans[sim]
                continue
            for agent in todo:
                if pinned >= self.cfg.window:
                    break
                if active is None:
                    active = self._active_keys()
                if (sim, agent) in active:
                    continue  # still running this step: its prompt is on the device and locked
                src = self.last.get((plan["key_sim"], agent))
                if src is None:
                    continue
                pin = self._try_pin(("agent", sim, agent), src[1], src[2], "hint", plan["step"],
                                    protect_device=True)
                if pin is not None:
                    pinned += 1
                elif not self._room_for(self.cfg.min_tokens):
                    return


class ScheduleModel:
    """When will each agent's cached prefix be needed again? (MW_SGL_EVICT=schedule)

    Learns the schedule from two sources:
    - hints (POST /mw/prefetch, the same message the prefetcher takes): the agents of step t, in
      order, sent at the start of step t - 1. A hinted sim with no plan for an agent's next step
      has no next use (the run is over, or the agent does not act).
    - arrivals (no client change): the order in which each agent's first call of a step reached
      the scheduler. Without hints the next step is assumed to repeat it (every agent acts every
      step, in agent order).

    distance(sim, agent) counts calls of that sim until the agent's next call:
    - 0 while one of the agent's calls is queued or running (its prefix is needed now). In OASIS all
      agents of a step call at once, so the whole step is queued together; a call counts as done
      only when it finishes (on_finish, from RadixCache.cache_finished_req), not when it arrives.
      (The first version counted arrival as done and evicted the prefixes of waiting requests
      first: Cannon job 62774205, ctrl hit 0.19 vs LRU 0.40 at LLM step 12.)
    - an agent that has not called yet in the sim's current step: its position in that step;
    - one whose call finished: N + its position in the next step, so the same agents (latest in
      the plan's order) are evicted every step and the rest stay resident (Belady on a cyclic
      schedule whose working set exceeds the pool). With a horizon (hints that carry later steps'
      agents: seeded activation, where an agent acts only on some steps) the next use is the
      agent's next planned step, and the distance counts the calls of every step before it.
    None = no known next use.
    """

    def __init__(self, cfg, clock=time.monotonic):
        self.cfg, self.clock = cfg, clock
        self.plans = {}      # sim -> {step: [agents in order]}
        self.hinted = set()  # sims that ever sent a plan
        self.alias = {}      # key_sim -> {sim: first step}: sim's first step extends key_sim's prompts
        self.seen = {}       # (sim, agent) -> (latest step with a call, arrival rank in that step)
        self.rank = {}       # (sim, step) -> calls of that step seen so far (first call per agent)
        self.cur = {}        # sim -> latest step seen
        self.n = {}          # sim -> agents per step seen without a plan
        self.t_last = {}     # sim -> clock of its latest request, finish or hint
        self.t_step = {}     # step -> clock of the latest request or finish of any sim at that step
        self.waiting = {}    # (sim, agent) -> {(step, rid)} calls queued or running, not finished
        self._memo, self._t_memo = {}, 0.0
        self.stats = {"hints": 0, "calls": 0, "finished": 0, "tagged": 0, "known": 0, "unknown": 0,
                      "splits": 0}

    def _touch(self):
        self._memo.clear()

    def on_hint(self, obj):
        sim = obj.get("sim")
        if sim is None:
            return
        step = int(obj.get("step", 0))
        plans = self.plans.setdefault(sim, {})
        plans[step] = [int(a) for a in obj.get("agents") or []]
        # later steps' agents, when the client knows them (seeded activation: run_sim
        # --activation); the prefetcher ignores them, eviction looks past the next step with them
        for s, ags in (obj.get("horizon") or {}).items():
            if int(s) > step:
                plans[int(s)] = [int(a) for a in ags or []]
        for s in [s for s in plans if s < step - 3]:
            del plans[s]
        self.hinted.add(sim)
        key_sim = obj.get("key_sim")
        if key_sim and key_sim != sim:
            self.alias.setdefault(key_sim, {})[sim] = step
        self.t_last[sim] = self.clock()
        self.stats["hints"] += 1
        self._touch()

    def on_enqueue(self, rid):
        pr = parse_rid(rid)
        if not pr or pr[3] != "call":
            return
        sim, step, agent, _ = pr
        prev = self.seen.get((sim, agent))
        if prev is None or step > prev[0]:  # an agent's later calls in the same step keep its rank
            r = self.rank.get((sim, step), 0)
            self.rank[(sim, step)] = r + 1
            self.seen[(sim, agent)] = (step, r)
            self.n[sim] = max(self.n.get(sim, 0), r + 1)
            for k in [k for k in self.rank if k[0] == sim and k[1] < step - 3]:
                del self.rank[k]
        if step > self.cur.get(sim, -1):
            self.cur[sim] = step
        w = self.waiting.setdefault((sim, agent), set())
        for x in [x for x in w if x[0] < step]:  # a newer step's call: older ones are over (aborts)
            w.discard(x)
        w.add((step, rid))  # a set: a retracted request re-queued under its rid counts once
        self.t_last[sim] = self.t_step[step] = self.clock()
        self.stats["calls"] += 1
        self._touch()

    def on_finish(self, rid):
        """A call finished (its KV is being cached): its agent's prefix is next needed next step."""
        pr = parse_rid(rid)
        if not pr or pr[3] != "call":
            return
        sim, step, agent, _ = pr
        w = self.waiting.get((sim, agent))
        if w:
            w.discard((step, rid))
            if not w:
                del self.waiting[(sim, agent)]
        self.t_last[sim] = self.t_step[step] = self.clock()
        self.stats["finished"] += 1
        self._touch()

    def _stale(self, sim):
        """No activity of its own for evict_stale_s, and none from any sim at its current step either. Under lockstep
        (orchestrate do=adaptive) a branch whose calls of step t are done sits idle until the slowest branch finishes
        t, which can take longer than evict_stale_s; it is still live while any branch at step t is active
        (adversarial review 2026-11-27: otherwise every sim went stale mid-step and eviction fell back to LRU)."""
        now = self.clock()
        t = self.t_last.get(sim)
        if t is None:
            return True
        if now - t <= self.cfg.evict_stale_s:
            return False
        c = self.cur.get(sim)
        ts = self.t_step.get(c) if c is not None else None
        return ts is None or now - ts > self.cfg.evict_stale_s

    def _planned(self, sim, step, agent):
        """(position, N) of agent in sim's plan for step; None if not in it; False if no plan."""
        plan = self.plans.get(sim, {}).get(step)
        if plan is None:
            return False
        try:
            return plan.index(agent), len(plan)
        except ValueError:
            return None

    def _direct(self, sim, agent):
        if self.waiting.get((sim, agent)):  # queued or running: needed now, however long it has waited
            return 0
        if self._stale(sim):
            return None
        cur = self.cur.get(sim)
        rec = self.seen.get((sim, agent))
        if rec is None:  # not called in this sim yet: its first planned step
            for step in sorted(self.plans.get(sim, {})):
                if cur is not None and step < cur:
                    continue
                p = self._planned(sim, step, agent)
                if p:
                    c = cur if cur is not None else step
                    plans = self.plans[sim]
                    return sum(len(plans[s]) if s in plans else p[1] for s in range(c, step)) + p[0]
            return None
        plans = self.plans.get(sim, {})
        later = [s for s in sorted(plans) if s > rec[0]]
        if later:
            # the agent's next planned step: with a horizon it may skip steps (seeded activation)
            for nxt in later:
                p = self._planned(sim, nxt, agent)
                if p:
                    break
            else:
                return None  # planned, without this agent
        else:
            if sim in self.hinted:
                return None  # hinted sims send every step they will run
            nxt = rec[0] + 1
            p = (rec[1], max(self.n.get(sim, 1), rec[1] + 1))
        cur = cur if cur is not None else nxt
        # calls of the steps before nxt (from cur on), then the agent's position in nxt
        return sum(len(plans[s]) if s in plans else p[1] for s in range(cur, nxt)) + p[0]

    def distance(self, sim, agent):
        best = self._direct(sim, agent)
        for sim2 in self.alias.get(sim, {}):
            if (sim2, agent) in self.seen:
                continue  # the branch has made its own call: its own prompts carry it now
            d = self._direct(sim2, agent)
            if d is not None and (best is None or d < best):
                best = d
        return best

    def node_distance(self, owners):
        """Soonest next use over the (sim, agent) owners of a node, or None."""
        now = self.clock()
        if now - self._t_memo > 1.0:  # staleness moves with time
            self._memo.clear()
            self._t_memo = now
        best = None
        for o in owners or ():
            d = self._memo.get(o, -1)
            if d == -1:
                d = self._memo[o] = self.distance(*o)
            if d is not None and (best is None or d < best):
                best = d
        return best


def node_owners(node, root=None):
    """Owners of a node: its own tag, else the nearest tagged ancestor's (an output tail or a node
    split off after tagging belongs to the prompt above it)."""
    while node is not None and node is not root:
        s = getattr(node, "mw_owners", None)
        if s:
            return s
        node = node.parent
    return None


def tag_path(node, owner, root=None):
    """Add owner to node and its ancestors, stopping at the first that already has it."""
    n = 0
    while node is not None and node is not root:
        s = getattr(node, "mw_owners", None)
        if s is None:
            s = node.mw_owners = set()
        elif owner in s:
            break
        s.add(owner)
        n += 1
        node = node.parent
    return n


class ScheduleEvictionStrategy:
    """Replaces RadixCache.eviction_strategy. Smaller priorities are evicted first:
    (0, fallback)       no known next use (finished or stale sims, untagged requests): first, LRU among them
    (1, -d, fallback)   next use d calls away: furthest first (Belady), LRU on ties
    (2,)                the root: never popped ahead of a real leaf (evict_host stops at the root)
    Used by both evict (device -> host or free) and evict_host (host pool)."""

    def __init__(self, model, tree, fallback=None):
        self.model, self.tree, self.fallback = model, tree, fallback

    def _fb(self, node):
        if self.fallback is not None:
            try:
                return self.fallback.get_priority(node)
            except Exception:  # noqa: BLE001
                pass
        return getattr(node, "last_access_time", 0.0)

    def get_priority(self, node):
        root = getattr(self.tree, "root_node", None)
        if node is root:
            return (2,)
        d = self.model.node_distance(node_owners(node, root))
        if d is None:
            self.model.stats["unknown"] += 1
            return (0, self._fb(node))
        self.model.stats["known"] += 1
        return (1, -d, self._fb(node))


class SGLangTreeOps:
    """TreeOps over a HiRadixCache (SGLang 0.5.10)."""

    def __init__(self, sched):
        import torch
        from sglang.srt.managers.cache_controller import CacheOperation
        from sglang.srt.mem_cache.base_prefix_cache import EvictParams, MatchPrefixParams
        from sglang.srt.mem_cache.radix_cache import RadixKey
        self.torch, self.CacheOperation = torch, CacheOperation
        self.EvictParams, self.MatchPrefixParams, self.RadixKey = EvictParams, MatchPrefixParams, RadixKey
        self.sched = sched
        self.tree = sched.tree_cache
        self.cc = self.tree.cache_controller
        self.alloc = self.cc.mem_pool_device_allocator
        self.dm = torch.get_device_module(self.cc.device)
        self.stream = self.dm.Stream()
        self._next_id = 0
        self._size = int(getattr(self.alloc, "size", 0) or (self.alloc.available_size() + self.tree.evictable_size()
                                                             + self.tree.protected_size()))

    def pool_size(self):
        return self._size

    def free_tokens(self):
        return int(self.alloc.available_size())

    def evictable_tokens(self):
        return int(self.tree.evictable_size())

    def match(self, ids, extra_key):
        r = self.tree.match_prefix(self.MatchPrefixParams(key=self.RadixKey(token_ids=list(ids), extra_key=extra_key)))
        return {"host_len": int(r.host_hit_length), "device_len": int(len(r.device_indices)),
                "last_host_node": r.last_host_node, "last_device_node": r.last_device_node}

    def pin(self, node):
        res = self.tree.inc_lock_ref(node)
        return -int(getattr(res, "delta", 0) or 0)

    def unpin(self, node):
        self.tree.dec_lock_ref(node)

    def _streams(self):
        out = [self.dm.current_stream()]
        fs = getattr(self.sched, "forward_stream", None)
        if fs is not None and fs != out[0]:
            out.append(fs)
        return out

    def load(self, last_host_node, n):
        """HiRadixCache.load_back without the shared load queue: allocate, re-point the nodes,
        lock the path, copy on our stream. Returns (op, newly protected tokens) or None."""
        torch, tree = self.torch, self.tree
        nodes, node = [], last_host_node
        while node.evicted:
            if not node.backuped:
                return None
            nodes.insert(0, node)
            node = node.parent
        if not nodes:
            return None
        anc = node
        host_indices = torch.cat([x.host_value for x in nodes])
        tree.inc_lock_ref(anc)
        try:
            dev = self.alloc.alloc(len(host_indices))
            if dev is None:
                tree.evict(self.EvictParams(num_tokens=len(host_indices)))
                dev = self.alloc.alloc(len(host_indices))
        finally:
            tree.dec_lock_ref(anc)
        if dev is None:
            return None
        off = 0
        for x in nodes:
            x.value = dev[off:off + len(x.host_value)].clone()
            off += len(x.host_value)
        tree.evictable_size_ += len(dev)
        protected = self.pin(last_host_node)
        h, d = self.cc.move_indices(self.CacheOperation(host_indices, dev, -1))
        start = self.dm.Event(enable_timing=True)
        done = self.dm.Event(enable_timing=True)
        for s in self._streams():  # after everything queued so far (freed slots may still be read)
            ev = self.dm.Event()
            ev.record(s)
            self.stream.wait_event(ev)
        with self.dm.stream(self.stream):
            start.record(self.stream)
            for i in range(self.cc.layer_num):
                self.cc.mem_pool_host.load_to_device_per_layer(self.cc.mem_pool_device, h, d, i, self.cc.io_backend)
            done.record(self.stream)
            if h.is_cuda:
                h.record_stream(self.stream)
            if d.is_cuda:
                d.record_stream(self.stream)
        self._next_id += 1
        return {"id": self._next_id, "start": start, "done": done, "n": len(dev)}, protected

    def op_done(self, op):
        return op["done"].query()

    def op_wait_cpu(self, op):
        op["done"].synchronize()

    def op_id(self, op):
        return op["id"]

    def op_ms(self, op):
        try:
            return round(op["start"].elapsed_time(op["done"]), 3)
        except Exception:  # noqa: BLE001
            return None

    def gpu_wait(self, ops):
        for s in self._streams():
            for op in ops:
                s.wait_event(op["done"])


# ---------------- installation (called from sitecustomize.py) ----------------
_state = {"pf": None, "f": None, "disabled": None, "model": None, "inited": False, "t_ev_state": 0.0}


def _log(rec):
    d = os.environ.get("MW_SGL_HOOK_DIR")
    if not d:
        return
    if _state["f"] is None:
        os.makedirs(d, exist_ok=True)
        _state["f"] = open(os.path.join(d, f"prefetch_{os.getpid()}.jsonl"), "a")
    rec["wall"] = time.time()
    rec["m"] = time.monotonic()
    _state["f"].write(json.dumps(rec, default=str) + "\n")
    _state["f"].flush()


def _init_evict(sched, cfg):
    """MW_SGL_EVICT=schedule: put a ScheduleEvictionStrategy on the scheduler's tree cache."""
    tree = getattr(sched, "tree_cache", None)
    why = None
    if getattr(sched, "tp_size", 1) != 1 or getattr(sched, "pp_size", 1) != 1:
        why = "TP/PP > 1 not supported (ranks would order evictions by their own clocks)"
    elif tree is None or not hasattr(tree, "eviction_strategy"):
        why = f"tree cache {type(tree).__name__} has no eviction_strategy"
    if why:
        _log({"kind": "evict_config", "enabled": False, "why": why})
        sys.stderr.write(f"mw schedule eviction: disabled ({why})\n")
        return
    model = ScheduleModel(cfg)
    fallback = tree.eviction_strategy
    tree.eviction_strategy = ScheduleEvictionStrategy(model, tree, fallback)
    _state["model"] = model
    _log({"kind": "evict_config", "enabled": True, "tree": type(tree).__name__,
          "fallback": type(fallback).__name__, "stale_s": cfg.evict_stale_s})


def _init(sched):
    """Build the schedule model and the Prefetcher on first use (the tree exists by then)."""
    if _state.get("inited"):
        return
    _state["inited"] = True
    cfg = Config()
    if cfg.evict:
        _guard("evict_init", _init_evict, sched, cfg)
    _state["pf"] = _build_prefetcher(sched, cfg)


def _get(sched):
    """The scheduler's Prefetcher, or None."""
    _init(sched)
    return _state["pf"]


def _model(sched):
    """The schedule model behind MW_SGL_EVICT=schedule, or None."""
    _init(sched)
    return _state.get("model")


def _build_prefetcher(sched, cfg):
    why = None
    if not cfg.mode:
        if cfg.evict:  # eviction alone: no prefetcher, nothing to report
            return None
        why = "MW_SGL_PREFETCH not queue/hints/both/observe"
    elif not getattr(sched, "enable_hierarchical_cache", False):
        why = "needs --enable-hierarchical-cache"
    elif getattr(sched, "tp_size", 1) != 1 or getattr(sched, "pp_size", 1) != 1:
        why = "TP/PP > 1 not supported"
    elif not hasattr(getattr(sched, "tree_cache", None), "cache_controller"):
        why = f"tree cache {type(getattr(sched, 'tree_cache', None)).__name__} has no cache_controller"
    if why:
        _state["disabled"] = why
        _log({"kind": "config", "enabled": False, "why": why})
        sys.stderr.write(f"mw prefetch: disabled ({why})\n")
        return None
    pf = Prefetcher(sched, SGLangTreeOps(sched), cfg, _log)
    _log({"kind": "config", "enabled": True, **cfg.as_dict(), "pool": pf.ops.pool_size(),
          "write_policy": getattr(sched.tree_cache.cache_controller, "write_policy", None),
          "io_backend": getattr(sched.tree_cache.cache_controller, "io_backend", None)})
    return pf


def _evict_state(force=False):
    m = _state.get("model")
    if m is None:
        return
    now = time.monotonic()
    if not force and now - _state.get("t_ev_state", 0.0) < m.cfg.state_every_s:
        return
    _state["t_ev_state"] = now
    _log({"kind": "evict_state", "sims": len(m.cur), "hinted": len(m.hinted), **m.stats})


def _guard(where, f, *a):
    try:
        return f(*a)
    except Exception as e:  # noqa: BLE001  never break the server
        sys.stderr.write(f"mw prefetch ({where}): {e!r}\n")
        _log({"kind": "error", "where": where, "error": repr(e)})
        return None


def patch_scheduler(mod, loaded):
    cls = getattr(mod, "Scheduler", None)
    if cls is None:
        return
    orig_process = cls.process_input_requests
    orig_enqueue = cls._add_request_to_queue
    orig_prefill = cls.get_new_batch_prefill
    orig_run = cls.run_batch
    orig_idle = getattr(cls, "self_check_during_idle", None)

    def process_input_requests(self, recv_reqs):
        if recv_reqs:
            keep = []
            for r in recv_reqs:
                if isinstance(r, dict) and r.get("__mw__") == "prefetch":
                    pf, model = _get(self), _model(self)
                    if model is not None:
                        _guard("evict_hint", model.on_hint, r)
                    if pf is not None:
                        _guard("recv", pf.on_recv, r)
                    else:
                        _log({"kind": "hint", "sim": r.get("sim"), "accepted": model is not None})
                else:
                    keep.append(r)
            recv_reqs = keep
        return orig_process(self, recv_reqs)

    def _add_request_to_queue(self, req, *a, **kw):
        out = orig_enqueue(self, req, *a, **kw)
        pf, model = _get(self), _model(self)
        if model is not None:
            _guard("evict_enqueue", model.on_enqueue, getattr(req, "rid", None))
        if pf is not None:
            _guard("enqueue", pf.on_enqueue, req)
        return out

    def get_new_batch_prefill(self, *a, **kw):
        pf = _get(self)
        if pf is not None:
            _guard("chunk_valve", pf.before_prefill)
        batch = orig_prefill(self, *a, **kw)
        if pf is not None:
            if batch is not None:
                _guard("admit", pf.on_admitted, list(batch.reqs))
            elif self.waiting_queue:
                _guard("valve", pf.on_prefill_none)
        return batch

    def run_batch(self, batch, *a, **kw):
        pf = _get(self)
        if pf is not None:
            fm = batch.forward_mode
            _guard("before_run", pf.before_run, bool(fm.is_extend() or fm.is_mixed()))
        out = orig_run(self, batch, *a, **kw)
        if pf is not None:
            _guard("tick", pf.tick)
        _guard("evict_state", _evict_state)
        return out

    def self_check_during_idle(self, *a, **kw):
        pf = _get(self)
        if pf is not None:
            _guard("idle_tick", pf.tick, True)
        return orig_idle(self, *a, **kw) if orig_idle is not None else None

    cls.process_input_requests = process_input_requests
    cls._add_request_to_queue = _add_request_to_queue
    cls.get_new_batch_prefill = get_new_batch_prefill
    cls.run_batch = run_batch
    cls.self_check_during_idle = self_check_during_idle
    loaded("Scheduler (mw prefetch)")


def _wrap_split(cls, loaded, label):
    """_split_node(key, child, split_len) -> new parent of child: it carries child's owners."""
    if cls is None or "_split_node" not in vars(cls):
        return
    orig = cls._split_node

    def _split_node(self, key, child, split_len, *a, **kw):
        new = orig(self, key, child, split_len, *a, **kw)
        m = _state.get("model")
        if m is not None:
            try:
                s = getattr(child, "mw_owners", None)
                if s:
                    new.mw_owners = set(s)
                    m.stats["splits"] += 1
            except Exception:  # noqa: BLE001
                pass
        return new
    cls._split_node = _split_node
    loaded(f"{label}._split_node (mw schedule eviction)")


def _tag_req(tree, req):
    m = _state.get("model")
    if m is None:
        return
    pr = parse_rid(getattr(req, "rid", None))
    node = getattr(req, "last_node", None)
    if pr and node is not None:
        m.stats["tagged"] += tag_path(node, (pr[0], pr[2]), getattr(tree, "root_node", None))


def patch_radix(mod, loaded):
    """MW_SGL_EVICT=schedule: tag the tree nodes of each request's prompt with its (sim, agent),
    so the eviction strategy can tell whose prefix a leaf is. cache_unfinished_req runs after each
    prefill (chunk) and leaves req.last_node at the prompt's deepest node; cache_finished_req is
    tagged before it inserts the outputs (the output tail inherits from the prompt above it).
    HiRadixCache inherits both."""
    cls = getattr(mod, "RadixCache", None)
    if cls is None:
        return
    orig_unfinished = getattr(cls, "cache_unfinished_req", None)
    orig_finished = getattr(cls, "cache_finished_req", None)
    if orig_unfinished is not None:
        def cache_unfinished_req(self, req, *a, **kw):
            out = orig_unfinished(self, req, *a, **kw)
            _guard("evict_tag", _tag_req, self, req)
            return out
        cls.cache_unfinished_req = cache_unfinished_req
    if orig_finished is not None:
        def cache_finished_req(self, req, *a, **kw):
            _guard("evict_tag", _tag_req, self, req)
            out = orig_finished(self, req, *a, **kw)
            m = _state.get("model")
            if m is not None:
                _guard("evict_finish", m.on_finish, getattr(req, "rid", None))
            return out
        cls.cache_finished_req = cache_finished_req
    loaded("RadixCache.cache_(un)finished_req (mw schedule eviction)")
    _wrap_split(cls, loaded, "RadixCache")


def patch_hiradix(mod, loaded):
    """Count the host tokens the stock admission path loads synchronously, per request."""
    cls = getattr(mod, "HiRadixCache", None)
    if os.environ.get("MW_SGL_EVICT"):
        _wrap_split(cls, loaded, "HiRadixCache")
    if cls is None or not hasattr(cls, "init_load_back"):
        return
    orig = cls.init_load_back

    def init_load_back(self, params, *a, **kw):
        out = orig(self, params, *a, **kw)
        pf = _state["pf"]
        if pf is not None:
            try:
                req = getattr(params, "req", None)
                if req is not None and out and len(out[0]):
                    pf.on_sync_load(getattr(req, "rid", None), len(out[0]))
            except Exception:  # noqa: BLE001
                pass
        return out
    cls.init_load_back = init_load_back
    loaded("HiRadixCache.init_load_back (mw prefetch)")


def patch_http_server(mod, loaded):
    """POST /mw/prefetch {sim, step, agents, key_sim, horizon}: forwarded to the scheduler as a
    dict. horizon ({later step: agents}, optional) is read only by the eviction model."""
    app = getattr(mod, "app", None)
    get_state = getattr(mod, "get_global_state", None)
    if app is None or get_state is None:
        return
    from fastapi import Request
    from fastapi.responses import JSONResponse

    @app.post("/mw/prefetch")
    async def mw_prefetch(request: Request):
        body = await request.json()
        msg = {"__mw__": "prefetch", "sim": body.get("sim"), "step": body.get("step"),
               "agents": list(body.get("agents") or []), "key_sim": body.get("key_sim"),
               "horizon": body.get("horizon")}
        get_state().tokenizer_manager.send_to_scheduler.send_pyobj(msg)
        return JSONResponse({"ok": True, "n": len(msg["agents"])})
    loaded("http_server /mw/prefetch")

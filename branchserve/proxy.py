"""Recording proxy between OASIS and an SGLang server (docs/*_pilot_telemetry.md R2, X2).

Chat completions
- Slot from the X-MW-* headers that instrument.py sets: sim, arm, repeat, branch, agent,
  step, call index, RNG key. Calls without them (calibration, replays) set X-MW-Kind.
- Adds top-5 logprobs to every call (standing rule; X-MW-No-Logprobs: 1 turns it off, for
  the logprob-overhead side arm only), a max_tokens cap if the client set none, a sampling
  seed keyed on (world seed, RNG key, agent, step, call) unless the request has one, and a
  request id `rid` that SGLang echoes in its per-request metrics export, so client, proxy and
  server records join.
- Tool-call ids: SGLang makes each one random (`call_<uuid>`), ignoring the seed, and OASIS
  writes it into the agent's history, so every later prompt would differ between runs of the
  same branch (seen in the w30 timing pilot, job 56900853: step t*+1 identical, t*+2 not one
  prompt alike) and cross-branch prefixes would stop matching. Keyed calls get the id
  `call_` + sha256(RNG key, agent, step, call, index)[:24] instead; the upstream ids are kept
  in the record (`upstream_tool_call_ids`).
- --priority barrier: sets `priority` = 1000 - (this sim's calls in flight when the request
  arrives), so a branch near its barrier (few calls left) is served first (X1.5). Needs
  SGLang --enable-priority-scheduling.
- Writes one JSON line per call to <out>/calls/<sim>.jsonl: ids, rid, seed, priority, the
  sim's in-flight count, monotonic times in (proxy receive), upstream send, upstream reply and
  out, the x-stainless-retry-count header, status, full request and response (logprobs
  included) and the reasoning text (null when the server returned none).
POST /mw/preprefill {sim, agent, step, messages} (R4.4): a prefix-only request (max_tokens 1)
  with the tools and sampling parameters of that agent's last call, recorded as kind
  "preprefill".
POST /mw/schedule {sim, step, agents, key_sim}: the next step's agent order for the server's KV
  prefetcher (docs/kv_host_prefetch.md), forwarded to SGLang's POST /mw/prefetch (added by
  sglang_hooks/mw_prefetch.py when MW_SGL_PREFETCH is set; 404 otherwise) and recorded in
  <out>/prefetch_hints.jsonl.
--dispatch agent (docs/adaptive_scheduler.md): holds chat calls and forwards them in batches sorted by (step, agent,
  call, arrival). When the orchestrator has posted the step's expected calls (POST /mw/expect {step, sims: {sim:
  n_calls}}, sent before it releases a lockstep group), a step's batch goes out once every expected call is in
  ("complete"), or after --barrier-timeout s ("timeout"); calls for a step already released go straight through
  ("late"). Without an expectation it falls back to a quiet window ("window"): flush when no new call has arrived
  for --window seconds (or the oldest has waited --window-max). Either way calls are forwarded one every
  --spacing seconds so they reach the server's queue in that order: the same agent's call from every concurrent
  branch arrives back to back and shares its prefix while it is resident, also when the queue is longer than
  the 128 requests above which SGLang's longest-prefix-match policy falls back to FCFS. Each record gets
  dispatch, dispatch_mode, m_released and hold_s; each batch is logged in <out>/dispatch_log.jsonl. POST /mw/config {"dispatch": "fcfs"|"agent"} switches it per item.
  Expectations are per lockstep group: two groups may run the same step at once (POST /mw/expect with disjoint
  sims); a call joins the expectation that lists its sim, and "late" means its own group's batch already went out.
--memo on (adversarial review 2026-11-27, docs/reviews/2026-11-27-systems-review.md): branches share the "crn" RNG
  key, so the same agent's call at the same step gets the same seed in every branch, and its prompt is often byte
  identical across branches (36.6% of calls per GPU in job 63508559; 93% at step 7). Under deterministic inference
  the server's answer is then identical too, so the proxy sends each distinct request once (single flight, keyed on
  the request body without rid/priority) and returns the same bytes to every caller. Only status-200 answers are
  reused; a failed leader makes each waiter send its own request. Tool-call ids are rekeyed per caller as usual (they
  are keyed on rng_key, agent, step, call, so they agree too). Records get memo: "leader" | "hit" | "wait" | null
  and memo_of (the leader's rid); hit/wait records copy the leader's usage, so token sums over records count the
  work the clients asked for, not what the server did (use memo == "hit"/"wait" to separate). Completed answers are
  kept for --memo-max entries (LRU). POST /mw/config {"memo": "on"|"off"} switches it per item (and clears it).
Polls /metrics every --poll seconds into <out>/metrics.csv (R4.1).

Usage: python proxy.py --upstream http://127.0.0.1:30000 --port 30010 --out DIR
"""
import argparse
import asyncio
import hashlib
import json
import os
import time
from collections import OrderedDict

from aiohttp import ClientConnectionError, ClientSession, ClientTimeout, TCPConnector, web

METRICS = ("sglang:num_running_reqs", "sglang:num_queue_reqs", "sglang:token_usage",
           "sglang:gen_throughput", "sglang:cache_hit_rate", "sglang:num_used_tokens",
           "sglang:prompt_tokens_total", "sglang:generation_tokens_total",
           "sglang:cached_tokens_total", "sglang:num_requests_total",
           "sglang:num_retracted_reqs")
SLOT_HEADERS = {"sim": "X-MW-Sim", "arm": "X-MW-Arm", "repeat": "X-MW-Repeat",
                "branch": "X-MW-Branch", "agent": "X-MW-Agent", "step": "X-MW-Step",
                "call": "X-MW-Call", "rng_key": "X-MW-RNG-Key", "kind": "X-MW-Kind"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--upstream", required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--top-logprobs", type=int, default=5)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--priority", choices=["none", "barrier"], default="none")
    p.add_argument("--poll", type=float, default=0.25)
    p.add_argument("--dispatch", choices=["fcfs", "agent"], default="fcfs")
    p.add_argument("--window", type=float, default=0.3, help="agent dispatch: quiescence before a flush (s)")
    p.add_argument("--window-max", type=float, default=3.0, help="agent dispatch: longest hold (s)")
    p.add_argument("--spacing", type=float, default=0.0005, help="agent dispatch: gap between forwards (s)")
    p.add_argument("--barrier-timeout", type=float, default=120.0,
                   help="agent dispatch: longest wait for a step's expected calls before releasing what is in (s)")
    p.add_argument("--memo", choices=["off", "on"], default="off",
                   help="serve byte-identical keyed calls once and share the answer (see the module doc)")
    p.add_argument("--memo-max", type=int, default=20000, help="completed answers kept for --memo on")
    return p.parse_args()


def mono():
    return time.monotonic()


def tool_call_id(rng_key, agent, step, call, j):
    h = hashlib.sha256(json.dumps([rng_key, agent, step, call, j]).encode()).hexdigest()
    return f"call_{h[:24]}"


def rekey_tool_calls(out, s):
    """The response with deterministic tool-call ids, and the upstream ids it replaced."""
    try:
        resp = json.loads(out)
    except ValueError:
        return out, None
    old = []
    for ch in resp.get("choices") or []:
        for j, tc in enumerate((ch.get("message") or {}).get("tool_calls") or []):
            old.append(tc.get("id"))
            tc["id"] = tool_call_id(json.loads(s["rng_key"]), s["agent"], s["step"], s["call"], j)
    return (json.dumps(resp).encode(), old) if old else (out, None)


def call_seed(rng_key, agent, step, call):
    h = hashlib.sha256(json.dumps([rng_key, agent, step, call]).encode()).digest()
    return int.from_bytes(h[:4], "big") & 0x7FFFFFFF


class Proxy:
    def __init__(self, args):
        self.a = args
        os.makedirs(os.path.join(args.out, "calls"), exist_ok=True)
        self.files = {}
        self.seq = 0
        self.inflight = {}  # sim -> calls in flight
        self.last = {}      # (sim, agent) -> last chat request body
        self.held = []      # agent dispatch: [(sort key, future)] waiting for the next flush
        self.flusher = None
        self.dispatches = 0
        self.last_arrival = 0.0
        self.expect = {}    # (step, gid) -> {"sims": {sim: n}, "count": {sim: k}, "held": [...], "m": t, "timer": task}
        self.released = set()  # (step, sim) whose group's batch has gone out (later calls pass straight through)
        self.memo_done = OrderedDict()  # memo key -> (status, out, leader rid, t_send, t_recv)
        self.memo_flight = {}           # memo key -> future of (status, out, leader rid, t_send, t_recv)
        self.memo_stats = {"leader": 0, "hit": 0, "wait": 0, "fallback": 0}
        self.upstream_retries = 0  # dropped upstream connections retried (forward)

    def sink(self, sim):
        if sim not in self.files:
            self.files[sim] = open(os.path.join(self.a.out, "calls", f"{sim}.jsonl"), "a")
        return self.files[sim]

    async def start(self, app):
        self.http = ClientSession(connector=TCPConnector(limit=0),
                                  timeout=ClientTimeout(total=None))
        self.poller = asyncio.create_task(self.poll_metrics())
        with open(os.path.join(self.a.out, "proxy_anchor.json"), "w") as f:
            json.dump({"wall": time.time(), "mono": mono(), "pid": os.getpid(),
                       "args": vars(self.a)}, f)

    async def stop(self, app):
        self.poller.cancel()
        await self.http.close()
        for f in self.files.values():
            f.close()

    UPSTREAM_RETRIES = 4

    async def forward(self, method, path, body):
        """Send to SGLang. A dropped connection (SGLang closing a pooled keep-alive connection as we reuse it:
        ServerDisconnectedError / ECONNRESET) is retried instead of surfacing as a 500, which made OASIS skip that
        agent's action (3 calls in job 63508559, 5 in 64557587; each diverged its branch). A retry resends the
        same body (seed included, so deterministic inference gives the same answer) with a suffixed rid, and is
        logged to upstream_retries.jsonl."""
        t_send = mono()
        for attempt in range(self.UPSTREAM_RETRIES + 1):
            data = body
            if attempt:
                try:
                    j = json.loads(body)
                    if isinstance(j, dict) and "rid" in j:
                        j["rid"] = f"{j['rid']}.retry{attempt}"
                        data = json.dumps(j).encode()
                except ValueError:
                    pass
            try:
                async with self.http.request(method, self.a.upstream + path, data=data,
                                             headers={"Content-Type": "application/json"}) as r:
                    out = await r.read()
                    status = r.status
                return status, out, t_send, mono()
            except ClientConnectionError as e:
                self.upstream_retries += 1
                with open(os.path.join(self.a.out, "upstream_retries.jsonl"), "a") as f:
                    f.write(json.dumps({"m": mono(), "wall": time.time(), "path": path, "attempt": attempt + 1,
                                        "will_retry": attempt < self.UPSTREAM_RETRIES,
                                        "error": f"{type(e).__name__}: {e}"}) + "\n")
                if attempt == self.UPSTREAM_RETRIES:
                    raise
                await asyncio.sleep(0.2 * (attempt + 1))

    def slot(self, headers):
        s = {k: headers.get(h) for k, h in SLOT_HEADERS.items()}
        for k in ("repeat", "agent", "step", "call"):
            if s[k] is not None:
                s[k] = int(s[k])
        s["kind"] = s["kind"] or ("call" if s["agent"] is not None else "other")
        s["sim"] = s["sim"] or "none"
        return s

    async def chat(self, request):
        m_in, wall_in = mono(), time.time()
        req = json.loads(await request.read())
        s = self.slot(request.headers)
        self.seq += 1
        seq = self.seq
        if request.headers.get("X-MW-No-Logprobs") != "1":
            req["logprobs"] = True
            req["top_logprobs"] = self.a.top_logprobs
        req.setdefault("max_tokens", self.a.max_tokens)
        if "seed" not in req and s["rng_key"] is not None and s["agent"] is not None:
            req["seed"] = call_seed(json.loads(s["rng_key"]), s["agent"], s["step"], s["call"])
        req["rid"] = (f"{s['sim']}.s{s['step']}.a{s['agent']}.c{s['call']}.{s['kind']}.{seq}"
                      if s["agent"] is not None else f"{s['sim']}.{s['kind']}.{seq}")
        n_inflight = self.inflight.get(s["sim"], 0)
        if self.a.priority == "barrier" and s["kind"] == "call":
            req["priority"] = 1000 - n_inflight
        if s["kind"] == "call":
            self.last[(s["sim"], s["agent"])] = req
        self.inflight[s["sim"]] = n_inflight + 1
        hold = None
        if self.a.dispatch == "agent" and s["kind"] == "call":
            hold = await self.hold((s["step"], s["agent"], s["call"], seq), s["sim"])
        memo = None
        try:
            if getattr(self.a, "memo", "off") == "on" and s["kind"] == "call" and s["rng_key"] is not None:
                status, out, t_send, t_recv, memo = await self.memo_forward(req)
            else:
                status, out, t_send, t_recv = await self.forward(
                    "POST", "/v1/chat/completions", json.dumps(req).encode())
        finally:
            self.inflight[s["sim"]] -= 1
        upstream_ids = None
        if status == 200 and s["kind"] == "call" and s["rng_key"] is not None:
            out, upstream_ids = rekey_tool_calls(out, s)
        self.record(s, seq, req, status, out, m_in, wall_in, t_send, t_recv, n_inflight,
                    request.headers.get("x-stainless-retry-count"), upstream_ids, hold, memo)
        return web.Response(body=out, status=status, content_type="application/json")

    @staticmethod
    def memo_key(req):
        body = {k: v for k, v in req.items() if k not in ("rid", "priority")}
        return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    async def memo_forward(self, req):
        """Single-flight forward: (status, out, t_send, t_recv, {"memo": kind, "memo_of": leader rid, "memo_key"})."""
        key = self.memo_key(req)
        hit = self.memo_done.get(key)
        if hit is not None:
            self.memo_done.move_to_end(key)
            self.memo_stats["hit"] += 1
            st, out, lead, ts, tr = hit
            return st, out, ts, tr, {"memo": "hit", "memo_of": lead, "memo_key": key}
        fut = self.memo_flight.get(key)
        if fut is not None:
            st, out, lead, ts, tr = await asyncio.shield(fut)
            if st == 200:
                self.memo_stats["wait"] += 1
                return st, out, ts, tr, {"memo": "wait", "memo_of": lead, "memo_key": key}
            self.memo_stats["fallback"] += 1  # the leader failed: ask for ourselves, without memo
            st, out, ts, tr = await self.forward("POST", "/v1/chat/completions", json.dumps(req).encode())
            return st, out, ts, tr, {"memo": "fallback", "memo_of": lead, "memo_key": key}
        fut = asyncio.get_running_loop().create_future()
        self.memo_flight[key] = fut
        self.memo_stats["leader"] += 1
        try:
            st, out, ts, tr = await self.forward("POST", "/v1/chat/completions", json.dumps(req).encode())
        except BaseException:
            fut.set_result((599, b"{}", req["rid"], mono(), mono()))
            self.memo_flight.pop(key, None)
            raise
        fut.set_result((st, out, req["rid"], ts, tr))
        self.memo_flight.pop(key, None)
        if st == 200:
            self.memo_done[key] = (st, out, req["rid"], ts, tr)
            while len(self.memo_done) > self.a.memo_max:
                self.memo_done.popitem(last=False)
        return st, out, ts, tr, {"memo": "leader", "memo_of": None, "memo_key": key}

    async def hold(self, key, sim):
        """Agent dispatch: park this call until its batch is released in (step, agent, call) order."""
        m0 = mono()
        step = key[0]
        if (step, sim) in self.released:  # e.g. a retry after its group's batch went out: nothing to order it against
            return {"dispatch": "agent", "dispatch_mode": "late", "dispatch_batch": None, "dispatch_rank": None,
                    "m_released": m0, "hold_s": 0.0}
        fut = asyncio.get_running_loop().create_future()
        ek = next((k for k, e in self.expect.items() if k[0] == step and sim in e["sims"]), None)
        if ek is not None:
            e = self.expect[ek]
            e["held"].append((key, fut, m0))
            e["count"][sim] += 1
            if all(e["count"][x] >= n for x, n in e["sims"].items()):
                asyncio.create_task(self.release(ek, "complete"))
        else:
            self.held.append((key, fut, m0))
            self.last_arrival = m0
            if self.flusher is None or self.flusher.done():
                self.flusher = asyncio.create_task(self.flush_held())
        rank, batch, m_rel, mode = await fut
        return {"dispatch": "agent", "dispatch_mode": mode, "dispatch_batch": batch, "dispatch_rank": rank,
                "m_released": m_rel, "hold_s": round(m_rel - m0, 4)}

    async def expect_step(self, request):
        """POST /mw/expect {"step": s, "sims": {sim: n_calls}}: the lockstep group about to run step s and how many
        calls each branch will make; agent dispatch then releases step s's calls as one batch once all are in."""
        b = await request.json()
        step, sims = int(b["step"]), {k: int(v) for k, v in b["sims"].items()}
        ek = (step, tuple(sorted(sims)))
        # a stale expectation for any of these sims at this step (e.g. an aborted item): let its calls go
        for k in [k for k, e in self.expect.items() if k[0] == step and set(e["sims"]) & set(sims)]:
            old = self.expect.pop(k)
            if old["timer"] is not None:
                old["timer"].cancel()
            await self.send_batch(old, step, "superseded")
        for x in sims:
            self.released.discard((step, x))
        e = {"sims": sims, "count": {x: 0 for x in sims}, "held": [], "m": mono(), "timer": None}
        self.expect[ek] = e
        e["timer"] = asyncio.create_task(self.expire(ek, e))
        return web.json_response({"step": step, "calls": sum(sims.values()), "sims": len(sims)})

    async def expire(self, ek, e):
        await asyncio.sleep(getattr(self.a, "barrier_timeout", 120.0))
        if self.expect.get(ek) is e:
            await self.release(ek, "timeout")

    async def release(self, ek, why):
        e = self.expect.pop(ek, None)
        if e is None:
            return
        for x in e["sims"]:
            self.released.add((ek[0], x))
        if why != "timeout" and e["timer"] is not None:
            e["timer"].cancel()
        await self.send_batch(e, ek[0], why)

    async def send_batch(self, e, step, why):
        batch = sorted(e["held"], key=lambda x: x[0])
        self.dispatches += 1
        n = self.dispatches
        with open(os.path.join(self.a.out, "dispatch_log.jsonl"), "a") as f:
            f.write(json.dumps({"batch": n, "step": step, "mode": why, "calls": len(batch),
                                "expected": sum(e["sims"].values()), "sims": len(e["sims"]),
                                "short": {x: e["sims"][x] - k for x, k in e["count"].items() if k < e["sims"][x]},
                                "m_expect": e["m"], "m_release": mono(),
                                "wait_s": round(mono() - e["m"], 3)}) + "\n")
        for i, (_, fut, _) in enumerate(batch):
            if not fut.done():
                fut.set_result((i, n, mono(), why))
            await asyncio.sleep(self.a.spacing)  # let this request reach the server before the next

    async def flush_held(self):
        while self.held:
            oldest = min(m for _, _, m in self.held)
            now = mono()
            if now - self.last_arrival < self.a.window and now - oldest < self.a.window_max:
                await asyncio.sleep(min(self.a.window - (now - self.last_arrival),
                                        self.a.window_max - (now - oldest)) + 0.001)
                continue
            batch, self.held = sorted(self.held, key=lambda x: x[0]), []
            self.dispatches += 1
            for i, (_, fut, _) in enumerate(batch):
                fut.set_result((i, self.dispatches, mono(), "window"))
                await asyncio.sleep(self.a.spacing)  # let this request reach the server before the next

    async def preprefill(self, request):
        m_in, wall_in = mono(), time.time()
        b = await request.json()
        tmpl = self.last.get((b["sim"], b["agent"]))
        if tmpl is None:
            return web.json_response({"ok": False, "why": "no earlier call"}, status=409)
        self.seq += 1
        req = {k: v for k, v in tmpl.items() if k not in ("messages", "seed", "rid", "priority")}
        req.update(messages=b["messages"], max_tokens=1,
                   rid=f"{b['sim']}.s{b['step']}.a{b['agent']}.pre.{self.seq}")
        status, out, t_send, t_recv = await self.forward("POST", "/v1/chat/completions",
                                                         json.dumps(req).encode())
        s = {"sim": b["sim"], "agent": b["agent"], "step": b["step"], "kind": "preprefill",
             "m_client_send": b.get("m_client_send")}
        self.record(s, self.seq, req, status, out, m_in, wall_in, t_send, t_recv,
                    self.inflight.get(b["sim"], 0), None)
        return web.json_response({"ok": status == 200})

    async def schedule(self, request):
        m_in = mono()
        b = await request.json()
        fwd = {k: b.get(k) for k in ("sim", "step", "agents", "key_sim", "horizon")}
        status, out, t_send, t_recv = await self.forward("POST", "/mw/prefetch",
                                                         json.dumps(fwd).encode())
        if "hints" not in self.files:
            self.files["hints"] = open(os.path.join(self.a.out, "prefetch_hints.jsonl"), "a")
        f = self.files["hints"]
        f.write(json.dumps({**fwd, "n": len(fwd["agents"] or []), "status": status,
                            "m_in": m_in, "m_up_send": t_send, "m_up_recv": t_recv,
                            "m_client_send": b.get("m_client_send"), "wall": time.time(),
                            "response": out.decode(errors="replace")[:200]}) + "\n")
        f.flush()
        return web.json_response({"ok": status == 200, "status": status})

    def record(self, s, seq, req, status, out, m_in, wall_in, t_send, t_recv, n_inflight,
               retry, upstream_ids=None, hold=None, memo=None):
        try:
            resp = json.loads(out)
        except ValueError:
            resp = {"raw": out.decode(errors="replace")}
        msg = ((resp.get("choices") or [{}])[0].get("message") or {}) \
            if isinstance(resp, dict) else {}
        rec = {**s, "seq": seq, "rid": req.get("rid"), "seed": req.get("seed"),
               "priority": req.get("priority"), "inflight_at_arrival": n_inflight,
               "m_in": m_in, "wall_in": wall_in, "m_up_send": t_send, "m_up_recv": t_recv,
               "m_out": mono(), "retry_count": retry, "status": status,
               "reasoning": msg.get("reasoning_content"), "usage": resp.get("usage"),
               "upstream_tool_call_ids": upstream_ids, **(hold or {"dispatch": "fcfs"}),
               **(memo or {"memo": None}),
               "request": req, "response": resp}
        f = self.sink(s["sim"])
        f.write(json.dumps(rec) + "\n")
        f.flush()

    async def config(self, request):
        """POST /mw/config {"priority": "none"|"barrier", "dispatch": "fcfs"|"agent"}: per-arm proxy settings."""
        b = await request.json()
        if "priority" in b:
            self.a.priority = b["priority"]
        if b.get("memo") in ("on", "off"):
            self.a.memo = b["memo"]
            self.memo_done.clear()  # each item starts cold, so items stay comparable
            with open(os.path.join(self.a.out, "memo_stats.jsonl"), "a") as f:
                f.write(json.dumps({"m": mono(), "wall": time.time(), "memo": b["memo"], **self.memo_stats}) + "\n")
            self.memo_stats = {k: 0 for k in self.memo_stats}
        if b.get("dispatch") in ("fcfs", "agent"):
            self.a.dispatch = b["dispatch"]
            for ek in list(self.expect):  # a new item starts: drop the last one's expectations
                await self.release(ek, "reset")
            self.released.clear()
        with open(os.path.join(self.a.out, "proxy_config_changes.jsonl"), "a") as f:
            f.write(json.dumps({"m": mono(), "wall": time.time(), **b}) + "\n")
        return web.json_response({"priority": self.a.priority, "dispatch": self.a.dispatch,
                                  "memo": getattr(self.a, "memo", "off")})

    async def passthrough(self, request):
        status, out, _, _ = await self.forward(request.method, request.path_qs,
                                               await request.read())
        return web.Response(body=out, status=status)

    async def poll_metrics(self):
        path = os.path.join(self.a.out, "metrics.csv")
        first = not os.path.exists(path)
        with open(path, "a") as f:
            if first:
                f.write("mono,wall," + ",".join(METRICS) + "\n")
            dumped = False
            while True:
                try:
                    async with self.http.get(self.a.upstream + "/metrics") as r:
                        text = await r.text()
                    if not dumped:
                        with open(os.path.join(self.a.out, "metrics_first_dump.txt"), "w") as g:
                            g.write(text)
                        dumped = True
                    vals = {}
                    for line in text.splitlines():
                        if line.startswith("#"):
                            continue
                        name = line.split("{")[0].split(" ")[0]
                        if name in METRICS:
                            vals[name] = vals.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
                    f.write(f"{mono():.4f},{time.time():.4f}," +
                            ",".join(str(vals.get(m, "")) for m in METRICS) + "\n")
                    f.flush()
                except Exception as e:  # noqa: BLE001  (server not up yet, or a failed scrape)
                    f.write(f"{mono():.4f},{time.time():.4f},error:{type(e).__name__}\n")
                await asyncio.sleep(self.a.poll)


def main():
    args = parse_args()
    proxy = Proxy(args)
    app = web.Application(client_max_size=256 * 2**20)
    app.on_startup.append(proxy.start)
    app.on_cleanup.append(proxy.stop)
    app.router.add_post("/v1/chat/completions", proxy.chat)
    app.router.add_post("/mw/preprefill", proxy.preprefill)
    app.router.add_post("/mw/config", proxy.config)
    app.router.add_post("/mw/expect", proxy.expect_step)
    app.router.add_post("/mw/schedule", proxy.schedule)
    app.router.add_route("*", "/{tail:.*}", proxy.passthrough)
    # MW_PROXY_BACKLOG: the listen queue (aiohttp's default 128 when unset). At a step's start every agent of every
    # live branch connects at once (about 2,000 connections for 63 branches); in a gVisor sandbox (Modal) connections
    # past the queue are reset, the client's call fails ("Connection error.") and the agent skips its action.
    backlog = int(os.environ.get("MW_PROXY_BACKLOG", "128"))
    print(f"proxy: port {args.port}, listen backlog {backlog}", flush=True)   # to proxy.log
    web.run_app(app, host="127.0.0.1", port=args.port, print=None, backlog=backlog)


if __name__ == "__main__":
    main()

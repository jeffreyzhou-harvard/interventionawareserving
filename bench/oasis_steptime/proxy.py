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
Polls /metrics every --poll seconds into <out>/metrics.csv (R4.1).

Usage: python proxy.py --upstream http://127.0.0.1:30000 --port 30010 --out DIR
"""
import argparse
import asyncio
import hashlib
import json
import os
import time

from aiohttp import ClientSession, ClientTimeout, TCPConnector, web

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

    async def forward(self, method, path, body):
        t_send = mono()
        async with self.http.request(method, self.a.upstream + path, data=body,
                                     headers={"Content-Type": "application/json"}) as r:
            out = await r.read()
            status = r.status
        return status, out, t_send, mono()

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
        try:
            status, out, t_send, t_recv = await self.forward(
                "POST", "/v1/chat/completions", json.dumps(req).encode())
        finally:
            self.inflight[s["sim"]] -= 1
        upstream_ids = None
        if status == 200 and s["kind"] == "call" and s["rng_key"] is not None:
            out, upstream_ids = rekey_tool_calls(out, s)
        self.record(s, seq, req, status, out, m_in, wall_in, t_send, t_recv, n_inflight,
                    request.headers.get("x-stainless-retry-count"), upstream_ids)
        return web.Response(body=out, status=status, content_type="application/json")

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
               retry, upstream_ids=None):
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
               "upstream_tool_call_ids": upstream_ids,
               "request": req, "response": resp}
        f = self.sink(s["sim"])
        f.write(json.dumps(rec) + "\n")
        f.flush()

    async def config(self, request):
        """POST /mw/config {"priority": "none"|"barrier"}: per-arm proxy settings."""
        b = await request.json()
        if "priority" in b:
            self.a.priority = b["priority"]
        with open(os.path.join(self.a.out, "proxy_config_changes.jsonl"), "a") as f:
            f.write(json.dumps({"m": mono(), "wall": time.time(), **b}) + "\n")
        return web.json_response({"priority": self.a.priority})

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
    app.router.add_post("/mw/schedule", proxy.schedule)
    app.router.add_route("*", "/{tail:.*}", proxy.passthrough)
    web.run_app(app, host="127.0.0.1", port=args.port, print=None)


if __name__ == "__main__":
    main()

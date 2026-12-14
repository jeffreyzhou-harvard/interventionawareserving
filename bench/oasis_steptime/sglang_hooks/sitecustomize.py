"""Loaded by every Python process of the SGLang server when this directory is on PYTHONPATH
and MW_SGL_HOOK_DIR is set (orchestrate.py does both, for the server only).

Records the scheduling policy SGLang actually applies (cross-branch X1.5): with
--schedule-policy lpm, SchedulePolicy._determine_active_policy falls back to FCFS whenever
more than 128 requests wait (sglang 0.5.10 schedule_policy.py:161), and nothing logs it.
Writes one line per second per scheduler process to $MW_SGL_HOOK_DIR/policy_<pid>.jsonl:
the configured policy, how many calls returned each active policy, and the largest
waiting-queue length seen.

Also restores the per-request scheduler times in the reply meta_info and the
--export-metrics-to-file records (queue_time, forward_entry_time, prefill_finished_time,
prefill_waiting/launch_latency; found in timing pilot 56900853). SchedulerReqTimeStats
pickles its times only when its enable_metrics is set (req_time_stats.py __getstate__), but
__setstate__ does not restore that flag, and the stats travel scheduler -> detokenizer ->
tokenizer: the detokenizer's copy re-pickles as {}, so the tokenizer saw queue_time 0.0 and
inference_time = finished_time - 0. The patch sets the flag on unpickling a non-empty state.

KV-cache pressure (cross-branch X1.3 at K = 8 and later steps; Michelle 2026-11-01: track
what happens when the KV pool overflows), to $MW_SGL_HOOK_DIR/kv_<pid>.jsonl:
  "retract"  one line per ScheduleBatch.retract_decode that retracted or aborted anything: per
             request rid, prompt and output length (the tokens it must prefill again), its
             retraction count; new_token_ratio before and after; pool state before and after.
  "evict"    one line per second with RadixCache.evict calls: tokens asked for and freed, nodes,
             freed tokens by node depth (tokens from the root: shared prompt vs an agent's tail)
             and by idle age, and up to 16 sample nodes (depth, length, age, hit count).
  "admit"    one line per second with PrefillAdder.add_one_req calls: results by kind
             (CONTINUE, NO_TOKEN = no KV room, OTHER), the distinct rids refused for lack of room,
             the least room seen at a refusal, the running batch size and new_token_ratio.
  "pool"     with every evict/admit line: pool size, free, evictable (cached, unreferenced) and
             protected (in use by running requests) tokens.
Every scheduler process also writes "loaded" once, naming the patched classes, so the probe can
tell a hook that loaded but saw no pressure from one that never loaded.

MW_SGL_NO_OUTPUT_INSERT=1 (2026-11-06, docs/oasis_rumour_and_determinism.md): keeps generated
tokens out of the radix cache. In deterministic mode (SGLang 0.5.10 and 0.5.23) KV written by the
decode kernel is not interchangeable with KV the prefill kernel writes for the same token, and a
finished request's outputs are inserted into the tree, so a later prompt whose cache hit extends
into a previous reply gets different logits than a cold prefill (cache_invariance.py). 0.5.10 has
`CacheInitParams.disable_finished_insert` for exactly this, unwired (removed in 0.5.21, so on
0.5.21+ this hook warns and does nothing); this sets it on every RadixCache, so only prefilled prompts are cached (the next step then recomputes the previous
reply, ~200 tokens of a ~15k prompt). Logged as "RadixCache.disable_finished_insert" in "loaded".

--radix-eviction-policy accepts fifo, mru, filo and priority as well (2026-11-07, eviction experiments in
docs/oasis_rumour_and_determinism.md): 0.5.10's CLI lists only lru/lfu/slru (server_args.py
RADIX_EVICTION_POLICY_CHOICES) while RadixCache maps all seven names to a strategy (radix_cache.py), and
server_args.py offers add_radix_eviction_policy_choices for extending the list; _patch_server_args calls
it. A version whose cache does not know the name fails at start-up with "Unknown eviction policy".

MW_SGL_PREFETCH=queue|hints|both (2026-11-20, docs/kv_host_prefetch.md): schedule-aware host -> device
prefetch for --enable-hierarchical-cache, in mw_prefetch.py next to this file. Patches the Scheduler
(hint intake, admission, run_batch, idle loop), HiRadixCache.init_load_back (counts the copies still
made at admission) and the HTTP server (POST /mw/prefetch, the client's next-step schedule). Off
unless the variable is set; logs to $MW_SGL_HOOK_DIR/prefetch_<pid>.jsonl.

MW_SGL_EVICT=schedule (2026-11-22, docs/kv_host_prefetch.md "Schedule-aware eviction"): replaces the
tree cache's LRU eviction strategy with one that evicts the prefix whose next use is furthest away,
from the agent schedule (hints, else arrival order). Also in mw_prefetch.py; patches the same Scheduler
and HTTP hooks plus RadixCache.cache_(un)finished_req and _split_node (tag nodes with their agent).
Works with or without --enable-hierarchical-cache and with any MW_SGL_PREFETCH mode.

MW_SGL_LOAD_WAIT_FORWARD=1 (2026-11-28, docs/reviews/2026-11-27-systems-review.md section 3): stock HiCache load-back
(HiCacheController.start_loading) makes its copy stream wait only on the scheduler stream. Under the overlap
scheduler the batch launched last may still be running on forward_stream, and with MW_SGL_NO_OUTPUT_INSERT a
finished request's slots (including the one that batch still writes for the request's extra overlap step) are
freed and can be handed to a load-back, whose host -> device copy that batch then overwrites. Pilot 63714890 saw
host-loaded prefixes that were not bit-exact. This makes the load stream also wait for everything queued on the
scheduler's forward_stream (the same wait mw_prefetch.py's own copies do). Logged as
"HiCacheController.start_loading(wait forward)" in "loaded"; counts in kv_<pid>.jsonl as "load_wait_forward".

MW_SGL_SEEDED_SAMPLING=1 (2026-12-14, Michelle: "Can we make the same seed work on SGLang without deterministic
mode?"): per-request seeds without --enable-deterministic-inference (see _patch_seeded_sampling). Pair it with
--sampling-backend pytorch. Same seed and same logits give the same token; without batch-invariant kernels the
logits for one prompt still move slightly with the batch, so a near-tie can flip. Logged as
"SamplingBatchInfo.from_schedule_batch(seeded sampling)" in "loaded"; counts as "seeded_sampling".
"""
import os
import sys

_DIR = os.environ.get("MW_SGL_HOOK_DIR")

if _DIR:
    import importlib.abc
    import importlib.util
    import json
    import time

    def _patch_policy(mod):
        cls = getattr(mod, "SchedulePolicy", None)
        if cls is None or not hasattr(cls, "_determine_active_policy"):
            return
        orig = cls._determine_active_policy
        st = {"t": time.time(), "counts": {}, "max_queue": 0, "f": None}

        def wrapped(self, waiting_queue):
            p = orig(self, waiting_queue)
            k = str(getattr(p, "value", p))
            st["counts"][k] = st["counts"].get(k, 0) + 1
            st["max_queue"] = max(st["max_queue"], len(waiting_queue))
            now = time.time()
            if now - st["t"] >= 1.0:
                if st["f"] is None:
                    os.makedirs(_DIR, exist_ok=True)
                    st["f"] = open(os.path.join(_DIR, f"policy_{os.getpid()}.jsonl"), "a")
                st["f"].write(json.dumps({"wall": now, "configured": str(getattr(
                    self.policy, "value", self.policy)), "active_counts": st["counts"],
                    "max_queue": st["max_queue"]}) + "\n")
                st["f"].flush()
                st.update(t=now, counts={}, max_queue=0)
            return p
        cls._determine_active_policy = wrapped
        _loaded("SchedulePolicy._determine_active_policy")

    def _patch_time_stats(mod):
        cls = getattr(mod, "SchedulerReqTimeStats", None)
        if cls is None or "__setstate__" not in vars(mod.ReqTimeStatsBase):
            return
        orig = mod.ReqTimeStatsBase.__setstate__

        def setstate(self, state):
            orig(self, state)
            if state:  # the scheduler pickles a non-empty state only with metrics on
                self.enable_metrics = True
        cls.__setstate__ = setstate

    _kv = {"f": None, "evict": None, "admit": None, "t": 0.0, "pool": None, "loaded": [],
           "capture": None}

    def _kv_write(rec):
        if _kv["f"] is None:
            os.makedirs(_DIR, exist_ok=True)
            _kv["f"] = open(os.path.join(_DIR, f"kv_{os.getpid()}.jsonl"), "a")
        rec["wall"] = time.time()
        _kv["f"].write(json.dumps(rec) + "\n")
        _kv["f"].flush()

    def _pool(tree, alloc=None):
        """Token-pool state from a tree cache (and its allocator)."""
        alloc = alloc or getattr(tree, "token_to_kv_pool_allocator", None)
        out = {}
        for k, f in (("free", lambda: alloc.available_size()), ("size", lambda: alloc.size),
                     ("evictable", lambda: tree.evictable_size()),
                     ("protected", lambda: tree.protected_size())):
            try:
                out[k] = int(f())
            except Exception:  # noqa: BLE001
                out[k] = None
        return out

    def _kv_tick(tree=None):
        """Flushes the per-second evict/admit aggregates."""
        if tree is not None:
            _kv["pool"] = tree
        now = time.time()
        if now - _kv["t"] < 1.0:
            return
        _kv["t"] = now
        pool = _pool(_kv["pool"]) if _kv["pool"] is not None else None
        for kind in ("evict", "admit"):
            agg = _kv[kind]
            if agg:
                if "rids_refused" in agg:
                    agg["rids_refused"] = sorted(agg["rids_refused"])[:200]
                _kv_write({"kind": kind, **agg, "pool": pool})
                _kv[kind] = None

    def _kv_flush():
        _kv["t"] = 0.0
        _kv_tick()

    import atexit
    atexit.register(_kv_flush)  # a SIGKILLed server can lose its last second of aggregates

    def _loaded(name):
        _kv["loaded"].append(name)
        _kv_write({"kind": "loaded", "patched": _kv["loaded"]})

    def _patch_no_output_insert(mod):
        cls = getattr(mod, "RadixCache", None)
        if cls is None or os.environ.get("MW_SGL_NO_OUTPUT_INSERT") != "1":
            return
        orig_init = cls.__init__

        def __init__(self, *args, **kw):
            orig_init(self, *args, **kw)
            if not hasattr(self, "disable_finished_insert"):
                sys.stderr.write("mw sglang hook: this RadixCache has no disable_finished_insert; "
                                 "generated tokens stay cached\n")
                return
            self.disable_finished_insert = True
        cls.__init__ = __init__
        _loaded("RadixCache.disable_finished_insert")

    def _patch_evict(mod):
        _patch_no_output_insert(mod)
        cls = getattr(mod, "RadixCache", None)
        if cls is None or not hasattr(cls, "evict") or not hasattr(cls, "_delete_leaf"):
            return
        orig, orig_delete = cls.evict, cls._delete_leaf

        def _delete_leaf(self, node):
            cap = _kv.get("capture")
            if cap is not None:  # inside evict: record the node before it leaves the tree
                try:
                    depth, p = 0, node.parent
                    while p is not None and p is not self.root_node:
                        depth += len(p.key)
                        p = p.parent
                    cap.append((depth, len(node.key), time.monotonic() -
                                getattr(node, "last_access_time", time.monotonic()),
                                getattr(node, "hit_count", None)))
                except Exception:  # noqa: BLE001
                    pass
            return orig_delete(self, node)

        def evict(self, params):
            _kv["capture"] = []
            try:
                res = orig(self, params)
            finally:
                gone, _kv["capture"] = _kv["capture"], None
            try:
                agg = _kv["evict"] or {"calls": 0, "asked": 0, "freed": 0, "nodes": 0,
                                       "by_depth": {}, "by_age": {}, "samples": []}
                agg["calls"] += 1
                agg["asked"] += int(getattr(params, "num_tokens", 0) or 0)
                agg["freed"] += int(getattr(res, "num_tokens_evicted", 0) or 0)
                for depth, ln, age, hits in gone:
                    db = ("0-1k" if depth < 1024 else "1-4k" if depth < 4096 else
                          "4-8k" if depth < 8192 else "8k+")
                    ab = "<1s" if age < 1 else "1-10s" if age < 10 else "10-60s" if age < 60 else "60s+"
                    agg["by_depth"][db] = agg["by_depth"].get(db, 0) + ln
                    agg["by_age"][ab] = agg["by_age"].get(ab, 0) + ln
                    agg["nodes"] += 1
                    if len(agg["samples"]) < 16:
                        agg["samples"].append({"depth": depth, "len": ln, "age_s": round(age, 2),
                                               "hits": hits})
                _kv["evict"] = agg
                _kv_tick(self)
            except Exception as e:  # noqa: BLE001  never break the server
                sys.stderr.write(f"mw sglang hook (evict): {e!r}\n")
            return res
        cls._delete_leaf, cls.evict = _delete_leaf, evict
        _loaded("RadixCache.evict")

    def _patch_retract(mod):
        cls = getattr(mod, "ScheduleBatch", None)
        if cls is None or not hasattr(cls, "retract_decode"):
            return
        orig = cls.retract_decode

        def retract_decode(self, server_args, *args, **kw):
            try:
                pool0 = _pool(self.tree_cache, self.token_to_kv_pool_allocator)
                n0 = len(self.reqs)
            except Exception:  # noqa: BLE001
                pool0, n0 = None, None
            out = orig(self, server_args, *args, **kw)
            try:
                retracted, ratio, aborted = (list(out) + [None, None, None])[:3]
                if retracted or aborted:
                    def info(r):
                        return {"rid": getattr(r, "rid", None),
                                "input_len": len(getattr(r, "origin_input_ids", []) or []),
                                "output_len": len(getattr(r, "output_ids", []) or []),
                                "retraction_count": getattr(r, "retraction_count", None)}
                    _kv_flush()  # the aggregates leading up to it land first
                    _kv_write({"kind": "retract", "running_before": n0,
                               "retracted": [info(r) for r in retracted or []],
                               "aborted": [info(r) for r in aborted or []],
                               "new_token_ratio_after": ratio,
                               "pool_before": pool0,
                               "pool_after": _pool(self.tree_cache,
                                                   self.token_to_kv_pool_allocator)})
            except Exception as e:  # noqa: BLE001
                sys.stderr.write(f"mw sglang hook (retract): {e!r}\n")
            return out
        cls.retract_decode = retract_decode
        _loaded("ScheduleBatch.retract_decode")

    def _patch_admit(mod):
        cls, res_enum = getattr(mod, "PrefillAdder", None), getattr(mod, "AddReqResult", None)
        if cls is None or res_enum is None or not hasattr(cls, "add_one_req"):
            return
        orig = cls.add_one_req

        def add_one_req(self, req, *args, **kw):
            res = orig(self, req, *args, **kw)
            try:
                agg = _kv["admit"] or {"calls": 0, "results": {}, "rids_refused": set(),
                                       "least_room_at_refusal": None, "running_bs_max": 0,
                                       "new_token_ratio": None}
                k = getattr(res, "name", str(res))
                agg["calls"] += 1
                agg["results"][k] = agg["results"].get(k, 0) + 1
                if res is res_enum.NO_TOKEN:
                    agg["rids_refused"].add(getattr(req, "rid", None))
                    room = self.rem_total_tokens
                    room = room() if callable(room) else room
                    lr = agg["least_room_at_refusal"]
                    agg["least_room_at_refusal"] = room if lr is None else min(lr, room)
                agg["running_bs_max"] = max(agg["running_bs_max"],
                                            self.running_batch.batch_size()
                                            if self.running_batch is not None else 0)
                agg["new_token_ratio"] = self.new_token_ratio
                _kv["admit"] = agg
                _kv_tick(self.tree_cache)
            except Exception as e:  # noqa: BLE001
                sys.stderr.write(f"mw sglang hook (admit): {e!r}\n")
            return res
        cls.add_one_req = add_one_req
        _loaded("PrefillAdder.add_one_req")

    def _patch_hicache(mod):
        """Per-second HiCache traffic (kind "hicache" in kv_<pid>.jsonl; 2026-11-25, systems figures).
        HiRadixCache overrides evict, so the RadixCache.evict record above never sees it. Counts, in
        tokens: backed up device -> host (write_backup, the write-through copies), demoted (device
        copy dropped, host copy kept), dropped (no host copy: must be recomputed), host-evicted
        (host copy freed), loaded back host -> device by the stock path (load_s: time inside load_back,
        i.e. allocation and enqueue; the copy runs on its own stream; mw_prefetch.py logs its own loads),
        and the device and host pool state when the record is written. A record covers the events
        between m_first and m_last (monotonic); it is written at the first event at least 1 s after
        the previous record, so an idle gap never smears counts across it."""
        cls = getattr(mod, "HiRadixCache", None)
        if cls is None:
            return
        st = {"agg": None, "t": 0.0}

        def agg():
            if st["agg"] is None:
                st["agg"] = {"backup_calls": 0, "backup_tokens": 0, "backup_failed": 0,
                             "demoted_tokens": 0, "dropped_tokens": 0, "host_evict_calls": 0,
                             "host_evicted_tokens": 0, "load_calls": 0, "load_tokens": 0,
                             "load_s": 0.0, "load_skipped": 0, "evict_calls": 0, "evict_s": 0.0}
            return st["agg"]

        def tick(tree):
            g = st["agg"]
            if g is not None:   # events can sit in the aggregate through an idle gap: keep their span
                m = time.monotonic()
                g.setdefault("m_first", m)
                g["m_last"] = m
            now = time.time()
            if st["agg"] is None or now - st["t"] < 1.0:
                return
            st["t"] = now
            host = {}
            try:
                hp = tree.cache_controller.mem_pool_host
                host = {"size": int(hp.size), "free": int(hp.available_size())}
            except Exception:  # noqa: BLE001
                pass
            rec, st["agg"] = st["agg"], None
            rec["load_s"] = round(rec["load_s"], 6)
            rec["evict_s"] = round(rec["evict_s"], 6)
            _kv_write({"kind": "hicache", **rec, "pool": _pool(tree),
                       "host_pool": host})

        def wrap(name, fn):
            orig = getattr(cls, name, None)
            if orig is None:
                return
            def w(self, *a, **kw):
                return fn(orig, self, *a, **kw)
            setattr(cls, name, w)
            _loaded(f"HiRadixCache.{name} (mw hicache counters)")

        def write_backup(orig, self, node, *a, **kw):
            n = orig(self, node, *a, **kw)
            try:
                g = agg()
                g["backup_calls"] += 1
                g["backup_tokens"] += int(n or 0)
                g["backup_failed"] += 0 if n else 1
                tick(self)
            except Exception:  # noqa: BLE001
                pass
            return n

        def counted(key):
            def f(orig, self, *a, **kw):
                n = orig(self, *a, **kw)
                try:
                    agg()[key] += int(n or 0)
                except Exception:  # noqa: BLE001
                    pass
                return n
            return f

        def evict_host(orig, self, num_tokens, *a, **kw):
            try:
                hp = self.cache_controller.mem_pool_host
                f0 = hp.available_size()
            except Exception:  # noqa: BLE001
                hp = None
            out = orig(self, num_tokens, *a, **kw)
            try:
                g = agg()
                g["host_evict_calls"] += 1
                if hp is not None:
                    g["host_evicted_tokens"] += int(hp.available_size() - f0)
                tick(self)
            except Exception:  # noqa: BLE001
                pass
            return out

        def load_back(orig, self, *a, **kw):
            t = time.perf_counter()
            out = orig(self, *a, **kw)
            try:
                g = agg()
                g["load_calls"] += 1
                if out is None:
                    g["load_skipped"] += 1
                else:
                    g["load_tokens"] += len(out)
                    g["load_s"] += time.perf_counter() - t
                tick(self)
            except Exception:  # noqa: BLE001
                pass
            return out

        def evict(orig, self, *a, **kw):
            t = time.perf_counter()
            out = orig(self, *a, **kw)
            try:
                g = agg()
                g["evict_calls"] += 1
                g["evict_s"] += time.perf_counter() - t
                tick(self)
            except Exception:  # noqa: BLE001
                pass
            return out

        wrap("write_backup", write_backup)
        wrap("_evict_backuped", counted("demoted_tokens"))
        wrap("_evict_regular", counted("dropped_tokens"))
        wrap("evict_host", evict_host)
        wrap("load_back", load_back)
        wrap("evict", evict)

    def _patch_schedule_policy(mod):
        _patch_policy(mod)
        _patch_admit(mod)

    def _patch_server_args(mod):
        """Let --radix-eviction-policy take every name RadixCache implements, not only the three the
        CLI lists (see the module docstring)."""
        add = getattr(mod, "add_radix_eviction_policy_choices", None)
        have = getattr(mod, "RADIX_EVICTION_POLICY_CHOICES", None)
        if add is None or have is None:
            return
        extra = [p for p in ("fifo", "mru", "filo", "priority") if p not in have]
        if extra:
            add(extra)

    _LWF = {"n": 0, "fwd": None}

    def _patch_cache_controller(mod):
        cls = getattr(mod, "HiCacheController", None)
        if cls is None or os.environ.get("MW_SGL_LOAD_WAIT_FORWARD") != "1":
            return
        orig = cls.start_loading

        def start_loading(self, *a, **kw):
            fs = _LWF["fwd"]
            if self.load_queue and fs is not None:
                self.load_stream.wait_stream(fs)  # after the batch still in flight, not only the scheduler stream
                _LWF["n"] += 1
                if _LWF["n"] in (1, 10, 100, 1000) or _LWF["n"] % 10000 == 0:
                    _kv_write({"kind": "load_wait_forward", "n": _LWF["n"]})
            return orig(self, *a, **kw)
        cls.start_loading = start_loading
        _loaded("HiCacheController.start_loading(wait forward)")

    def _patch_scheduler_fwd(mod):
        cls = getattr(mod, "Scheduler", None)
        if cls is None or os.environ.get("MW_SGL_LOAD_WAIT_FORWARD") != "1":
            return
        orig = cls.get_next_batch_to_run

        def get_next_batch_to_run(self, *a, **kw):
            if _LWF["fwd"] is None:
                _LWF["fwd"] = getattr(self, "forward_stream", None)
            return orig(self, *a, **kw)
        cls.get_next_batch_to_run = get_next_batch_to_run
        _loaded("Scheduler.get_next_batch_to_run(forward stream for load-back)")

    _SEED = {"n": 0}

    def _patch_seeded_sampling(mod):
        """MW_SGL_SEEDED_SAMPLING=1: per-request seeds on a normal (non-deterministic) server. SGLang 0.5.10 builds
        SamplingBatchInfo.sampling_seed only under --enable-deterministic-inference, which also turns on the slow
        batch-invariant kernels. This fills it in the same way (the request's seed, else 42) when SGLang left it
        empty; the sampler then draws each token with multinomial_with_seed (Gumbel noise hashed from seed,
        position and token id). Needs --sampling-backend pytorch for top-k/top-p requests: the flashinfer sampler
        refuses a seed. Every SamplingBatchInfo is built here (scheduler, ScheduleBatch, disaggregation decode), so
        filter/merge always see seeds on both sides."""
        cls = getattr(mod, "SamplingBatchInfo", None)
        if cls is None or os.environ.get("MW_SGL_SEEDED_SAMPLING") != "1":
            return
        import torch
        orig = cls.from_schedule_batch.__func__

        def from_schedule_batch(klass, batch, vocab_size):
            info = orig(klass, batch, vocab_size)
            if info.sampling_seed is None:
                info.sampling_seed = torch.tensor(
                    [r.sampling_params.sampling_seed if r.sampling_params.sampling_seed is not None else 42
                     for r in batch.reqs], dtype=torch.int64, device=batch.device)
                _SEED["n"] += 1
                if _SEED["n"] in (1, 10, 100, 1000) or _SEED["n"] % 10000 == 0:
                    _kv_write({"kind": "seeded_sampling", "n": _SEED["n"]})
            return info
        cls.from_schedule_batch = classmethod(from_schedule_batch)
        _loaded("SamplingBatchInfo.from_schedule_batch(seeded sampling)")

    _PATCHES = {"sglang.srt.server_args": _patch_server_args,
                "sglang.srt.sampling.sampling_batch_info": _patch_seeded_sampling,
                "sglang.srt.managers.cache_controller": _patch_cache_controller,
                "sglang.srt.managers.schedule_policy": _patch_schedule_policy,
                "sglang.srt.observability.req_time_stats": _patch_time_stats,
                "sglang.srt.mem_cache.radix_cache": _patch_evict,
                "sglang.srt.managers.schedule_batch": _patch_retract,
                "sglang.srt.mem_cache.hiradix_cache": _patch_hicache}

    def _chain(first, second):
        def patch(mod):
            first(mod)
            second(mod)
        return patch

    if os.environ.get("MW_SGL_PREFETCH") or os.environ.get("MW_SGL_EVICT"):
        def _prefetch_patch(name):
            def patch(mod):
                import mw_prefetch  # this directory is on PYTHONPATH
                getattr(mw_prefetch, name)(mod, _loaded)
            return patch
        _PATCHES.update({
            "sglang.srt.managers.scheduler": _chain(_patch_scheduler_fwd, _prefetch_patch("patch_scheduler")),
            "sglang.srt.mem_cache.hiradix_cache": _chain(_PATCHES["sglang.srt.mem_cache.hiradix_cache"],
                                                         _prefetch_patch("patch_hiradix")),
            "sglang.srt.entrypoints.http_server": _prefetch_patch("patch_http_server")})
    _PATCHES.setdefault("sglang.srt.managers.scheduler", _patch_scheduler_fwd)
    if os.environ.get("MW_SGL_EVICT"):
        _PATCHES["sglang.srt.mem_cache.radix_cache"] = _chain(
            _PATCHES["sglang.srt.mem_cache.radix_cache"], _prefetch_patch("patch_radix"))

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            patch = _PATCHES.pop(name, None)
            if patch is None:
                return None
            sys.meta_path.remove(self)  # find the real spec without recursing into us
            try:
                spec = importlib.util.find_spec(name)
            finally:
                if _PATCHES:
                    sys.meta_path.insert(0, self)
            if spec is None or spec.loader is None:
                return spec
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                try:
                    patch(module)
                except Exception as e:  # noqa: BLE001  never break the server
                    sys.stderr.write(f"mw sglang hook: {e!r}\n")
            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())

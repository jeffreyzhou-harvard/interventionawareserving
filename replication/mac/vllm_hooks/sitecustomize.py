"""Per-request server records for vLLM 0.8.5 (V1 engine). Timing and counts only.

Put this directory on the vLLM server's PYTHONPATH and set VLLM_REQ_LOG_DIR. Python imports
sitecustomize in every process, so the hooks reach both the API server and the engine core:

  vllm_req_front_<pid>.jsonl  (API-server process) one line per finished request:
      request_id (chatcmpl-<X-Request-Id>), prompt and generation tokens, finish reason,
      arrival_time (wall clock), queued/scheduled/first/last token times (engine monotonic clock)
  vllm_req_core_<pid>.jsonl   (engine-core process) one line per scheduling attempt:
      request_id, prompt tokens, prefix-cache hit (num_computed_tokens, in tokens, full blocks
      only), wall and monotonic time. A request listed twice was preempted and rescheduled.
  vllm_clock_<pid>.json       wall and monotonic time at start, to align the two clocks.

With MAC_KV_KEEP set, kv_keep.py also changes the order in which free KV blocks are taken (see its docstring).

vLLM 0.8.5 V1 has no per-request export of these (num_cached_tokens is not returned, and
OpenTelemetry tracing falls back to the V0 engine), hence the hooks. Any failure here is
swallowed so the server runs unchanged.
"""
import os

_DIR = os.environ.get("VLLM_REQ_LOG_DIR")

if _DIR:
    import importlib.abc
    import importlib.util
    import json
    import sys
    import threading
    import time

    _lock = threading.Lock()
    _files = {}

    def _write(kind, rec):
        try:
            with _lock:
                f = _files.get(kind)
                if f is None:
                    os.makedirs(_DIR, exist_ok=True)
                    pid = os.getpid()
                    f = _files[kind] = open(f"{_DIR}/vllm_req_{kind}_{pid}.jsonl", "a", buffering=1)
                    with open(f"{_DIR}/vllm_clock_{pid}.json", "w") as c:
                        json.dump({"pid": pid, "wall": time.time(), "mono": time.monotonic()}, c)
                f.write(json.dumps(rec) + "\n")
        except Exception:
            pass

    def _patch_output_processor(mod):
        orig = mod.OutputProcessor._update_stats_from_finished

        def wrapped(self, req_state, finish_reason, iteration_stats):
            try:
                st = req_state.stats
                _write("front", {
                    "request_id": req_state.request_id,
                    "prompt_tokens": len(req_state.prompt_token_ids),
                    "gen_tokens": st.num_generation_tokens if st else None,
                    "finish_reason": str(finish_reason),
                    "arrival_time": st.arrival_time if st else None,
                    "queued_ts": st.queued_ts if st else None,
                    "scheduled_ts": st.scheduled_ts if st else None,
                    "first_token_ts": st.first_token_ts if st else None,
                    "last_token_ts": st.last_token_ts if st else None,
                    "t_wall": time.time(), "t_mono": time.monotonic()})
            except Exception:
                pass
            return orig(self, req_state, finish_reason, iteration_stats)

        mod.OutputProcessor._update_stats_from_finished = wrapped

    def _patch_kv_manager(mod):
        orig = mod.KVCacheManager.get_computed_blocks

        def wrapped(self, request):
            out = orig(self, request)
            try:
                _write("core", {
                    "request_id": request.request_id,
                    "prompt_tokens": request.num_prompt_tokens,
                    "cached_tokens": out[1],
                    "t_wall": time.time(), "t_mono": time.monotonic()})
            except Exception:
                pass
            return out

        mod.KVCacheManager.get_computed_blocks = wrapped

    _TARGETS = {"vllm.v1.engine.output_processor": _patch_output_processor,
                "vllm.v1.core.kv_cache_manager": _patch_kv_manager}

    # MAC_KV_KEEP: an eviction order that keeps reusable prefixes (kv_keep.py). A bad setting is printed and
    # leaves vLLM unchanged; job.sh then stops on the missing status file.
    try:
        import kv_keep
        for _name, _fn in kv_keep.patches().items():
            _prev = _TARGETS.get(_name)
            _TARGETS[_name] = (lambda mod, a=_prev, b=_fn: (a(mod) if a else None, b(mod))[1])
    except Exception as _e:
        print(f"[vllm_hooks] kv_keep not installed: {_e!r}", file=sys.stderr)

    class _Loader(importlib.abc.Loader):
        def __init__(self, inner, patch):
            self.inner, self.patch = inner, patch

        def create_module(self, spec):
            return self.inner.create_module(spec)

        def exec_module(self, module):
            self.inner.exec_module(module)
            try:
                self.patch(module)
            except Exception:
                pass

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name not in _TARGETS:
                return None
            for finder in sys.meta_path:
                if finder is self:
                    continue
                spec = getattr(finder, "find_spec", lambda *a: None)(name, path, target)
                if spec is not None:
                    spec.loader = _Loader(spec.loader, _TARGETS[name])
                    return spec
            return None

    sys.meta_path.insert(0, _Finder())

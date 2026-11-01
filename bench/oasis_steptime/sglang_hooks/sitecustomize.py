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

    _PATCHES = {"sglang.srt.managers.schedule_policy": _patch_policy,
                "sglang.srt.observability.req_time_stats": _patch_time_stats}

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

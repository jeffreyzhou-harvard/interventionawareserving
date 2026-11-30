"""MW_SGL_LOAD_WAIT_FORWARD (sglang_hooks/sitecustomize.py): stock HiCache load-backs must wait for the forward
stream (review 2026-11-27, section 3). Runs the hook in a subprocess against fake SGLang modules."""
import json
import os
import subprocess
import sys
import textwrap

HOOKS = os.path.join(os.path.dirname(__file__), "..", "bench", "oasis_steptime", "sglang_hooks")

FAKE = {
    "sglang/__init__.py": "",
    "sglang/srt/__init__.py": "",
    "sglang/srt/managers/__init__.py": "",
    "sglang/srt/managers/cache_controller.py": """
        class HiCacheController:
            def __init__(self, stream):
                self.load_queue, self.load_stream, self.loads = [], stream, 0
            def start_loading(self):
                if not self.load_queue:
                    return -1
                self.loads += 1
                self.load_queue.clear()
                return 0
    """,
    "sglang/srt/managers/scheduler.py": """
        class Scheduler:
            def __init__(self, fwd):
                self.forward_stream = fwd
            def get_next_batch_to_run(self):
                return None
    """,
}

SCRIPT = """
import json
from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.managers.scheduler import Scheduler
class S:
    def __init__(self, name): self.name, self.waited = name, []
    def wait_stream(self, other): self.waited.append(other.name)
load, fwd = S("load"), S("forward")
cc = HiCacheController(load)
cc.load_queue.append(1); cc.start_loading()           # before the scheduler ran: nothing to wait on yet
Scheduler(fwd).get_next_batch_to_run()
cc.start_loading()                                     # empty queue: no wait
cc.load_queue.append(1); cc.start_loading()
print(json.dumps({"waited": load.waited, "loads": cc.loads}))
"""


def run(tmp_path, on):
    for rel, src in FAKE.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(src))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([os.path.abspath(HOOKS), str(tmp_path)]),
           "MW_SGL_HOOK_DIR": str(tmp_path / "hook")}
    env.pop("MW_SGL_LOAD_WAIT_FORWARD", None)
    if on:
        env["MW_SGL_LOAD_WAIT_FORWARD"] = "1"
    out = subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_load_back_waits_for_the_forward_stream(tmp_path):
    r = run(tmp_path, True)
    assert r == {"waited": ["forward"], "loads": 2}
    kv = [json.loads(x) for f in (tmp_path / "hook").glob("kv_*.jsonl") for x in open(f)]
    loaded = [x for x in kv if x.get("kind") == "loaded"][-1]["patched"]
    assert "HiCacheController.start_loading(wait forward)" in loaded


def test_off_by_default(tmp_path):
    assert run(tmp_path, False) == {"waited": [], "loads": 2}

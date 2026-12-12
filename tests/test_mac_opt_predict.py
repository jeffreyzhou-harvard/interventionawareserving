"""mac_opt_predict: parsing kv_policy_sim and server_load output, the time model, and a run on the committed results."""
import subprocess
import sys
from pathlib import Path

import pytest

MAC = Path(__file__).resolve().parents[1] / "replication" / "mac"
sys.path.insert(0, str(MAC))
import mac_opt_predict as mp  # noqa: E402

SIM = """== B20_full_b20bg0
  33837 calls, 85367070 prompt tokens, fixed openings 24.1% of them
  share of prompt tokens reused                      all    central_nodefense_r1  decentral_nodefense_r1
  measured                                          1.6%                    1.8%                    1.4%
  vllm @285k                                        1.6%                    1.8%                    1.4%
  keep-opening @954k                               22.4%                   22.8%                   22.2%
"""

LOAD = """== B20_full_b20bg0: 535 generated and 8391 prompt tokens/s, 23.0 requests in flight, KV max 0.44
   in flight  intervals  gen tok/s  per request  prompt tok/s    KV
    18-22          141        465         24.0          7079  0.19
    38-99          111        727         18.9         11242  0.35

time model over 3050 busy intervals: 18.0 ms per iteration + 0.065 ms per prompt token (mean error 12%)
"""


def test_parse_sim_reads_the_all_column(tmp_path):
    p = tmp_path / "sim.txt"
    p.write_text(SIM)
    got = mp.parse_sim(str(p))
    assert got["B20_full_b20bg0"]["vllm@285k"] == pytest.approx(0.016)
    assert got["B20_full_b20bg0"]["keep-opening@954k"] == pytest.approx(0.224)


def test_parse_load_reads_bands(tmp_path):
    p = tmp_path / "load.txt"
    p.write_text(LOAD)
    assert mp.parse_load(str(p)) == {"B20_full_b20bg0": [(18, 141, 465.0), (38, 111, 727.0)]}


def test_busy_follows_the_time_model():
    job = dict(prompt=1_000_000, gen=10_000, cached=0, running=10.0)
    # 1,000 iterations * 18 ms + 1e6 prompt tokens * 0.065 ms
    assert mp.busy(job) == pytest.approx(18.0 + 65.0)
    assert mp.busy(job, reuse_share=0.5) == pytest.approx(18.0 + 32.5)


@pytest.mark.skipif(not (MAC / "results" / "modal_full_b20b").exists(), reason="B20 results not in this checkout")
def test_runs_on_the_committed_results():
    out = subprocess.run([sys.executable, str(MAC / "mac_opt_predict.py")], capture_output=True, text=True, check=True)
    for section in ("== 1.", "== 2.", "== 3.", "== 4.", "== 5.", "== 6."):
        assert section in out.stdout

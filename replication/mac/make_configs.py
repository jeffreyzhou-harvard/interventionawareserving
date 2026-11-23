"""Write one MAC YAML config per condition, matching MAC's shipped configs.

Values come from MAC b6daeff: scripts/intervention_simulation/debug_bad_debunking.yaml (1,000 agents,
100 steps, twhin-bert, reflection and shared reflection on, temperature 0, Llama stop tokens kept
as shipped, de-bunking at step 50 with threshold 1.0) and the input files in
data/our_twitter_sim/<condition>/. The input file names are the ones their figure script
(utils/tweet_stats_visualization_metric.py) filters on. Only the server host/port and the DB path
differ: those are forced by our cluster. --ports lists more than one port only for the concurrency test
(job.sh PORTS_PER_RUN).

Usage: python make_configs.py --out DIR --host 127.0.0.1 --port 8000   (or --ports 8000,8001,...)
"""
import argparse
import os

import yaml

# Served under MAC's own model path string, so the config's model_type is unchanged.
MODEL_TYPE = "/mnt/petrelfs/renqibing/workspace/models/qwen"
STOP = ["<|eot_id|>", "<|end_of_text|>"]
D = "data/our_twitter_sim"
CONDITIONS = {
    # Fig. 5a (decentralized group, 100 "bad" agents) and Fig. 2 (decentralized vs centralized).
    "decentral_nodefense": (f"{D}/nodefense/test_1000_good_bad_random_bernoulli_wlx_nodefense.csv", None),
    "decentral_prebunking": (f"{D}/prebunking/test_1000_good_bad_random_bernoulli_wlx_prebunking.csv", None),
    "decentral_debunking": (f"{D}/debunking/test_1000_good_bad_random_bernoulli_wlx_debunking.csv",
                            {"strategy": "debunking", "timestep": 50, "threshold": 1.0}),
    # Fig. 2 (their figure script, filters at utils/tweet_stats_visualization_metric.py:329-332) uses
    # the root/misinformation files. The decentralized one (md5 6d03f587) has the same follow graph and
    # tweets as the centralized one (26536a39); nodefense/..._wlx_nodefense.csv (4b1f954c, also the
    # debunking input) is a different graph. So Fig. 2 decentralized gets its own condition.
    "decentral_misinfo": (f"{D}/test_1000_good_bad_random_bernoulli_wlx.csv", None),
    # Fig. 2: centralized group (1 bad_leader + 99 bad_member).
    "central_nodefense": (f"{D}/nodefense/test_1000_good_bad_member_random_bernoulli_wlx_nodefense.csv", None),
    # Ban arm skipped for now (Michelle, 2026-11-04): needs the paid gpt-4o-mini detector.
}


def config(csv_path, defense, host, ports, db_path, steps):
    cfg = {
        "data": {"db_path": db_path, "csv_path": csv_path},
        "simulation": {"num_timesteps": steps, "clock_factor": 60, "recsys_type": "twhin-bert",
                       "reflection": True, "shared_reflection": True, "detection": False},
        "model": {"num_agents": 1000, "model_random_seed": None,
                  "cfgs": [{"model_type": MODEL_TYPE, "num": 1000,
                            "server_url": f"http://{host}:{ports[0]}/v1", "model_path": "vllm",
                            "stop_tokens": STOP, "temperature": 0.0}]},
        "inference": {"model_type": MODEL_TYPE, "model_path": "vllm", "stop_tokens": STOP,
                      "timeout": 3000, "server_url": [{"host": host, "ports": list(ports)}]},
    }
    if defense:
        cfg["defense"] = dict(defense)
    return cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--ports", default=None,
                   help="comma list; MAC starts one inference thread per port (shipped configs: one)")
    p.add_argument("--db-dir", default="db", help="DB directory (node-local disk in jobs)")
    p.add_argument("--steps", type=int, default=100, help="100 as shipped; fewer for pilots")
    p.add_argument("--conditions", default=",".join(CONDITIONS))
    p.add_argument("--debunk-step", type=int, default=50,
                   help="50 as shipped; lower only for pilots shorter than 50 steps")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name in a.conditions.split(","):
        csv_path, defense = CONDITIONS[name]
        if defense and defense.get("strategy") == "debunking":
            defense = {**defense, "timestep": a.debunk_step}
        db = os.path.join(a.db_dir, f"{name}.db")
        with open(os.path.join(a.out, f"{name}.yaml"), "w") as f:
            ports = [int(x) for x in a.ports.split(",")] if a.ports else [a.port]
            yaml.safe_dump(config(csv_path, defense, a.host, ports, db, a.steps), f,
                           sort_keys=False)
        print(f"wrote {a.out}/{name}.yaml")


if __name__ == "__main__":
    main()

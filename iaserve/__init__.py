"""iaserve: intervention-aware serving for branched LLM agent simulations.

Layout
------
``iaserve.ids``      request tags shared by client, engine and analysis
``iaserve.overlap``  Track A: logging schema, overlap metrics, oracle chain simulation, CLI
``iaserve.sim``      Track C: simulator client/world/runner against an OpenAI-compatible server
``iaserve.sched``    Track C: branch scheduling policy + the engine's draft registry (re-exported)
``iaserve.bench``    evaluation harness skeleton (baselines, equality check, metrics)

The serving engine itself (SGLang fork with ScaleSim/KVFlow and our SIBLING speculative
algorithm) lives under ``engine/kvflow``.
"""

__version__ = "0.1.0"

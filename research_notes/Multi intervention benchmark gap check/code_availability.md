# Code and trace availability of candidate workloads and serving systems (state 2026-10-28)

Method: GitHub REST API (`gh api repos/...`) for licence, last push and stars, read on 2026-10-28. Shallow clones of each simulator repo, grepped for checkpoint/resume/snapshot, fork/branch/counterfactual, intervention, logprob, reasoning, and the LLM client (vllm, sglang, base_url, litellm). arXiv HTML and abstract pages grepped for code, data and trace links. Hugging Face dataset search API. "Last push" is GitHub `pushed_at`. Clone-based claims ("no hits") mean a grep found nothing. They are not proof of absence.

## Q1. Simulators: repo, licence, activity, and support for checkpoint, fork or intervention arms

### Takeaway
Only three simulators implement branching from a saved state in code: SocioVerse2 (a branch replays its parent's steps up to t* with no LLM calls), Concordia (`make_checkpoint_data` / `load_from_checkpoint`, with tests that restore two independent branches from one checkpoint), and Generative Agents (`fork_sim_code` copies a saved simulation folder). OASIS, the most-used and most active simulator (5.4k stars), has no checkpoint or fork API. Its state is a SQLite DB plus in-memory agent memories, and its "counterfactual" experiment runs separate configs from scratch. COSMOS runs a factual and a counterfactual stream for each action inside one run. POSIM's README claims checkpoint-based counterfactuals, but the snapshot methods have no callers in the public code.

### Cited Findings
**Summary table** (licence, last push and stars from the GitHub API, 2026-10-28)

| Project | Repo | Licence | Last push | Stars | Fork/checkpoint/arms | LLM call path |
|---|---|---|---|---|---|---|
| OASIS | [camel-ai/oasis](https://github.com/camel-ai/oasis) | Apache-2.0 | 2026-10-27 | 5,359 | No checkpoint/fork API; separate counterfactual configs | CAMEL `ModelPlatformType.VLLM`/OPENAI etc. |
| COSMOS | [gfidone/COSMOS](https://github.com/gfidone/COSMOS) | GPL-3.0 | 2026-03-25 | 0 | Paired factual/counterfactual streams per action (`active_stream`) | Local HF `transformers` pipeline, no server |
| SocioVerse2 | [sii-research/SocioVerse2](https://github.com/sii-research/SocioVerse2) | Apache-2.0 | 2026-10-12 | 17 | Yes: branch = parent + interventions from t*, prefix replayed without LLM | Any OpenAI-compatible endpoint (`SV_LLM_BASE_URL`) |
| POSIM | [DeepCogLab/posim](https://github.com/DeepCogLab/posim) | none listed | 2026-06-18 | 38 | Claimed; `save_snapshot`/`get_snapshot` exist with no callers found | OpenAI-compatible, multi-endpoint pool (vLLM, Ollama...) |
| AgentSociety (2) | [tsinghua-fib-lab/AgentSociety](https://github.com/tsinghua-fib-lab/AgentSociety) | Apache-2.0 | 2026-10-27 | 1,371 | Env resume (module `restore()`, `SOCIETY_STEP.json`); JSONL replay | litellm Router |
| MOSAIC | [genglinliu/MOSAIC](https://github.com/genglinliu/MOSAIC) | none listed | 2025-04-22 | 41 | None found | OpenAI or Ollama (`localhost:11434/v1`) |
| PolicySim | [renH2/PolicySim](https://github.com/renH2/PolicySim) | none listed | 2026-03-26 | 7 | Pause/resume + snapshot callbacks (web app) | GLM (`glm-4-flash` default) via `src/llm/glm_chat.py` |
| RumorSphere | [yijunL/RumorSphere](https://github.com/yijunL/RumorSphere) (not linked from paper) | MIT | 2026-01-05 | 2 | README lists "counterfactual experiments"; no checkpoint API found | AgentVerse fork, legacy `openai.api_base` env var |
| Belief Cascades | none found | – | – | – | – | – |
| Generative Agents | [joonspk-research/generative_agents](https://github.com/joonspk-research/generative_agents) | Apache-2.0 | 2024-08-05 | 22,299 | Yes: `fork_sim_code` copies a saved sim folder | Legacy `openai.ChatCompletion` (gpt-3.5/gpt-4) |
| AgentTorch | [AgentTorch/AgentTorch](https://github.com/AgentTorch/AgentTorch) | AGPL-3.0 | 2026-09-12 | 656 | Tensorised ABM; no LLM-state fork found | DSPy-based `DspyLLM` backend |
| Concordia | [google-deepmind/concordia](https://github.com/google-deepmind/concordia) | Apache-2.0 | 2026-10-20 | 1,833 | Yes: checkpoint save/load, multiple restores = branches | Many backends incl. in-process vLLM |
| Mesa-LLM | [mesa/mesa-llm](https://github.com/mesa/mesa-llm) (moved from projectmesa) | Apache-2.0 | 2026-10-11 | 79 | Recorder with auto-save; no state-restore API found | litellm |

**Per-project detail**
- OASIS: the public API is `oasis.make`, `env.reset()` and `env.step()` with `ManualAction` and `LLMAction`. There is an `INTERVIEW` action type. A grep for "interven" or "interrupt" found nothing, and no checkpoint or resume code exists. — [oasis/__init__.py, environment/env.py](https://github.com/camel-ai/oasis/tree/main/oasis)
- OASIS: platform state is a SQLite DB (`OASIS_DB_PATH`) with a `trace` table that logs each action. An in-memory DB is copied to `mock.db` only on EXIT. — [platform.py / database.py](https://github.com/camel-ai/oasis/blob/main/oasis/social_platform/platform.py)
- OASIS: `examples/experiment/reddit_simulation_counterfactual/` holds separate `control_/up_/down_{100,1000,10000}.yaml` configs, so each arm is a fresh run. vLLM is deployed as `vllm.entrypoints.openai.api_server` across several ports (`deploy.py`). 7 example scripts use `ModelPlatformType.VLLM`. — [examples/experiment/README.md](https://github.com/camel-ai/oasis/blob/main/examples/experiment/README.md)
- COSMOS ("COunterfactual Simulations of MOderation Strategies"): each action records `b_prompt`/`b_output` and a counterfactual `a_prompt`/`a_output` when `active_stream=True`. Ex-ante interventions go into agent memory (`memory_size`). Generation uses a local `AutoModelForCausalLM` + `pipeline` with `transformers.set_seed`. — [api_reference.md](https://github.com/gfidone/COSMOS/blob/main/api_reference.md), [classes/pipeline.py](https://github.com/gfidone/COSMOS/blob/main/classes/pipeline.py)
- SocioVerse2: "A Branch: a version that only adds interventions from a step t* on and keeps the population, the behavior model and the run settings. Steps before t* are replayed from the parent run with no LLM calls." An intervention is one scheduled event or one broadcast that fires before observation. — [README.md](https://github.com/sii-research/SocioVerse2/blob/main/README.md)
- SocioVerse2: `WarmStartSpec.resume_from` and `fork_step` drive the branch. The engine `_replay_inherited` replays stored actions with `source="replay"`, and raises an error when `interaction_rounds != 1` ("multi-round steps can't be replayed exactly — re-run from step 0"). — [socioverse/schemas/simulation.py, socioverse/engine/loop.py](https://github.com/sii-research/SocioVerse2/tree/main/socioverse)
- SocioVerse2: the paper links the companion [Lishi905/SocioVerse-ABM](https://github.com/Lishi905/SocioVerse-ABM) (Apache-2.0, 2 stars, pushed 2026-09-27) and persona datasets on HF. Its HTML does not link sii-research/SocioVerse2 directly. The project page is socioverse.fudan-disc.com. — [arXiv 2609.24911](https://arxiv.org/abs/2609.24911)
- POSIM: the README advertises "Intervenor (event injection, node control, platform policy), Simulator (checkpoint-based counterfactual trajectories)". The code has a `snapshots` table, `save_snapshot`/`get_snapshot` (`posim/storage/database.py`) and `should_save_checkpoint` (`engine/time_engine.py`), but a grep found no call sites. — [README.md](https://github.com/DeepCogLab/posim/blob/main/README.md)
- AgentSociety 2: "Experiment Replay: Catalog-driven JSONL replay with DuckDB-powered reads" (`ReplayWriter`/`ReplayReader`, `run/replay/`). Since a recent release, env resume is strict: any module `restore()` failure aborts the resume. — [packages/agentsociety2/README.md](https://github.com/tsinghua-fib-lab/AgentSociety/tree/main/packages/agentsociety2), [CHANGELOG.md](https://github.com/tsinghua-fib-lab/AgentSociety/blob/main/CHANGELOG.md)
- Concordia: `generic.py` has `make_checkpoint_data()` and `load_from_checkpoint()`. `checkpoint_test.py::test_two_restores_isolate_pending_memory_and_input` restores "left" and "right" sims from one checkpoint and checks that they diverge independently. The CHANGELOG adds "a callback to get the state of the simulation after every step, which can be used to implement custom checkpointing". — [concordia/prefabs/simulation](https://github.com/google-deepmind/concordia/tree/main/concordia/prefabs/simulation), [CHANGELOG.md](https://github.com/google-deepmind/concordia/blob/main/CHANGELOG.md)
- Generative Agents: `ReverieServer(fork_sim_code, sim_code)` runs "copy everything that's in <fork_sim_code>". Every simulation is forked from a stored base, and 1.1 GB of saved sims ship in `environment/frontend_server/storage`. — [reverie.py](https://github.com/joonspk-research/generative_agents/blob/main/reverie/backend_server/reverie.py)
- MOSAIC: the paper links genglinliu/MOSAIC. Its config `engine` accepts gpt-4o, gpt-3.5-turbo or local Ollama models. — [README](https://github.com/genglinliu/MOSAIC), [arXiv 2504.07830](https://arxiv.org/abs/2504.07830)
- PolicySim: the paper links renH2/PolicySim ("Official implementation"). Code has `SimulationSnapshot`, `get_snapshot` and `resume()` in `app/core/manager.py`. — [renH2/PolicySim](https://github.com/renH2/PolicySim), [arXiv 2603.19649](https://arxiv.org/abs/2603.19649)
- RumorSphere: the paper says "The dataset and source code will be made publicly available after the paper is accepted." The repo found by search is by yijunL, but the paper does not link it. — [arXiv 2509.02172 HTML](https://arxiv.org/html/2509.02172)
- Belief Cascades (arXiv 2608.25152): the arXiv HTML has no GitHub, HF or Zenodo link, and GitHub search for "belief cascades persuasion" returns nothing. — [arXiv 2608.25152](https://arxiv.org/abs/2608.25152)
- GitHub repo searches for "counterfactual simulation LLM agents", "branching agent simulation", "what-if multi-agent simulation", "fork simulation llm agents", "counterfactual social simulation LLM" and "branching simulation LLM" all returned zero repositories. — [GitHub search](https://github.com/search?q=counterfactual+simulation+LLM+agents&type=repositories)

### Inferences
- SocioVerse2 already implements the t* branch at the application level. It reuses the prefix by replaying stored actions, not KV state. This makes it the most natural intervention-arm workload. But branches only cover the post-t* steps, the single-round restriction applies, and the community is small (17 stars).
- OASIS is the practical scale workload: vLLM-native, million-agent scale, very active. Intervention arms would need a fork layer: copy the SQLite DB and serialise the CAMEL agent memories at t*. That would be new code.
- Concordia is the cleanest base for state forking (tested, isolated restores), but its runs are small-scale game-master simulations.

### Gaps
- Whether OASIS agent memory can be serialised cleanly was not tested.
- POSIM may wire checkpoint restore in a run script I did not grep (`run_scripts/`). Treat it as unverified.
- PolicySim's GLM client may accept other OpenAI-compatible bases. Not checked.

## Q2. Logprobs and reasoning traces through each simulator's LLM path

### Takeaway
No simulator requests token logprobs or stores reasoning traces in its normal agent-decision path. The only logprob use found is Concordia's in-process vLLM `sample_choice`, which scores options via `prompt_logprobs`. Simulators that call an OpenAI-compatible endpoint (SocioVerse2, POSIM, OASIS via CAMEL/vLLM, AgentSociety and Mesa-LLM via litellm) could pass `logprobs`/`top_logprobs` with small client changes. COSMOS (HF pipeline) and Generative Agents (legacy OpenAI SDK) need more work.

### Cited Findings
- Grep for `logprob` found 0 files in OASIS, SocioVerse2, POSIM, AgentSociety, COSMOS, PolicySim, RumorSphere, Mesa-LLM, AgentTorch and Generative Agents, and 1 file in MOSAIC (not inspected). — repos listed in Q1
- Concordia `contrib/language_models/vllm/vllm_model.py`: "Use sampling params that request logprobs ... max_tokens=1 ... prompt_logprobs=0" for multiple-choice scoring. — [vllm_model.py](https://github.com/google-deepmind/concordia/blob/main/concordia/contrib/language_models/vllm/vllm_model.py)
- SocioVerse2: "SV_LLM_BASE_URL accepts any OpenAI-compatible endpoint". POSIM: "Supports any OpenAI-compatible API (vLLM, Ollama, DeepSeek, OpenAI, etc.)". — [SocioVerse2 README](https://github.com/sii-research/SocioVerse2/blob/main/README.md), [POSIM README](https://github.com/DeepCogLab/posim/blob/main/README.md)
- Mesa-LLM imports `litellm.acompletion`. AgentSociety 2 builds a litellm Router per role (`config/llm_dispatcher.py`). — [mesa_llm/module_llm.py](https://github.com/mesa/mesa-llm/blob/main/mesa_llm/module_llm.py), [AgentSociety](https://github.com/tsinghua-fib-lab/AgentSociety)
- SGLang's OpenAI protocol has `logprobs`, `top_logprobs` and `reasoning_content` fields. vLLM renamed `reasoning_content` to `reasoning` ("your client code could silently read an empty reasoning_content"). — [sglang protocol.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/entrypoints/openai/protocol.py), [vLLM reasoning_outputs.md](https://github.com/vllm-project/vllm/blob/main/docs/features/reasoning_outputs.md)

### Inferences
- A benchmark harness should put logprob and reasoning capture in a recording proxy between simulator and server, rather than patching each simulator.
- When reading reasoning from vLLM, a harness should read both `reasoning` and `reasoning_content`.

### Gaps
- I did not verify per simulator whether extra request kwargs pass through CAMEL or litellm to the server unchanged.

## Q3. Serving systems and released traces

### Takeaway
No serving paper in the list has released a reusable simulation trace with logprobs. AI Metropolis promised to open-source the system and release its traces. No official release was found, but the first author's GitHub fork of generative_agents has a `trace` branch with an instrumented GA and 8,016 GPT-3.5-instruct call records (16.8 MB JSON, no logprobs). KVFlow and ScaleSim share one public repo (an SGLang fork, no traces). Continuum has a public preview repo on vLLM. BatchLLM's code is public. No code was found for TokenDance or ForkKV.

### Cited Findings
- AI Metropolis (arXiv 2411.03519, MLSys 2025): "We evaluated AI Metropolis by replaying traces collected from instrumenting the original GenAgent implementation" and "We plan to open-source AI Metropolis ... and release the collected traces to fill a critical gap in LLM serving benchmarks". The HTML has no code link, and a web search found no repo. — [arXiv HTML](https://arxiv.org/html/2411.03519v1), [MLSys poster](https://mlsys.org/virtual/2025/poster/3243)
- First author Zhiqiang Xie (GitHub `xiezhq-hermann`) has a fork of generative_agents. Its `trace` branch (commits 2024-06-12/13: "trace", "trace llama3", "sgl function", "sgl update") adds `dump.py` (Redis→JSON), `llm_data.json`, `redis_data.json`, `location_data.json` and `sgl_test.py`, and modifies `run_gpt_prompt.py` and `gpt_structure.py`. — [xiezhq-hermann/generative_agents (trace branch)](https://github.com/xiezhq-hermann/generative_agents/tree/trace)
- I downloaded `llm_data.json`: 16.8 MB, 8,016 call records, 26 personas, steps 0–3439, model `gpt-3.5-turbo-instruct`. Fields: persona_name, step, function_name, input, output, max_token, start_time, end_time. No logprobs, prompts are template arguments only, and it is not the 40-day trace. `redis_data.json`: 2.1 MB, 765 calls, steps 0–1. — [raw file](https://raw.githubusercontent.com/xiezhq-hermann/generative_agents/trace/reverie/backend_server/llm_data.json)
- KVFlow (NeurIPS'25, arXiv 2507.07400) and ScaleSim (arXiv 2601.21473): one repo, "source code for KVFlow ... and ScaleSim". It contains an SScheduler layer and an SGLang-based engine with "priority-based eviction and overlapped prefetch for both LoRA and KV payloads". "[2026/02] ScaleSim codebase released". Apache-2.0, 34 stars, pushed 2026-03-12. No trace files found. — [PanZaifeng/KVFlow](https://github.com/PanZaifeng/KVFlow)
- ScaleSim is built on SGLang and evaluated on AgentSociety, Generative Agents and an information-diffusion simulation, with up to 1.74x over SGLang. — [arXiv 2601.21473](https://arxiv.org/abs/2601.21473)
- Continuum (arXiv 2511.02230, ICLR 2026): KV-cache TTL pinning across tool calls, built on vLLM. Repo "Preview Code for Continuum Paper", Apache-2.0, 112 stars, pushed 2026-10-26. — [Hanchenli/vllm-continuum](https://github.com/Hanchenli/vllm-continuum), [arXiv HTML](https://arxiv.org/html/2511.02230)
- BatchLLM (MLSys 2026): code at microsoft/MixLLM branch `batchllm_vllm_064`. The repo is MIT, pushed 2026-03-31. — [arXiv 2412.03594](https://arxiv.org/abs/2412.03594), [microsoft/MixLLM](https://github.com/microsoft/MixLLM/tree/batchllm_vllm_064)
- TokenDance (arXiv 2604.03143, "Collective KV Cache Sharing", all-gather rounds): the arXiv HTML has no code link. GitHub `hxk622/TokenDance` is an unrelated agent web app. — [arXiv 2604.03143](https://arxiv.org/abs/2604.03143)
- ForkKV (arXiv 2604.06370, "Multi-LoRA Agent Serving via Copy-on-Write Disaggregated KV Cache"): no code link in the HTML, and GitHub search for "ForkKV" returns nothing. — [arXiv 2604.06370](https://arxiv.org/abs/2604.06370)
- Hugging Face dataset search for "metropolis", "generative agents trace", "agent simulation trace", "llm agent simulation" and "agentsociety" returned no simulation trace datasets. "socioverse" returned `Lishi0905/SocioVerse` (2025-07-10). — [HF datasets API](https://huggingface.co/api/datasets?search=generative%20agents%20trace)
- SGLang `fork` (current main, 2026-10-27): still in the frontend language and documented in the frontend tutorial ("Use `fork` to launch parallel prompts", `forks = s.fork(2)`). `StreamExecutor.fork` submits `SglCommitLazy()` (it sends the shared prefix to the server first), then copies `text_`/`messages_` into `size` new executors. Children share KV through RadixAttention prefix matching on the committed text, not an explicit KV handle. — [frontend_tutorial.mdx](https://github.com/sgl-project/sglang/blob/main/docs/docs/references/frontend/frontend_tutorial.mdx), [lang/interpreter.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/lang/interpreter.py)
- vLLM (main, 2026-10-28): `enable_prefix_caching: bool = True` is the default in `vllm/config/cache.py`. The default block hash is `sha256` as of v0.11. n>1 is handled by `vllm/v1/engine/parallel_sampling.py::ParentRequest`, which fans out child requests and aggregates them. — [cache.py](https://github.com/vllm-project/vllm/blob/main/vllm/config/cache.py), [prefix_caching.md](https://github.com/vllm-project/vllm/blob/main/docs/design/prefix_caching.md), [parallel_sampling.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/engine/parallel_sampling.py)

### Inferences
- With no released trace that has logprobs, branch structure or intervention arms, a benchmark must generate its own traces. The xiezhq-hermann GA trace is usable only as a partial arrival-pattern and dependency reference.
- Neither SGLang nor vLLM exposes a "fork this agent-state KV at step t*" API. Both share KV only by matching identical prefixes. So intervention arms that diverge mid-prompt (an intervention inserted in a feed) get no reuse after the divergence point. That is the gap an intervention-aware server would target.
- KVFlow/ScaleSim's repo is the closest serving codebase to extend, since it is SGLang-based and already has an agent-simulation scheduler layer.

### Gaps
- AI Metropolis's full 40-day trace and engine were not found in an official release. The `trace` branch is unofficial and partial. Unverified whether the authors released them elsewhere (e.g. in the MLSys artifact).
- No code was found for TokenDance, ForkKV or Belief Cascades. Absence is based on paper HTML and GitHub name search only.
- I did not check the ScaleSim SScheduler adapters for AgentSociety/GA for completeness.

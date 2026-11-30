"""Generates one set of distinct personas with OASIS's own Twitter generator recipe
(generator/twitter/gen.py, rag.py, ba.py at OASIS ca8caa5) and cuts every world size from it, so
persona content does not change with world size (Michelle, 2026-11-01).

What is OASIS's and what had to be filled in:
  demographics  gen.py: age bands, MBTI, gender and profession with its probabilities; two topics
                per persona from the pairs of its first 8 topics (Education never drawn). gen.py
                passes MBTI and gender to generate_user_profile in swapped order, so its prompts
                say "gender: INTJ"; fixed here (--keep-oasis-swap reproduces it).
  prompt        rag.py: prompt_tem verbatim, sent as "RAG: {examples}\\n\\nPrompt: {prompt}" in
                one user message; temperature 0.7 (ChatOpenAI's default); output parsed as the
                JSON object {realname, username, bio, persona}; 5 retries on failure.
  examples      rag.py retrieves examples from ./complete_user_char.csv through a prebuilt Chroma
                store of BAAI/bge-m3 embeddings. Neither file ships with OASIS, so the corpus here
                is the distinct real profiles bundled with OASIS (anonymous_topic_200_1h and
                group_polarization), one CSVLoader-style document per profile (name, username,
                description, user_char), chunked at 1000 characters with 200 overlap. Retrieval:
                cosine on normalised embeddings, k = 4 (rag.py's as_retriever(top_k=3) is not a
                retriever option, so langchain's default of 4 applies). The query is the prompt.
  follow graph  ba.py: uniform random follower -> followee edges without self-follows, 7000 edges
                on 997 agents (mean out-degree about 7). Drawn per world size at the same mean
                degree, so a 30-agent world is not a sparse slice of the big one.
                network.py's topic-based following needs new_stars.csv, which does not ship.
  posts         previous_tweets empty, as network.py writes them: worlds start with no posts and
                the warm-up creates them.
Real names (Michelle, 2026-11-01; --names list, the default): assigned outside the model, because
Qwen3-4B reused a few names (job 56891403: 185 distinct real names in 4131 replies). Each persona
gets a distinct full name drawn from data/names.json (build_names.py: SSA first names by 5-year
birth cohort and sex, from the persona's age and NAME_YEAR; "other" draws from that cohort's unisex
names; Census 2010 surnames by frequency). The name is added to the prompt's Input block with one
sentence asking the model to keep it; retrieval still uses OASIS's prompt without it. A reply whose
realname differs from the assigned one is rejected (name_mismatch). --names model is OASIS's way.
Duplicates (same username or same real name, case-insensitive, or same persona text) are
regenerated with a new seed, and so are placeholder usernames (Michelle, 2026-11-01): "user" alone,
with digits, or with a separator and anything after it (user123, user_61, user_casey). Job 56896703
kept 35 of them and lost 400 replies to user123 collisions.

Every call is stored with its full request and response: top-5 logprobs per token and the
reasoning trace (`reasoning`, null per call for a non-thinking model, recorded in meta.json).

Phases (each reads the previous one's files in --out):
  prompts   demographics, retrieval, final prompts       -> prompts.jsonl  (needs the embedder)
  generate  LLM calls, parsing, deduplication             -> calls.jsonl, personas.jsonl
  worlds    one OASIS profile CSV per world size          -> profiles_<n>.csv
Usage: python gen_profiles.py all --n 1000 --sizes 30,111,400 --url http://127.0.0.1:30000 --out DIR
"""
import argparse
import asyncio
import csv
import glob
import hashlib
import itertools
import json
import os
import random
import re
import time

import numpy as np

# --- gen.py (OASIS ca8caa5), verbatim values -----------------------------------------
AGES = ["13-17", "18-24", "25-34", "35-49", "50+"]
P_AGES = [0.066, 0.171, 0.385, 0.207, 0.171]
PROFESSIONS = [
    "Agriculture, Food & Natural Resources", "Architecture & Construction",
    "Arts, Audio/Video Technology & Communications",
    "Business Management & Administration", "Education & Training", "Finance",
    "Government & Public Administration", "Health Science",
    "Hospitality & Tourism", "Human Services", "Information Technology",
    "Law, Public Safety, Corrections & Security", "Manufacturing", "Marketing",
    "Science, Technology, Engineering & Mathematics",
    "Transportation, Distribution & Logistics"]
TOPICS = ["Politics", "Urban Legends", "Business", "Terrorism & War",
          "Science & Technology", "Entertainment", "Natural Disasters", "Health", "Education"]
MBTIS = ["ISTJ", "ISFJ", "INFJ", "INTJ", "ISTP", "ISFP", "INFP", "INTP", "ESTP",
         "ESFP", "ENFP", "ENTP", "ESTJ", "ESFJ", "ENFJ", "ENTJ"]
GENDERS = ["male", "female", "other"]
P_MBTI = [0.12625, 0.11625, 0.02125, 0.03125, 0.05125, 0.07125, 0.04625, 0.04125,
          0.04625, 0.06625, 0.07125, 0.03625, 0.10125, 0.11125, 0.03125, 0.03125]
P_GENDERS = [0.4, 0.4, 0.2]

# --- rag.py (OASIS ca8caa5), verbatim -------------------------------------------------
PROMPT_TEM = """Please generate a social media user profile based on the provided personal information, including a realname, username, user bio, and a new user persona. The focus should be on creating a fictional background story and detailed interests based on their hobbies and profession.
Input:
    age: {age}
    gender: {gender}
    mbti: {mbti}
    profession: {profession}
    interested topics: {topics}
Output:
{{
    "realname": str, realname,
    "username": str, username,
    "bio": str, bio,
    "persona": str, user persona,
}}
Ensure the output can be directly parsed to **JSON**, do not output anything else.
"""  # noqa: E501
KEYS = ("realname", "username", "bio", "persona")
BA_EDGES, BA_NODES = 7000, 997  # ba.py
NAMES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "names.json")
NAME_YEAR = 2026  # birth year = NAME_YEAR - age


PLACEHOLDER_USER = re.compile(r"user(\d*|[_.\-].*)", re.I)


def with_name(prompt, name):
    """OASIS's prompt with the assigned real name in its Input block."""
    prompt = prompt.replace("Input:\n", f"Input:\n    realname: {name}\n", 1)
    return prompt.replace("Ensure the output", "Use the given realname unchanged.\nEnsure the output", 1)


def assign_names(demo, seed):
    """A distinct full name per persona: first name by birth cohort and gender (weighted by
    SSA share), surname by Census count; redrawn until unused."""
    tab = json.load(open(NAMES))
    rng = random.Random(f"{seed}:names")
    cohorts = sorted(int(c) for c in tab["first"])
    sur, sw = zip(*tab["surnames"])
    used = set()
    for d in demo:
        born = NAME_YEAR - d["age"]
        c = str(max(c for c in cohorts if c <= born) if born >= cohorts[0] else cohorts[0])
        pool = tab["first"][c][{"male": "male", "female": "female"}.get(d["gender"], "unisex")]
        fn, fw = zip(*pool)
        while True:
            name = f"{rng.choices(fn, fw)[0]} {rng.choices(sur, sw)[0]}"
            if name.lower() not in used:
                used.add(name.lower())
                break
        d["assigned_name"], d["name_cohort"] = name, c
CORPUS = ["data/twitter_dataset/anonymous_topic_200_1h/*.csv",
          "data/twitter_dataset/group_polarization/*.csv"]


def weighted_random_age(rng):
    """gen.py's weighted_random_age: a band by P_AGES, then a uniform age in it (50+ = 50-70)."""
    rnd, cum = rng.uniform(0, sum(P_AGES)), 0
    for band, w in zip(AGES, P_AGES):
        cum += w
        if rnd < cum:
            lo, hi = (int(band[:-1]), int(band[:-1]) + 20) if "+" in band else \
                map(int, band.split("-"))
            return rng.randint(lo, hi)
    return None


def demographics(n, seed, keep_swap, names="list"):
    rng, nrng = random.Random(seed), np.random.RandomState(seed)
    mbti = nrng.choice(len(P_MBTI), size=n, p=P_MBTI)
    nrng.choice(len(P_AGES), size=n, p=P_AGES)  # gen.py draws age_index and never uses it
    gender = nrng.choice(len(P_GENDERS), size=n, p=P_GENDERS)
    prof = nrng.choice(len(PROFESSIONS), size=n, p=[1 / 16] * 16)
    combos = list(itertools.combinations(range(8), 2))
    topic_idx = (combos * (n // len(combos) + 1))[:n]
    rng.shuffle(topic_idx)
    out = []
    for i in range(n):
        d = {"i": i, "age": weighted_random_age(rng), "mbti": MBTIS[mbti[i]],
             "gender": GENDERS[gender[i]], "profession": PROFESSIONS[prof[i]],
             "topics": [TOPICS[x] for x in topic_idx[i]]}
        g, m = (d["mbti"], d["gender"]) if keep_swap else (d["gender"], d["mbti"])
        d["prompt"] = PROMPT_TEM.format(age=d["age"], gender=g, mbti=m,
                                        profession=d["profession"], topics=d["topics"])
        out.append(d)
    if names == "list":
        assign_names(out, seed)
    return out


def corpus_docs(oasis_dir):
    """One CSVLoader-style document per distinct bundled profile, chunked like rag.py."""
    docs, seen = [], set()
    for pat in CORPUS:
        for f in sorted(glob.glob(os.path.join(oasis_dir, pat))):
            with open(f, newline="", encoding="utf-8") as h:
                for row in csv.DictReader(h):
                    key = row.get("user_char", "")
                    if not key or key in seen:
                        continue
                    seen.add(key)
                    docs.append("\n".join(f"{k}: {row.get(k, '')}"
                                          for k in ("name", "username", "description",
                                                    "user_char")))
    chunks = []
    for d in docs:  # RecursiveCharacterTextSplitter(1000, 200), approximated on whitespace
        start = 0
        while True:
            end = min(len(d), start + 1000)
            if end < len(d):
                cut = d.rfind(" ", start + 800, end)
                end = cut if cut > start else end
            chunks.append(d[start:end].strip())
            if end >= len(d):
                break
            start = max(end - 200, start + 1)
    return docs, chunks


def embed(texts, name, batch=64):
    if name == "lexical":  # VM tests only: bag-of-words hashing, no model
        v = np.zeros((len(texts), 4096), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"\w+", t.lower()):
                v[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 4096] += 1
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(name)
    return m.encode(texts, batch_size=batch, normalize_embeddings=True, show_progress_bar=False)


def format_docs(docs):  # rag.py format_docs
    s = ""
    for i, d in enumerate(docs, start=1):
        s += f"Example {i}:\n{d}\n\n"
    return s.strip().replace("character", "persona")


def phase_prompts(a):
    demo = demographics(a.n, a.seed, a.keep_oasis_swap, a.names)
    docs, chunks = corpus_docs(a.oasis_dir)
    t = time.time()
    ce = embed(chunks, a.embedder)
    qe = embed([d["prompt"] for d in demo], a.embedder)  # OASIS's prompt, without the name
    top = np.argsort(-(qe @ ce.T), axis=1)[:, :a.k]
    with open(os.path.join(a.out, "prompts.jsonl"), "w") as f:
        for d, idx in zip(demo, top):
            d["examples"] = [int(j) for j in idx]
            prompt = with_name(d["prompt"], d["assigned_name"]) if a.names == "list" else d["prompt"]
            d["text"] = f"RAG: {format_docs([chunks[j] for j in idx])}\n\nPrompt: {prompt}"
            f.write(json.dumps(d) + "\n")
    meta = {"n": a.n, "seed": a.seed, "keep_oasis_swap": a.keep_oasis_swap, "names": a.names,
            "name_year": NAME_YEAR if a.names == "list" else None,
            "embedder": a.embedder, "k": a.k, "corpus_docs": len(docs),
            "corpus_chunks": len(chunks),
            "corpus_sha": hashlib.sha256("\x00".join(chunks).encode()).hexdigest()[:16],
            "retrieval_s": round(time.time() - t, 1)}
    json.dump(meta, open(os.path.join(a.out, "prompts_meta.json"), "w"), indent=1)
    print(json.dumps(meta))


def parse(text):
    """PydanticOutputParser's job: the JSON object, optionally in a ``` fence, four strings."""
    if not text:
        return None
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except ValueError:
        return None
    if not all(isinstance(obj.get(k), str) and obj[k].strip() for k in KEYS):
        return None
    return {k: obj[k].strip() for k in KEYS}


async def phase_generate(a):
    import httpx
    prompts = [json.loads(x) for x in open(os.path.join(a.out, "prompts.jsonl"))]
    calls = open(os.path.join(a.out, "calls.jsonl"), "w")
    sem = asyncio.Semaphore(a.concurrency)
    users, names, personas, lock = set(), set(), set(), asyncio.Lock()
    done, stats = {}, {"calls": 0, "parse_fail": 0, "duplicate": 0, "http_fail": 0,
                       "name_mismatch": 0, "placeholder_username": 0,
                       "dropped": 0, "prompt_tokens": 0, "completion_tokens": 0,
                       "cached_tokens": 0, "reasoning_returned": 0,
                       "finish_length": 0}
    async with httpx.AsyncClient(base_url=a.url, timeout=a.timeout,
                                 limits=httpx.Limits(max_connections=None)) as http:
        async def one(d):
            for attempt in range(6):  # gen.py: one try plus 5 retries
                seed = int(hashlib.sha256(f"{a.seed}:{d['i']}:{attempt}".encode())
                           .hexdigest()[:8], 16)
                req = {"model": a.model, "messages": [{"role": "user", "content": d["text"]}],
                       "temperature": a.temperature, "seed": seed, "max_tokens": a.max_tokens,
                       "logprobs": True, "top_logprobs": 5}
                t0 = time.time()
                async with sem:
                    try:
                        r = await http.post("/v1/chat/completions", json=req)
                        status, body = r.status_code, r.json()
                    except Exception as e:  # noqa: BLE001  recorded, then retried
                        status, body = None, {"error": repr(e)}
                t1 = time.time()
                msg = ((body.get("choices") or [{}])[0].get("message") or {}) if status == 200 \
                    else {}
                p = parse(msg.get("content")) if status == 200 else None
                why = None
                async with lock:
                    stats["calls"] += 1
                    u = body.get("usage") or {}
                    stats["prompt_tokens"] += u.get("prompt_tokens", 0)
                    stats["completion_tokens"] += u.get("completion_tokens", 0)
                    stats["cached_tokens"] += (u.get("prompt_tokens_details") or {}).get(
                        "cached_tokens") or 0
                    stats["reasoning_returned"] += msg.get("reasoning_content") is not None
                    stats["finish_length"] += status == 200 and \
                        (body.get("choices") or [{}])[0].get("finish_reason") == "length"
                    if status != 200:
                        why = "http"
                        stats["http_fail"] += 1
                    elif p is None:
                        why = "parse"
                        stats["parse_fail"] += 1
                    elif PLACEHOLDER_USER.fullmatch(p["username"]):
                        why = "placeholder_username"
                        stats["placeholder_username"] += 1
                    elif d.get("assigned_name") and \
                            p["realname"].strip().lower() != d["assigned_name"].lower():
                        why = "name_mismatch"
                        stats["name_mismatch"] += 1
                    elif (p["username"].lower() in users or p["realname"].lower() in names
                          or p["persona"] in personas):
                        why = "duplicate"
                        stats["duplicate"] += 1
                    else:
                        users.add(p["username"].lower())
                        names.add(p["realname"].lower())
                        personas.add(p["persona"])
                        done[d["i"]] = {**{k: d[k] for k in ("i", "age", "mbti", "gender",
                                                             "profession", "topics")
                                           if k in d},
                                        "assigned_name": d.get("assigned_name"),
                                        **p, "attempt": attempt}
                    calls.write(json.dumps({
                        "i": d["i"], "attempt": attempt, "seed": seed, "t_send": t0,
                        "t_recv": t1, "status": status, "rejected": why, "request": req,
                        "response": body, "reasoning": msg.get("reasoning_content")}) + "\n")
                if why is None:
                    return
            stats["dropped"] += 1

        t = time.time()
        await asyncio.gather(*(one(d) for d in prompts))
    calls.close()
    with open(os.path.join(a.out, "personas.jsonl"), "w") as f:
        for i in sorted(done):
            f.write(json.dumps(done[i]) + "\n")
    stats.update(personas=len(done), wall_s=round(time.time() - t, 1), model=a.model,
                 url=a.url, temperature=a.temperature, max_tokens=a.max_tokens,
                 logprobs="top-5 per generated token",
                 reasoning=("returned per call" if stats["reasoning_returned"] else
                            "none returned (non-thinking model): reasoning is null per call"))
    json.dump(stats, open(os.path.join(a.out, "generate_meta.json"), "w"), indent=1)
    print(json.dumps(stats))


def phase_worlds(a):
    ps = [json.loads(x) for x in open(os.path.join(a.out, "personas.jsonl"))]
    deg = BA_EDGES / BA_NODES
    for n in [int(x) for x in a.sizes.split(",")]:
        if n > len(ps):
            raise SystemExit(f"world {n}: only {len(ps)} personas")
        rng = random.Random(f"{a.seed}:graph:{n}")
        edges, want = set(), min(round(deg * n), n * (n - 1))
        while len(edges) < want:
            f, e = rng.randrange(n), rng.randrange(n)
            if f != e:
                edges.add((f, e))
        follow = {i: sorted(e for f, e in edges if f == i) for i in range(n)}
        path = os.path.join(a.out, f"profiles_{n}.csv")
        with open(path, "w", newline="", encoding="utf-8") as h:
            w = csv.writer(h)
            # topics: the persona's two interest topics (OASIS's topic-based follow rule,
            # follow_graph.py core:...); OASIS ignores the column
            w.writerow(["", "user_id", "name", "username", "following_agentid_list",
                        "previous_tweets", "user_char", "description", "topics"])
            for i, p in enumerate(ps[:n]):  # the first n personas: worlds are nested
                w.writerow([i, i, p["realname"], p["username"], str(follow[i]), "[]",
                            p["persona"], p["bio"], json.dumps(p.get("topics") or [])])
        print(f"wrote {path}: {n} agents, {len(edges)} follow edges")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["prompts", "generate", "worlds", "all"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1000, help="demographic draws (personas to make)")
    ap.add_argument("--sizes", default="30,111", help="world sizes to cut, comma-separated")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--oasis-dir", default=os.environ.get("OASIS_DIR", "."))
    ap.add_argument("--embedder", default="BAAI/bge-m3",
                    help="sentence-transformers model, or 'lexical' for VM tests")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--keep-oasis-swap", action="store_true",
                    help="reproduce gen.py's swapped MBTI/gender arguments")
    ap.add_argument("--names", choices=["list", "model"], default="list",
                    help="list: assign distinct real names from data/names.json; model: OASIS's way")
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--concurrency", type=int, default=128)
    ap.add_argument("--timeout", type=float, default=600)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.phase in ("prompts", "all"):
        phase_prompts(a)
    if a.phase in ("generate", "all"):
        asyncio.run(phase_generate(a))
    if a.phase in ("worlds", "all"):
        phase_worlds(a)


if __name__ == "__main__":
    main()

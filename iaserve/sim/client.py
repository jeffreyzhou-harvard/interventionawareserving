"""Minimal async client for an OpenAI-compatible server with simulation tags and JSONL logging.

Works against stock SGLang/vLLM (extra fields are ignored) and against the vendored engine, where
``agent_id`` / ``branch_id`` / ``sim_step`` drive ScaleSim's KV priorities and SIBLING drafting.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import httpx

from iaserve.ids import make_tags
from iaserve.overlap.schema import GenRecord, JsonlWriter


@dataclass
class GenResult:
    text: str
    finish_reason: Optional[str]
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    cached_tokens: Optional[int]
    t_start: float
    t_end: float
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def latency_s(self) -> float:
        return self.t_end - self.t_start


class ChatClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str = "EMPTY",
        timeout: float = 600.0,
        concurrency: int = 64,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        log: Optional[JsonlWriter] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=timeout,
            headers={"Authorization": f"Bearer {api_key}"},
            transport=transport,
        )
        self._sem = asyncio.Semaphore(concurrency)
        self.log = log

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "ChatClient":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

    # ------------------------------------------------------------------ generation
    async def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        branch: Any,
        agent: Any,
        step: Any,
        max_tokens: int = 256,
        temperature: float = 0.0,
        seed: Optional[int] = 0,
        extra_body: Optional[Dict[str, Any]] = None,
        prompt_text_for_log: Optional[str] = None,
    ) -> GenResult:
        body: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
            **make_tags(branch, agent, step),
        }
        if seed is not None:
            body["seed"] = seed
        if extra_body:
            body.update(extra_body)
        rid = f"{branch}-{agent}-{step}-{uuid.uuid4().hex[:8]}"
        body["rid"] = rid

        async with self._sem:
            t0 = time.perf_counter()
            resp = await self._client.post("/v1/chat/completions", json=body)
            t1 = time.perf_counter()
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]
        usage = data.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        result = GenResult(
            text=choice["message"]["content"] or "",
            finish_reason=choice.get("finish_reason"),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            cached_tokens=details.get("cached_tokens"),
            t_start=t0,
            t_end=t1,
            raw=data,
        )
        if self.log is not None:
            self.log.write(
                GenRecord(
                    branch=str(branch),
                    agent=str(agent),
                    step=int(step),
                    request_id=rid,
                    prompt=prompt_text_for_log if prompt_text_for_log is not None else _flatten(messages),
                    output=result.text,
                    prompt_tokens=result.prompt_tokens,
                    completion_tokens=result.completion_tokens,
                    cached_tokens=result.cached_tokens,
                    finish_reason=result.finish_reason,
                    t_start=t0,
                    t_end=t1,
                    meta={"model": self.model, "max_tokens": max_tokens, "temperature": temperature},
                )
            )
        return result

    # ------------------------------------------------------------------ control plane
    async def set_lineage(self, lineage: Dict[str, Optional[str]], reset: bool = False) -> Dict[str, Any]:
        """SIBLING only: tell the engine which branch drafts from which (POST /v1/branches)."""
        resp = await self._client.post("/v1/branches", json={"lineage": lineage, "reset": reset})
        resp.raise_for_status()
        return resp.json()

    async def update_agent_timesteps(
        self, agent_data: Dict[str, Any], timestep_data: Dict[int, List[str]], timestep_cnt: int
    ) -> Dict[str, Any]:
        """ScaleSim metadata channel (POST /v1/update): invocation distances per agent."""
        resp = await self._client.post(
            "/v1/update",
            json={"agent_data": agent_data, "timestep_data": timestep_data, "timestep_cnt": timestep_cnt},
        )
        resp.raise_for_status()
        return resp.json()

    async def flush_cache(self) -> bool:
        resp = await self._client.post("/flush_cache")
        return resp.status_code == 200

    async def server_info(self) -> Dict[str, Any]:
        resp = await self._client.get("/get_server_info")
        resp.raise_for_status()
        return resp.json()

    async def sibling_stats(self) -> Optional[Dict[str, Any]]:
        """``sibling_stats`` from the scheduler's internal state, if the server runs SIBLING."""
        try:
            info = await self.server_info()
        except httpx.HTTPError:
            return None
        for st in info.get("internal_states") or []:
            if isinstance(st, dict) and "sibling_stats" in st:
                return {"stats": st["sibling_stats"], "registry": st.get("sibling_registry")}
        return None


def _flatten(messages: List[Dict[str, str]]) -> str:
    return "\n".join(f"[{m.get('role')}] {m.get('content')}" for m in messages)

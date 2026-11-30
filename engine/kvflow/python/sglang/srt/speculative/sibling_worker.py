# Copyright 2026 CS2430 intervention-aware serving project.
# Licensed under the Apache License, Version 2.0 (same license as SGLang / KVFlow).
"""Sibling-branch speculative decoding worker (``--speculative-algorithm SIBLING``).

Context
-------
In LLM agent simulations with interventions, sibling branches of the same world often produce
identical or near-identical outputs for many agents. ``SIBLING`` treats the tokens one branch
has already *committed* for ``(agent, step)`` as draft tokens for the sibling branch's request
for the same ``(agent, step)``, and verifies them with the target model in one
``TARGET_VERIFY`` forward, the same machinery EAGLE uses, so every branch's output is identical
to independent greedy decoding.

What this worker does
---------------------
* Loads **no draft model**. Drafts come from :class:`BranchDraftRegistry`, which is filled with
  the outputs of finished requests and consulted through the branch lineage set via
  ``POST /v1/branches``.
* Prefill runs through the target exactly as in plain decoding.
* Each decode step builds a linear-chain :class:`EagleVerifyInput` (``topk == 1``) and reuses
  ``EagleVerifyInput.verify`` unchanged, so acceptance, KV bookkeeping and finish handling are
  exactly EAGLE's. Requests with no available draft are padded to a 1-token chain (the root
  only), which degenerates to ordinary decoding at the cost of the unused verify slots.
* ``batch.spec_info`` is left ``None`` between steps; nothing is carried across steps.

Known limitations of this first version (tracked in ``docs/plan.md``)
---------------------------------------------------------------------
* CUDA graphs are disabled for SIBLING (``ServerArgs`` enforces it). Enabling them means teaching
  ``CudaGraphRunner`` to capture ``TARGET_VERIFY`` for a non-EAGLE algorithm.
* DP attention and PD disaggregation are not supported.
* Designed for greedy decoding. Non-greedy requests fall through to EAGLE's tree
  rejection-sampling kernel with zero draft probabilities; a warning is logged once.
"""

from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.schedule_batch import ModelWorkerBatch, ScheduleBatch
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.eagle_utils import (
    EagleVerifyInput,
    EagleVerifyOutput,
    generate_token_bitmask,
)
from sglang.srt.speculative.eagle_worker import EAGLEWorker
from sglang.srt.speculative.sibling_chain import build_linear_chain_verify_tensors
from sglang.srt.speculative.sibling_registry import BranchDraftRegistry

logger = logging.getLogger(__name__)


@dataclass
class SiblingStats:
    """Counters behind the "accepted tokens per target forward" metric."""

    verify_forwards: int = 0
    reqs_verified: int = 0
    reqs_with_draft: int = 0
    drafted_tokens: int = 0
    accepted_tokens: int = 0
    committed_tokens: int = 0  # accepted drafts + one bonus token per request per forward

    def snapshot(self) -> dict:
        d = asdict(self)
        d["accepted_per_verified_req"] = (
            self.accepted_tokens / self.reqs_verified if self.reqs_verified else 0.0
        )
        d["committed_per_verified_req"] = (
            self.committed_tokens / self.reqs_verified if self.reqs_verified else 0.0
        )
        d["draft_acceptance_rate"] = (
            self.accepted_tokens / self.drafted_tokens if self.drafted_tokens else 0.0
        )
        return d


class SiblingDraftWorker:
    """Drop-in for ``EAGLEWorker`` in ``Scheduler.run_batch`` without a draft model."""

    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        tp_rank: int,
        dp_rank: Optional[int],
        moe_ep_rank: int,
        nccl_port: int,
        target_worker: TpModelWorker,
    ):
        self.server_args = server_args
        self.gpu_id = gpu_id
        self.tp_rank = tp_rank
        self.dp_rank = dp_rank
        self.device = server_args.device
        self.page_size = server_args.page_size
        self.target_worker = target_worker

        self.topk = 1
        self.speculative_num_steps = server_args.speculative_num_steps
        self.speculative_num_draft_tokens = server_args.speculative_num_draft_tokens
        if self.speculative_num_draft_tokens != self.speculative_num_steps + 1:
            raise ValueError(
                "SIBLING requires speculative_num_draft_tokens == speculative_num_steps + 1 "
                f"(got {self.speculative_num_draft_tokens} vs {self.speculative_num_steps})"
            )
        if server_args.enable_dp_attention:
            raise ValueError("SIBLING does not support --enable-dp-attention yet")

        # Share the target's pools; verify slots are allocated from the target's KV pool.
        self.req_to_token_pool, self.token_to_kv_pool_allocator = (
            target_worker.get_memory_pool()
        )

        self.registry = BranchDraftRegistry(
            policy=getattr(server_args, "sibling_draft_policy", "prefix")
        )
        self.stats = SiblingStats()
        self.log_interval = int(os.environ.get("SIBLING_LOG_INTERVAL", "200"))
        self._warned_non_greedy = False
        self._last_draft_lens: List[int] = []

        logger.info(
            "[sibling] worker ready: chain=%d drafts + root, policy=%s, cuda_graph_disabled=%s",
            self.speculative_num_steps,
            self.registry.policy.value,
            server_args.disable_cuda_graph,
        )

    # ------------------------------------------------------------------ scheduler API
    def forward_batch_speculative_generation(
        self, batch: ScheduleBatch
    ) -> Tuple[LogitsProcessorOutput, torch.Tensor, int, int, bool]:
        """Same contract as ``EAGLEWorker.forward_batch_speculative_generation``.

        Returns ``(logits_output, next_token_ids, bid, num_accepted_tokens, can_run_cuda_graph)``.
        For decode batches ``next_token_ids`` is the flattened list of committed tokens
        (accepted drafts plus one bonus token per request), as in EAGLE.
        """
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            logits_output, next_token_ids, bid, can_run_cuda_graph = (
                self.forward_target_extend(batch)
            )
            return logits_output, next_token_ids, bid, 0, can_run_cuda_graph

        spec_info = self.draft(batch)
        logits_output, verify_output, model_worker_batch, can_run_cuda_graph = self.verify(
            batch, spec_info
        )
        return (
            logits_output,
            verify_output.verified_id,
            model_worker_batch.bid,
            sum(verify_output.accept_length_per_req_cpu),
            can_run_cuda_graph,
        )

    # ------------------------------------------------------------------ prefill
    def forward_target_extend(
        self, batch: ScheduleBatch
    ) -> Tuple[LogitsProcessorOutput, torch.Tensor, int, bool]:
        model_worker_batch = batch.get_model_worker_batch()
        self._set_hicache_consumer(model_worker_batch)
        logits_output, next_token_ids, can_run_cuda_graph = (
            self.target_worker.forward_batch_generation(model_worker_batch)
        )
        return logits_output, next_token_ids, model_worker_batch.bid, can_run_cuda_graph

    # ------------------------------------------------------------------ draft
    def draft(self, batch: ScheduleBatch) -> EagleVerifyInput:
        """Build a linear-chain verify input from sibling drafts (no model forward)."""
        if batch.forward_mode.is_idle():
            return EagleVerifyInput.create_idle_input(
                self.topk, self.speculative_num_steps, self.speculative_num_draft_tokens
            )

        if (
            not self._warned_non_greedy
            and batch.sampling_info is not None
            and not batch.sampling_info.is_all_greedy
        ):
            self._warned_non_greedy = True
            logger.warning(
                "[sibling] non-greedy sampling detected; outputs are not guaranteed to match "
                "independent decoding (rejection sampling with zero draft probabilities)."
            )

        # Mirror EAGLEWorker._draft_preprocess_decode's batch side effects.
        seq_lens_cpu = batch.seq_lens.cpu()
        batch.seq_lens_sum = int(seq_lens_cpu.sum().item())
        batch.return_hidden_states = False

        roots: List[int] = []
        drafts: List[List[int]] = []
        for req in batch.reqs:
            if len(req.output_ids) == 0:
                raise RuntimeError(
                    f"[sibling] request {req.rid} reached decode without a committed token"
                )
            roots.append(req.output_ids[-1])
            drafts.append(self.registry.propose_for_req(req, self.speculative_num_steps))

        chain = build_linear_chain_verify_tensors(
            roots,
            drafts,
            seq_lens_cpu,
            self.speculative_num_draft_tokens,
            device=self.device,
        )
        self._last_draft_lens = chain.draft_lens

        return EagleVerifyInput(
            draft_token=chain.draft_token,
            custom_mask=chain.custom_mask,
            positions=chain.positions,
            retrive_index=chain.retrive_index,
            retrive_next_token=chain.retrive_next_token,
            retrive_next_sibling=chain.retrive_next_sibling,
            retrive_cum_len=None,
            spec_steps=self.speculative_num_steps,
            topk=self.topk,
            draft_token_num=self.speculative_num_draft_tokens,
            # No hidden states are needed: there is no draft model to feed.
            capture_hidden_mode=CaptureHiddenMode.NULL,
            seq_lens_sum=batch.seq_lens_sum,
            seq_lens_cpu=seq_lens_cpu,
        )

    # ------------------------------------------------------------------ verify
    def verify(
        self, batch: ScheduleBatch, spec_info: EagleVerifyInput
    ) -> Tuple[LogitsProcessorOutput, EagleVerifyOutput, ModelWorkerBatch, bool]:
        """Adapted from ``EAGLEWorker.verify``; identical except that no draft state is kept."""
        spec_info.prepare_for_verify(batch, self.page_size)
        batch.return_hidden_states = False
        batch.forward_mode = (
            ForwardMode.TARGET_VERIFY
            if not batch.forward_mode.is_idle()
            else ForwardMode.IDLE
        )
        batch.spec_info = spec_info

        model_worker_batch = batch.get_model_worker_batch(
            seq_lens_cpu_cache=spec_info.seq_lens_cpu
        )
        assert model_worker_batch.capture_hidden_mode == spec_info.capture_hidden_mode
        self._set_hicache_consumer(model_worker_batch)

        if batch.has_grammar:
            retrieve_next_token_cpu = spec_info.retrive_next_token.cpu()
            retrieve_next_sibling_cpu = spec_info.retrive_next_sibling.cpu()
            draft_tokens_cpu = spec_info.draft_token.view(
                spec_info.retrive_next_token.shape
            ).cpu()

        logits_output, _, can_run_cuda_graph = (
            self.target_worker.forward_batch_generation(
                model_worker_batch, skip_sample=True
            )
        )

        vocab_mask = None
        if batch.has_grammar:
            vocab_mask = generate_token_bitmask(
                batch.reqs,
                spec_info,
                retrieve_next_token_cpu,
                retrieve_next_sibling_cpu,
                draft_tokens_cpu,
                batch.sampling_info.vocab_size,
            )
            if vocab_mask is not None:
                assert spec_info.grammar is not None
                vocab_mask = vocab_mask.to(spec_info.retrive_next_token.device)
                batch.sampling_info.vocab_mask = None

        # EagleVerifyInput.verify indexes ``batch.spec_info.hidden_states`` to build the next
        # EagleDraftInput. We never run a draft model, so hand it an empty-width tensor.
        hidden_states = logits_output.hidden_states
        if hidden_states is None:
            hidden_states = torch.empty(
                (spec_info.draft_token.numel(), 0),
                device=spec_info.draft_token.device,
            )
        spec_info.hidden_states = hidden_states

        res: EagleVerifyOutput = spec_info.verify(
            batch,
            logits_output,
            self.token_to_kv_pool_allocator,
            self.page_size,
            vocab_mask,
        )

        logits_output.next_token_logits = logits_output.next_token_logits[
            res.accepted_indices
        ]
        logits_output.hidden_states = None

        if batch.return_logprob:
            # Reuse EAGLE's implementation; it only touches ``batch``, ``res`` and the logits.
            EAGLEWorker.add_logprob_values(self, batch, res, logits_output)

        batch.forward_mode = (
            ForwardMode.DECODE if not batch.forward_mode.is_idle() else ForwardMode.IDLE
        )
        # SIBLING carries no state between steps: the next draft is rebuilt from
        # ``req.output_ids`` and the registry.
        batch.spec_info = None

        self._account(batch, res)
        return logits_output, res, model_worker_batch, can_run_cuda_graph

    # ------------------------------------------------------------------ helpers
    def _set_hicache_consumer(self, model_worker_batch: ModelWorkerBatch) -> None:
        setter = getattr(self.target_worker, "set_hicache_consumer", None)
        if setter is not None:
            setter(model_worker_batch.hicache_consumer_index)

    def _account(self, batch: ScheduleBatch, res: EagleVerifyOutput) -> None:
        if batch.forward_mode.is_idle():
            return
        n = len(batch.reqs)
        accept = list(res.accept_length_per_req_cpu)
        draft_lens = self._last_draft_lens
        if len(accept) != n or len(draft_lens) != n:
            logger.warning(
                "[sibling] stats skipped: bs=%d accept=%d drafts=%d", n, len(accept), len(draft_lens)
            )
            accept = accept[:n] + [0] * max(0, n - len(accept))
            draft_lens = draft_lens[:n] + [0] * max(0, n - len(draft_lens))

        self.stats.verify_forwards += 1
        self.stats.reqs_verified += n
        self.stats.reqs_with_draft += sum(1 for m in draft_lens if m > 0)
        self.stats.drafted_tokens += sum(draft_lens)
        self.stats.accepted_tokens += sum(accept)
        self.stats.committed_tokens += sum(accept) + n

        for req, m, a in zip(batch.reqs, draft_lens, accept):
            req.sibling_drafted = getattr(req, "sibling_drafted", 0) + m
            req.sibling_accepted = getattr(req, "sibling_accepted", 0) + a
            if req.finished():
                self.registry.register_req(req)

        if self.log_interval and self.stats.verify_forwards % self.log_interval == 0:
            logger.info(
                "[sibling] stats=%s registry=%s",
                self.stats.snapshot(),
                self.registry.stats_snapshot(),
            )

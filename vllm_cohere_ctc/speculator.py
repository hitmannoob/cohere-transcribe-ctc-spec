"""Native vLLM V2 BaseSpeculator backed by a trained Cohere Transcribe 2.0 CTC draft head."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from draft_head.heads import load_draft_head
from draft_head.verifier import DraftAligner
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator

if TYPE_CHECKING:
    from collections.abc import Iterable
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.dp_utils import DPSyncState
    from vllm.v1.worker.gpu.states import RequestState

logger = init_logger(__name__)

# Active speculator instance on this worker process (used by encoder hooks in plugin.py).
_ACTIVE_SPECULATOR: "CohereCTCSpeculator | None" = None


def get_active_speculator() -> "CohereCTCSpeculator | None":
    return _ACTIVE_SPECULATOR


@dataclass
class _ReqDraftState:
    aligner: DraftAligner
    last_len: int | None = None
    prev_k: int = 0
    committed: list[int] = field(default_factory=list)


class CohereCTCSpeculator(BaseSpeculator):
    """V2 GPU model runner speculator using a trained CTC draft head on Conformer encoder outputs."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        req_states: "RequestState",
    ):
        global _ACTIVE_SPECULATOR
        self.vllm_config = vllm_config
        self.device = device
        self.req_states = req_states
        spec = vllm_config.speculative_config
        assert spec is not None
        self.speculative_config = spec
        self.num_speculative_steps: int = int(spec.num_speculative_tokens)
        self.max_num_reqs: int = int(vllm_config.scheduler_config.max_num_seqs)

        opts = getattr(spec, "speculator_options", None) or {}
        ckpt_path = opts["ckpt_path"]
        if isinstance(ckpt_path, str) and ckpt_path.startswith("hf://"):
            from huggingface_hub import hf_hub_download

            spec_str = ckpt_path[len("hf://") :]
            parts = spec_str.split("/")
            if len(parts) < 3:
                raise ValueError(
                    f"Invalid hf:// ckpt_path {ckpt_path!r}; expected 'hf://<org>/<repo>/<filename>'"
                )
            repo_id = "/".join(parts[:2])
            filename = "/".join(parts[2:])
            ckpt_path = hf_hub_download(repo_id=repo_id, filename=filename)
        dtype = vllm_config.model_config.dtype
        self.head, head_extra = load_draft_head(ckpt_path, device=str(device), dtype=dtype)
        self.head_dtype = dtype
        logger.info(
            "Loaded CohereCTCSpeculator head %s_%sx from %s (params=%s)",
            self.head.cfg.arch,
            self.head.cfg.upsample,
            ckpt_path,
            head_extra.get("n_params", "?"),
        )

        # Resolve EOS token ID for clean end-of-utterance draft padding
        hf_cfg = vllm_config.model_config.hf_config
        eos = getattr(hf_cfg, "eos_token_id", None)
        if isinstance(eos, list):
            eos = eos[0]
        if eos is None:
            eos = 3  # Cohere Transcribe 2.0 default EOS
        self.eos_token_id: int = int(eos)

        # Optional tokenizer for formatting-aware punctuation deletion detection
        try:
            from vllm.tokenizers import cached_tokenizer_from_config

            self.tokenizer = cached_tokenizer_from_config(vllm_config.model_config)
        except Exception:
            self.tokenizer = None

        # Output buffer returned by propose() + pinned host staging buffer
        self.drafts = torch.full(
            (self.max_num_reqs, self.num_speculative_steps),
            self.eos_token_id,
            dtype=torch.int64,
            device=device,
        )
        self._drafts_cpu = torch.full(
            (self.max_num_reqs, self.num_speculative_steps),
            self.eos_token_id,
            dtype=torch.int64,
            pin_memory=True,
        )
        self._stats_path: str | None = opts.get("stats_path")
        self._offsets_cache: dict[int, torch.Tensor] = {}

        # Per-request draft aligner state keyed by req_id
        self._req_drafts: dict[str, _ReqDraftState] = {}
        # Scratch buffer filled during prepare_inputs_embeds -> get_encoder_outputs
        self._capturing_encoder: bool = False
        self._step_encoder_drafts: list[list[int]] = []

        # Telemetry
        self._stat_enc_calls: int = 0
        self._stat_enc_reqs: int = 0
        self._stat_verify_steps: int = 0
        self._stat_proposed: int = 0
        self._stat_accepted: int = 0
        self._stat_emitted: int = 0

        import atexit
        atexit.register(self._log_stats)

        _ACTIVE_SPECULATOR = self

    def _log_stats(self) -> None:
        if self._stat_verify_steps > 0 or self._stat_enc_reqs > 0:
            mean_tok = self._stat_emitted / max(1, self._stat_verify_steps)
            acc_rate = self._stat_accepted / max(1, self._stat_proposed)
            print(
                f"[CohereCTCSpeculator STATS] enc_calls={self._stat_enc_calls} "
                f"enc_reqs={self._stat_enc_reqs} verify_req_steps={self._stat_verify_steps} "
                f"proposed={self._stat_proposed} accepted={self._stat_accepted} "
                f"accept_rate={acc_rate:.4f} emitted={self._stat_emitted} "
                f"mean_tok_per_verify_step={mean_tok:.3f}",
                flush=True,
            )
            if self._stats_path:
                import json
                from pathlib import Path
                Path(self._stats_path).write_text(
                    json.dumps(
                        dict(
                            enc_calls=self._stat_enc_calls,
                            enc_reqs=self._stat_enc_reqs,
                            verify_req_steps=self._stat_verify_steps,
                            proposed=self._stat_proposed,
                            accepted=self._stat_accepted,
                            accept_rate=round(acc_rate, 5),
                            emitted=self._stat_emitted,
                            mean_tok_per_verify_step=round(mean_tok, 3),
                        ),
                        indent=2,
                    )
                )

    def init_cudagraph_manager(self, cudagraph_mode: "CUDAGraphMode") -> None:
        del cudagraph_mode

    def capture(self) -> None:
        return None

    def begin_encoder_step(self) -> None:
        self._capturing_encoder = True
        self._step_encoder_drafts.clear()

    @torch.inference_mode()
    def on_encoder_packed_outputs(
        self,
        packed_hidden: torch.Tensor,
        lengths_cpu: list[int],
    ) -> None:
        """Run CTC draft head on packed normalized 1280-dim Conformer outputs (0 extra encoder work)."""
        if not self._capturing_encoder or not lengths_cpu:
            return
        b = len(lengths_cpu)
        max_t = max(lengths_cpu)
        d = packed_hidden.shape[-1]
        if b == 1:
            padded = packed_hidden.unsqueeze(0).to(dtype=self.head_dtype)
            mask = None
        else:
            padded = torch.zeros((b, max_t, d), dtype=self.head_dtype, device=packed_hidden.device)
            mask = torch.zeros((b, max_t), dtype=torch.bool, device=packed_hidden.device)
            offset = 0
            for i, L in enumerate(lengths_cpu):
                padded[i, :L] = packed_hidden[offset : offset + L].to(dtype=self.head_dtype)
                mask[i, :L] = True
                offset += L
        packed_ids, draft_lens = self.head.draft_greedy(padded, frame_mask=mask)
        packed_cpu = packed_ids.cpu()
        lens_cpu = draft_lens.cpu().tolist()
        for i in range(b):
            self._step_encoder_drafts.append(packed_cpu[i, : lens_cpu[i]].tolist())

    def finish_encoder_step(self, req_ids_ordered: list[str]) -> None:
        self._capturing_encoder = False
        if not req_ids_ordered:
            self._step_encoder_drafts.clear()
            return
        if len(self._step_encoder_drafts) != len(req_ids_ordered):
            logger.warning(
                "CohereCTCSpeculator draft count mismatch: got %d drafts for %d encoder reqs",
                len(self._step_encoder_drafts),
                len(req_ids_ordered),
            )
            self._step_encoder_drafts.clear()
            return
        for req_id, draft_ids in zip(req_ids_ordered, self._step_encoder_drafts):
            self._req_drafts[req_id] = _ReqDraftState(
                aligner=DraftAligner(draft_ids, tokenizer=self.tokenizer)
            )
        self._stat_enc_calls += 1
        self._stat_enc_reqs += len(req_ids_ordered)
        self._step_encoder_drafts.clear()

    def on_requests_finished(self, finished_req_ids: "Iterable[str]") -> None:
        had = len(self._req_drafts)
        for req_id in finished_req_ids:
            self._req_drafts.pop(req_id, None)
        if had > 0 and len(self._req_drafts) == 0 and self._stat_verify_steps > 0:
            self._log_stats()

    def reset_state(self) -> None:
        self._req_drafts.clear()
        self._step_encoder_drafts.clear()
        self._capturing_encoder = False

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: Any,
        slot_mappings: Any,
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: "DPSyncState | None" = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        if dummy_run or is_profile or num_reqs == 0:
            return self.drafts[:num_reqs]

        k_eff = (
            self.num_speculative_steps
            if num_speculative_tokens is None
            else min(int(num_speculative_tokens), self.num_speculative_steps)
        )
        if k_eff <= 0:
            return self.drafts[:num_reqs]

        idx_gpu = input_batch.idx_mapping[:num_reqs]
        idx_np = input_batch.idx_mapping_np
        req_ids = input_batch.req_ids
        prompt_lens_np = self.req_states.prompt_len.np

        # Single packed GPU gather + ONE D2H transfer for [num_sampled, total_len, last_sampled, tail_toks]
        total_lens_gpu = self.req_states.total_len.gpu[idx_gpu]
        win = k_eff + 1
        offsets = self._offsets_cache.get(win)
        if offsets is None:
            offsets = torch.arange(win, device=self.device, dtype=torch.int32)
            self._offsets_cache[win] = offsets
        gather_pos = (total_lens_gpu[:, None] - win + offsets[None, :]).clamp_min(0).long()
        tail_toks_gpu = self.req_states.all_token_ids.gpu[idx_gpu[:, None], gather_pos]

        packed_gpu = torch.cat(
            [
                num_sampled[:num_reqs].to(torch.int32).unsqueeze(1),
                total_lens_gpu.to(torch.int32).unsqueeze(1),
                last_sampled.view(-1)[idx_gpu].to(torch.int32).unsqueeze(1),
                tail_toks_gpu.to(torch.int32),
            ],
            dim=1,
        )
        packed_cpu = packed_gpu.cpu().tolist()

        eos_id = self.eos_token_id
        K = self.num_speculative_steps
        drafts_cpu = self._drafts_cpu

        for b in range(num_reqs):
            row_in = packed_cpu[b]
            ns = row_in[0]
            cur_len = row_in[1]
            last_tok = row_in[2]
            req_id = req_ids[b]
            st = self._req_drafts.get(req_id)
            if st is None or ns <= 0:
                fallback = last_tok if last_tok >= 0 else eos_id
                drafts_cpu[b].fill_(fallback)
                continue

            slot = int(idx_np[b])
            if st.last_len is None:
                st.last_len = int(prompt_lens_np[slot])

            n_new = cur_len - st.last_len
            if n_new > 0:
                take = min(n_new, win)
                new_toks = row_in[3 + win - take :]
                st.committed.extend(new_toks)
                if st.prev_k == 0:
                    st.aligner.advance_after_pass(0, 0, new_toks[-1], st.committed)
                else:
                    accepted = max(0, min(st.prev_k, n_new - 1))
                    self._stat_verify_steps += 1
                    self._stat_proposed += st.prev_k
                    self._stat_accepted += accepted
                    self._stat_emitted += accepted + 1
                    st.aligner.advance_after_pass(st.prev_k, accepted, new_toks[-1], st.committed)
                st.last_len = cur_len

            prop = st.aligner.next_window(k_eff)
            plen = len(prop)
            st.prev_k = plen
            if plen >= K:
                drafts_cpu[b] = torch.tensor(prop[:K], dtype=torch.int64)
            else:
                if plen > 0:
                    drafts_cpu[b, :plen] = torch.tensor(prop, dtype=torch.int64)
                drafts_cpu[b, plen:].fill_(eos_id)

        self.drafts[:num_reqs].copy_(drafts_cpu[:num_reqs], non_blocking=True)
        return self.drafts[:num_reqs]

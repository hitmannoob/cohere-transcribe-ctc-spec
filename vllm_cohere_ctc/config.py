"""SpeculatorConfig for the Cohere Transcribe 2.0 CTC draft head in vLLM V2."""
from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig


class CohereCTCSpeculatorConfig(SpeculatorConfig):
    """Config for custom speculative method `method="cohere_ctc"`.

    Usage:
        speculative_config={
            "method": "cohere_ctc",
            "num_speculative_tokens": 16,
            "speculator_options": {
                "ckpt_path": "hf://d-s-b/cohere-transcribe-ctc-spec/conv_2x_l4_best.pt",
            },
        }
    """

    base_method: ClassVar[str | None] = "suffix"
    speculator_class: ClassVar[str | None] = (
        "vllm_cohere_ctc.speculator.CohereCTCSpeculator"
    )
    supported_options: ClassVar[frozenset[str]] = frozenset({"speculator_options"})
    prefer_dense_token_history: ClassVar[bool] = True
    adaptive_verification_uses_draft_logits: ClassVar[bool] = False

    @classmethod
    def configure(cls, spec: "SpeculativeConfig") -> None:
        super().configure(spec)
        if spec.num_speculative_tokens is None:
            spec.num_speculative_tokens = 16
        opts = getattr(spec, "speculator_options", None) or {}
        if "ckpt_path" not in opts:
            raise ValueError(
                "method='cohere_ctc' requires speculator_options={'ckpt_path': '<local path or hf://org/repo/file.pt>'}"
            )

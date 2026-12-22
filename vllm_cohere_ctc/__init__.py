"""Native vLLM V2 speculative decoding plugin for Cohere Transcribe 2.0 using a trained CTC draft head."""
from vllm_cohere_ctc.plugin import register

__all__ = ["register"]

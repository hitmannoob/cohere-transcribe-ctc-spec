"""vLLM general plugin entry point registering `method="cohere_ctc"` and encoder capture hooks."""
from __future__ import annotations

_REGISTERED = False


def register() -> None:
    """Register `cohere_ctc` speculative method and hook CohereASR encoder outputs in vLLM V2."""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True

    from vllm.v1.worker.gpu.spec_decode.speculator_config import (
        register_speculative_method,
        registered_speculative_methods,
    )

    if "cohere_ctc" not in registered_speculative_methods():
        register_speculative_method(
            "cohere_ctc",
            "vllm_cohere_ctc.config.CohereCTCSpeculatorConfig",
        )

    _install_encoder_hooks()


def _install_encoder_hooks() -> None:
    """Hook CohereASRModel.get_encoder_outputs & CohereASRModelState.prepare_inputs_embeds.

    No-op unless a CohereCTCSpeculator is active in this worker process.
    """
    from vllm.model_executor.models.cohere_asr import CohereASRModel
    from vllm.model_executor.models.cohere_asr_model_state import CohereASRModelState
    from vllm.utils.torch_utils import async_tensor_h2d

    if getattr(CohereASRModel, "_cohere_ctc_hooked", False):
        return

    orig_get_enc = CohereASRModel.get_encoder_outputs

    def hooked_get_encoder_outputs(self, input_features, seq_lens):
        from vllm_cohere_ctc.speculator import get_active_speculator

        spec = get_active_speculator()
        if (
            spec is None
            or not spec._capturing_encoder
            or self.encoder.arch_version != 2
            or not isinstance(input_features, __import__("torch").Tensor)
        ):
            return orig_get_enc(self, input_features, seq_lens)

        assert seq_lens is not None
        if seq_lens.device.type == "cpu":
            seq_lens_cpu = seq_lens
            seq_lens_dev = async_tensor_h2d(seq_lens, device=input_features.device)
        else:
            seq_lens_cpu = seq_lens.cpu()
            seq_lens_dev = seq_lens

        out, encoder_output_length = self.encoder(
            input_features,
            length=seq_lens_dev,
            length_cpu=seq_lens_cpu,
            packed_output=True,
        )
        lengths_list = encoder_output_length.tolist()
        # Run our CTC draft head on the exact normalized 1280-dim encoder states BEFORE encoder_decoder_proj!
        spec.on_encoder_packed_outputs(out, lengths_list)

        if hasattr(self, "encoder_decoder_proj"):
            out = self.encoder_decoder_proj(out)
        return list(out.split(lengths_list))

    CohereASRModel.get_encoder_outputs = hooked_get_encoder_outputs
    CohereASRModel._cohere_ctc_hooked = True

    orig_prep = CohereASRModelState.prepare_inputs_embeds

    def hooked_prepare_inputs_embeds(self, scheduled_encoder_inputs, input_batch, req_states):
        from vllm_cohere_ctc.speculator import get_active_speculator

        spec = get_active_speculator()
        if spec is None or not scheduled_encoder_inputs:
            return orig_prep(self, scheduled_encoder_inputs, input_batch, req_states)

        req_ids_ordered: list[str] = []
        for req_id in input_batch.req_ids:
            req_encoder_inputs = scheduled_encoder_inputs.get(req_id, [])
            for input_id in req_encoder_inputs:
                mm_feature = self.encoder_cache.mm_features[req_id][input_id]
                if mm_feature.data is not None:
                    req_ids_ordered.append(req_id)

        if not req_ids_ordered:
            return orig_prep(self, scheduled_encoder_inputs, input_batch, req_states)

        spec.begin_encoder_step()
        try:
            res = orig_prep(self, scheduled_encoder_inputs, input_batch, req_states)
        finally:
            spec.finish_encoder_step(req_ids_ordered)
        return res

    CohereASRModelState.prepare_inputs_embeds = hooked_prepare_inputs_embeds

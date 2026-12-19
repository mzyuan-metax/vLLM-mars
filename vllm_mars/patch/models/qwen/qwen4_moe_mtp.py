# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Route Qwen4Moe (the production Qwen4 architecture, e.g. Qwen4-35B-A3B)
#     through vLLM's qwen4_exp MTP speculative-decoding path. The MTP mapping in
#     SpeculativeConfig.hf_config_override only recognizes the model_type values
#     qwen4_exp / qwen4_exp_text, and transformers does not define qwen4_moe
#     natively, so a Qwen4Moe checkpoint never wires up its MTP draft. The
#     Qwen4Moe* config classes are field-identical subclasses of the Qwen4Exp*
#     ones, so rewriting the model_type to qwen4_exp before the host mapping runs
#     makes vLLM build the Qwen4ExpMTP draft (n_predict=mtp_num_hidden_layers,
#     hc_mult=hc_count) exactly as it does for qwen4_exp.
#
# Affected versions: vLLM 0.35.0
# Remove at: upstream adds qwen4_moe / qwen4_moe_text to the MTP model_type set
#     in vllm/config/speculative.py (hf_config_override).
# -----------------------------------------------------------------------------
"""Enable MTP speculative decoding for Qwen4Moe (Qwen4-35B-A3B)."""
from vllm.config import SpeculativeConfig

_QWEN4_MOE_MODEL_TYPES = ("qwen4_moe", "qwen4_moe_text")


def _enable_qwen4_moe_mtp() -> None:
    """Map the Qwen4Moe model_type onto the qwen4_exp MTP path."""
    if getattr(SpeculativeConfig, "_mars_qwen4_moe_mtp_applied", False):
        return
    original = SpeculativeConfig.hf_config_override

    def hf_config_override(hf_config, transformers_mtp_overrides=None):
        if getattr(hf_config, "model_type", None) in _QWEN4_MOE_MODEL_TYPES:
            hf_config.model_type = "qwen4_exp"
        return original(hf_config, transformers_mtp_overrides)

    SpeculativeConfig.hf_config_override = staticmethod(hf_config_override)
    SpeculativeConfig._mars_qwen4_moe_mtp_applied = True


_enable_qwen4_moe_mtp()
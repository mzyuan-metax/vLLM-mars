# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import (
    FusedMoEConfig,
)
from vllm_mars.model_executor.layers.fused_moe.all2all_utils import (
    maybe_make_prepare_finalize,
)
from vllm.model_executor.utils import replace_parameter
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp4Static,
)

TRITON_BACKENDS = (
    Mxfp4MoeBackend.TRITON,
    Mxfp4MoeBackend.TRITON_UNFUSED,
    # These aiter Triton kernels share the triton_kernels weight format
    Mxfp4MoeBackend.AITER_TRITON_MXFP4_BF16,
    Mxfp4MoeBackend.AITER_TRITON_MXFP4_MXFP8,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    _backend_activation_key,
    _validate_mxfp4_experts_config,
)

logger = init_logger(__name__)


def backend_to_kernel_cls(
    backend: Mxfp4MoeBackend,
) -> list[type[mk.FusedMoEExperts]]:
    if backend in B12X_BACKENDS:
        from vllm.model_executor.layers.fused_moe.b12x import B12xExperts

        return [B12xExperts]

    elif backend == Mxfp4MoeBackend.DEEPGEMM_MXFP4:
        from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
            DeepGemmFP4Experts,
        )

        return [DeepGemmFP4Experts]

    elif backend in (
        Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_BF16,
        Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8,
    ):
        from vllm.model_executor.layers.fused_moe.experts.trtllm_mxfp4_moe import (
            TrtLlmMxfp4ExpertsModular,
            TrtLlmMxfp4ExpertsMonolithic,
            TrtLlmMxfp4Mxfp8ExpertsModular,
        )

        # NOTE: prefer Monolithic > Modular, so return Monolithic first.
        return [
            TrtLlmMxfp4ExpertsMonolithic,
            TrtLlmMxfp4Mxfp8ExpertsModular,
            TrtLlmMxfp4ExpertsModular,
        ]

    elif backend in (
        Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_BF16,
        Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_MXFP8,
    ):
        from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutlass_moe import (  # noqa: E501
            FlashInferExperts,
        )

        return [FlashInferExperts]

    elif backend == Mxfp4MoeBackend.FLASHINFER_CUTEDSL_MXFP4_MXFP8:
        from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_mxfp4_moe import (  # noqa: E501
            FlashInferCuteDSLMxfp4Experts,
        )

        return [FlashInferCuteDSLMxfp4Experts]

    elif backend == Mxfp4MoeBackend.CUTLASS_MXFP4_MXFP4:
        from vllm.model_executor.layers.fused_moe.experts.cutlass_moe import (
            CutlassExpertsMxfp4,
        )

        return [CutlassExpertsMxfp4]

    elif backend == Mxfp4MoeBackend.TRITON:
        from vllm.model_executor.layers.fused_moe.experts.gpt_oss_triton_kernels_moe import (  # noqa: E501
            OAITritonExperts,
            OAITritonMxfp4ExpertsMonolithic,
        )

        # NOTE: prefer Monolithic > Modular, so return Monolithic first.
        return [OAITritonMxfp4ExpertsMonolithic, OAITritonExperts]

    elif backend == Mxfp4MoeBackend.TRITON_UNFUSED:
        from vllm.model_executor.layers.fused_moe.experts.gpt_oss_triton_kernels_moe import (  # noqa: E501
            UnfusedOAITritonExperts,
        )

        return [UnfusedOAITritonExperts]

    elif backend == Mxfp4MoeBackend.HUMMING:
        from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
            BatchedHummingGroupedExperts,
            HummingGroupedExperts,
            HummingIndexedExperts,
        )

        return [
            BatchedHummingGroupedExperts,
            HummingGroupedExperts,
            HummingIndexedExperts,
        ]

    elif backend == Mxfp4MoeBackend.MARLIN:
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
            MarlinExperts,
        )

        return [MarlinExperts]

    elif backend == Mxfp4MoeBackend.BATCHED_MARLIN:
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
            BatchedMarlinExperts,
        )

        return [BatchedMarlinExperts]

    elif backend == Mxfp4MoeBackend.AITER_MXFP4_BF16:
        from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
            AiterMxfp4Experts,
        )

        return [AiterMxfp4Experts]

    elif backend == Mxfp4MoeBackend.AITER_MXFP4_MXFP8:
        from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
            AiterMxfp4Mxfp8Experts,
        )

        return [AiterMxfp4Mxfp8Experts]

    elif backend == Mxfp4MoeBackend.AITER_FLYDSL_MXFP4_BF16:
        from vllm.model_executor.layers.fused_moe.experts.aiter_flydsl_mxfp4_moe import (  # noqa: E501
            AiterFlydslMxfp4Experts,
        )

        return [AiterFlydslMxfp4Experts]

    elif backend == Mxfp4MoeBackend.AITER_TRITON_MXFP4_BF16:
        from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a16_moe import (
            AiterW4A16ExpertsMonolithic,
        )

        return [AiterW4A16ExpertsMonolithic]

    elif backend == Mxfp4MoeBackend.AITER_TRITON_MXFP4_BF16_UNFUSED:
        from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a16_moe import (
            AiterW4A16Experts,
        )

        return [AiterW4A16Experts]

    elif backend == Mxfp4MoeBackend.AITER_MXFP4_FP8:
        from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a8_moe import (
            AiterW4A8ExpertsMonolithic,
        )

        return [AiterW4A8ExpertsMonolithic]

    elif backend == Mxfp4MoeBackend.AITER_TRITON_MXFP4_MXFP8:
        from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a8_moe import (
            AiterTritonMxfp4Mxfp8Experts,
        )

        return [AiterTritonMxfp4Mxfp8Experts]

    elif backend == Mxfp4MoeBackend.AITER_MXFP4_MXFP4:
        from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
            AiterMxfp4Experts,
        )

        return [AiterMxfp4Experts]

    elif backend == Mxfp4MoeBackend.AITER_TRITON_MXFP4_MXFP4:
        from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a4_moe import (
            AiterW4A4Experts,
            AiterW4A4ExpertsMonolithic,
        )

        return [AiterW4A4ExpertsMonolithic, AiterW4A4Experts]

    elif backend == Mxfp4MoeBackend.XPU:
        from vllm.model_executor.layers.fused_moe.experts.xpu_moe import XPUExpertsMxFp4

        return [XPUExpertsMxFp4]

    elif backend == Mxfp4MoeBackend.ZEN_CPU:
        from vllm.model_executor.layers.fused_moe.experts.zentorch_moe import (
            ZentorchExpertsMxfp4,
        )

        return [ZentorchExpertsMxfp4]

    elif backend == Mxfp4MoeBackend.CPU:
        from vllm.model_executor.layers.fused_moe.experts.cpu_moe import CPUExpertsMxfp4

        return [CPUExpertsMxfp4]

    elif backend == Mxfp4MoeBackend.EMULATION:
        from vllm.model_executor.layers.fused_moe.experts.ocp_mx_emulation_moe import (
            OCP_MXQuantizationEmulationTritonExperts,
        )

        return [OCP_MXQuantizationEmulationTritonExperts]

    elif backend in FLASHINFER_MOE_EP_MXFP4_BACKENDS:
        from vllm.model_executor.layers.fused_moe.experts.flashinfer_moe_ep import (  # noqa: E501
            FlashInferMoeEpExperts,
        )

        return [TritonExperts]

    else:
        raise ValueError(f"Unknown MXFP4 MoE backend: {backend.value}")


def map_mxfp4_backend(runner_backend: MoEBackend) -> list[Mxfp4MoeBackend]:
    """Map a moe_backend string to its candidate Mxfp4MoeBackends.

    Vendor families return all activation variants; the caller picks one
    via `activation_key` and `is_supported_config`.
    """
    mapping: dict[str, list[Mxfp4MoeBackend]] = {
        "b12x": list(B12X_BACKENDS),
        "cutlass": [Mxfp4MoeBackend.CUTLASS_MXFP4_MXFP4],
        "deep_gemm": [Mxfp4MoeBackend.DEEPGEMM_MXFP4],
        "flashinfer_trtllm": [
            Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_BF16,
            Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8,
        ],
        "flashinfer_trtllm_afp8": [Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8],
        "flashinfer_cutlass": [
            Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_BF16,
            Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_MXFP8,
        ],
        "flashinfer_cutlass_afp8": [Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_MXFP8],
        "flashinfer_cutedsl": [Mxfp4MoeBackend.FLASHINFER_CUTEDSL_MXFP4_MXFP8],
        "flashinfer_moe_ep_cutedsl": [Mxfp4MoeBackend.FLASHINFER_MOE_EP_CUTEDSL],
        "flashinfer_moe_ep_mega_deep_gemm": [
            Mxfp4MoeBackend.FLASHINFER_MOE_EP_DEEP_GEMM
        ],
        "triton": [Mxfp4MoeBackend.TRITON],
        "triton_unfused": [Mxfp4MoeBackend.TRITON_UNFUSED],
        "humming": [Mxfp4MoeBackend.HUMMING],
        "marlin": [Mxfp4MoeBackend.MARLIN],
        "aiter": [
            Mxfp4MoeBackend.AITER_MXFP4_MXFP8,
            Mxfp4MoeBackend.AITER_MXFP4_BF16,
            Mxfp4MoeBackend.AITER_TRITON_MXFP4_BF16,
            Mxfp4MoeBackend.AITER_MXFP4_FP8,
            Mxfp4MoeBackend.AITER_MXFP4_MXFP4,
            Mxfp4MoeBackend.AITER_TRITON_MXFP4_MXFP4,
            Mxfp4MoeBackend.AITER_TRITON_MXFP4_MXFP8,
            Mxfp4MoeBackend.AITER_TRITON_MXFP4_BF16_UNFUSED,
        ],
        "aiter_triton_mxfp4_bf16": [Mxfp4MoeBackend.AITER_TRITON_MXFP4_BF16],
        "aiter_mxfp4_fp8": [Mxfp4MoeBackend.AITER_MXFP4_FP8],
        "aiter_triton_mxfp4_mxfp4": [Mxfp4MoeBackend.AITER_TRITON_MXFP4_MXFP4],
        "aiter_triton_mxfp4_mxfp8": [Mxfp4MoeBackend.AITER_TRITON_MXFP4_MXFP8],
        "aiter_mxfp4_mxfp4": [Mxfp4MoeBackend.AITER_MXFP4_MXFP4],
        "aiter_flydsl_mxfp4_bf16": [Mxfp4MoeBackend.AITER_FLYDSL_MXFP4_BF16],
        "xpu": [Mxfp4MoeBackend.XPU],
        "cpu": [Mxfp4MoeBackend.CPU],
        "emulation": [Mxfp4MoeBackend.EMULATION],
    }
    if backends := mapping.get(runner_backend):
        return backends
    raise ValueError(
        f"moe_backend='{runner_backend}' is not supported for MXFP4 MoE. "
        f"Expected one of {list(mapping.keys())}."
    )


def _get_priority_backends_for_gpt_oss() -> list[Mxfp4MoeBackend]:
    """Available backends in priority order, BF16-act variant before
    activation-quantized variant within each vendor family."""
    if current_platform.is_xpu():
        return [Mxfp4MoeBackend.XPU]

    _AVAILABLE_BACKENDS = [
        Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_BF16,
        Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8,
        Mxfp4MoeBackend.AITER_MXFP4_MXFP8,
        Mxfp4MoeBackend.AITER_MXFP4_BF16,
        Mxfp4MoeBackend.AITER_TRITON_MXFP4_BF16,
        Mxfp4MoeBackend.AITER_MXFP4_FP8,
        Mxfp4MoeBackend.AITER_MXFP4_MXFP4,
        Mxfp4MoeBackend.AITER_TRITON_MXFP4_MXFP4,
        Mxfp4MoeBackend.TRITON,
        Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_BF16,
        Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_MXFP8,
        Mxfp4MoeBackend.CUTLASS_MXFP4_MXFP4,
        Mxfp4MoeBackend.DEEPGEMM_MXFP4,
        # TRITON_UNFUSED has bug with MTP support
        # TODO re-enable after kernel is fixed
        # TRITON_UNFUSED
        Mxfp4MoeBackend.MARLIN,
        Mxfp4MoeBackend.BATCHED_MARLIN,
        Mxfp4MoeBackend.HUMMING,
        Mxfp4MoeBackend.ZEN_CPU,
        Mxfp4MoeBackend.CPU,
        Mxfp4MoeBackend.EMULATION,
    ]
    if current_platform.is_cuda() and (
        current_platform.is_device_capability_family(110)
        or current_platform.is_device_capability_family(120)
    ):
        # Keep TRITON as an opt-in. Consumer Blackwell: the OAI Triton kernels
        # run but their 99KB shared memory budget caps them at small tiles, so
        # MARLIN prefills ~10% faster at equal decode throughput. Jetson Thor
        # (SM110): MARLIN stays the default as it has not been benchmarked.
        _AVAILABLE_BACKENDS.remove(Mxfp4MoeBackend.TRITON)
        _AVAILABLE_BACKENDS.insert(
            _AVAILABLE_BACKENDS.index(Mxfp4MoeBackend.BATCHED_MARLIN) + 1,
            Mxfp4MoeBackend.TRITON,
        )
    if current_platform.is_cuda() and current_platform.is_device_capability_family(120):
        _AVAILABLE_BACKENDS.remove(Mxfp4MoeBackend.HUMMING)
        _AVAILABLE_BACKENDS.insert(
            _AVAILABLE_BACKENDS.index(Mxfp4MoeBackend.MARLIN),
            Mxfp4MoeBackend.HUMMING,
        )
    return prioritize_humming(_AVAILABLE_BACKENDS)


def _get_priority_backends() -> list[Mxfp4MoeBackend]:
    """Get available backends in priority order. SM100+ prefers DeepGEMM FP4 /
    TRTLLM MXFP8; SM90 falls through to Humming or Marlin (the
    backend-level ``is_supported_config`` check filters by device capability).
    """
    _AVAILABLE_BACKENDS = [
        Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8,
        Mxfp4MoeBackend.FLASHINFER_CUTEDSL_MXFP4_MXFP8,
        Mxfp4MoeBackend.DEEPGEMM_MXFP4,
        # TRITON_UNFUSED has bug with MTP support
        # TODO re-enable after kernel is fixed
        # TRITON_UNFUSED
        Mxfp4MoeBackend.MARLIN,
        Mxfp4MoeBackend.BATCHED_MARLIN,
        Mxfp4MoeBackend.HUMMING,
    ]
    return prioritize_humming(_AVAILABLE_BACKENDS)


def _backend_activation_key(backend: Mxfp4MoeBackend) -> QuantKey | None:
    """Map backend to the activation key used for selection."""
    if backend == Mxfp4MoeBackend.DEEPGEMM_MXFP4:
        return kFp8Dynamic128Sym
    if backend == Mxfp4MoeBackend.B12X_MXFP4_MXFP8:
        return kMxfp8Dynamic
    if backend == Mxfp4MoeBackend.AITER_MXFP4_MXFP8:
        # TODO: Use the real activation key once selection can preserve priority.
        return None
    if backend in (
        Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8,
        Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_MXFP8,
        Mxfp4MoeBackend.AITER_TRITON_MXFP4_MXFP8,
        Mxfp4MoeBackend.FLASHINFER_CUTEDSL_MXFP4_MXFP8,
    ):
        return kMxfp8Dynamic
    if backend == Mxfp4MoeBackend.AITER_MXFP4_FP8:
        return kFp8StaticTensorSym
    if backend in (
        Mxfp4MoeBackend.AITER_MXFP4_MXFP4,
        Mxfp4MoeBackend.AITER_TRITON_MXFP4_MXFP4,
        Mxfp4MoeBackend.CUTLASS_MXFP4_MXFP4,
    ):
        return kMxfp4Dynamic
    if backend == Mxfp4MoeBackend.XPU and current_platform.is_xpu():
        from vllm.model_executor.layers.fused_moe.experts.xpu_moe import XPUExpertsMxFp4

        return XPUExpertsMxFp4.activation_key()
    return None  # BF16 activation


def _user_moe_activation_override() -> QuantKey | None:
    """User's MoE activation override from quantization_config, or None."""
    return user_activation_override("moe", get_current_vllm_config_or_none())[0]


def _user_moe_activation_override_is_set() -> bool:
    """Whether the user set the MoE activation, explicit `null` included."""
    return user_activation_override("moe", get_current_vllm_config_or_none())[1]


def _resolve_activation_key(
    model_activation_key: QuantKey | None,
) -> QuantKey | None:
    """Apply `--quantization-config.moe.activation` to the checkpoint's
    activation key. An explicit override wins, `null` included (BF16)."""
    user_override = _user_moe_activation_override()
    if user_override is None and not _user_moe_activation_override_is_set():
        return model_activation_key
    if model_activation_key is not None and model_activation_key != user_override:
        logger.warning_once(
            "Overriding the checkpoint MoE activation=%s with "
            "quantization_config.moe.activation=%s.",
            model_activation_key,
            user_override,
        )
    return user_override


def resolve_default_moe_activation_key(
    default_activation_key: QuantKey | None,
) -> QuantKey | None:
    """Combine an activation key the model only defaults to with the user
    override, which takes precedence (`null` included, BF16). Unlike
    `_resolve_activation_key`, a disagreement is not a conflict: nothing in the
    checkpoint depends on the default."""
    if not _user_moe_activation_override_is_set():
        return default_activation_key
    return _user_moe_activation_override()


def _aiter_deferred_activation_key(
    backend: Mxfp4MoeBackend, config: FusedMoEConfig, activation_key: QuantKey | None
) -> QuantKey | None:
    """Resolve the MXFP8 activation quantization MoRI EPv1 runs before dispatch.

    Only the interleaved (non-SiTU, non-a4w4) path can defer to MoRI.
    The token-count backend requires an explicit MXFP8 override; the fixed
    MXFP8 backend can also use the model's default activation key.
    Raise if the experts cannot guarantee an explicit user request.
    """
    user_requested = _user_moe_activation_override_is_set()
    if activation_key is None and not user_requested:
        return None

    from vllm._aiter_ops import rocm_aiter_ops

    if config.activation == MoEActivation.SITU:
        computed_key = {"a8w4": kMxfp8Dynamic, "a4w4": kMxfp4Dynamic}.get(
            rocm_aiter_ops.get_fused_moe_situv2_activation()
        )
    elif config.use_mxfp4_w4a4_dsv4:
        computed_key = kMxfp4Dynamic
    elif config.activation == MoEActivation.RELU2_NO_MUL:
        # BF16 only: the higher-precision fallback of a requested MXFP8, which
        # VLLM_STRICT_QUANT_SCHEME forbids
        if activation_key == kMxfp8Dynamic and not envs.VLLM_STRICT_QUANT_SCHEME:
            return None
        computed_key = None
    elif (
        activation_key == kMxfp8Dynamic
        and (backend == Mxfp4MoeBackend.AITER_MXFP4_MXFP8 or user_requested)
        and config.use_mori_epv1_kernels
    ):
        return kMxfp8Dynamic
    elif backend == Mxfp4MoeBackend.AITER_MXFP4_MXFP8:
        computed_key = kMxfp8Dynamic
    else:
        # Without explicit MXFP8 dispatch, AITER chooses by token count.
        if user_requested:
            requested = "null (BF16)" if activation_key is None else activation_key
            raise ValueError(
                f"quantization_config.moe.activation={requested} cannot run on "
                f"{backend.value} experts, which choose BF16 or MXFP8 by token count."
            )
        return None
    if activation_key != computed_key and user_requested:
        requested = "null (BF16)" if activation_key is None else activation_key
        computed = "null (BF16)" if computed_key is None else computed_key
        raise ValueError(
            f"quantization_config.moe.activation={requested} cannot run on "
            f"{backend.value} experts in this "
            f"configuration, which compute with activation={computed}."
        )
    return None


def _humming_lacks_activation(
    activation_key: QuantKey | None, activation_override_is_set: bool
) -> bool:
    """MXFP4 activations need SM100. Hopper's WGMMA kernels need FP32 input
    scales, so they run only a checkpoint's MXFP8, as block FP8."""
    if envs.VLLM_HUMMING_INPUT_QUANT_CONFIG:
        return False
    if activation_key == kMxfp4Dynamic:
        return not current_platform.has_device_capability(100)
    return (
        activation_key == kMxfp8Dynamic
        and activation_override_is_set
        and current_platform.is_device_capability_family(90)
    )


def _resolve_humming_activation_key(
    activation_key: QuantKey | None,
    *,
    activation_override_is_set: bool,
) -> QuantKey | None:
    """Resolve Humming's default activation format before weight conversion."""
    if _humming_lacks_activation(activation_key, activation_override_is_set):
        if activation_override_is_set or envs.VLLM_STRICT_QUANT_SCHEME:
            raise ValueError(
                f"moe_backend='humming' does not support activation={activation_key} "
                f"on {current_platform.device_name}."
            )
        _log_bf16_fallback(Mxfp4MoeBackend.HUMMING, kMxfp4Dynamic)
        return None
    if (
        activation_key == kMxfp8Dynamic
        and not activation_override_is_set
        and not envs.VLLM_HUMMING_INPUT_QUANT_CONFIG
        and current_platform.is_device_capability_family(90)
    ):
        logger.info_once(
            "Running MXFP8 MoE activations as block FP8 (group 128) on Hopper."
        )
        return kFp8Dynamic128Sym
    return activation_key


def _applies_requested_activation(
    backend: Mxfp4MoeBackend, requested_activation_key: QuantKey | None
) -> bool:
    """Whether `backend` quantizes activations to the requested key itself
    rather than to a key of its own."""
    # Humming quantizes activations itself to the user's override.
    return backend == Mxfp4MoeBackend.EMULATION or (
        backend == Mxfp4MoeBackend.HUMMING
        and requested_activation_key == _user_moe_activation_override()
    )


def _warn_on_bf16_fallback(
    backend: Mxfp4MoeBackend, requested_activation_key: QuantKey | None
) -> None:
    if (
        requested_activation_key is not None
        and backend != Mxfp4MoeBackend.HUMMING
        and not _applies_requested_activation(backend, requested_activation_key)
        and _backend_activation_key(backend) is None
        and backend != Mxfp4MoeBackend.AITER_MXFP4_MXFP8
    ):
        _log_bf16_fallback(backend, requested_activation_key)


def _log_bf16_fallback(backend: Mxfp4MoeBackend, requested_key: QuantKey) -> None:
    logger.warning_once(
        "Requested MXFP4 MoE activation=%s. Falling back to '%s' with BF16 "
        "activations. Set "
        "VLLM_STRICT_QUANT_SCHEME=1 to forbid this fallback.",
        requested_key,
        backend.value,
    )


def _warn_on_humming_bf16_fallback(
    layer: torch.nn.Module, requested_key: QuantKey | None
) -> None:
    if requested_key is None:
        return

    from vllm.utils.humming import InputQuantizationMode

    if all(
        schema.a_dtype is None
        or schema.a_dtype.num_bits == 16
        or schema.input_quant_mode == InputQuantizationMode.Disabled
        for schema in layer.input_schemas.values()
    ):
        logger.warning_once(
            "Humming is using unquantized activations for MXFP4 MoE "
            "(requested activation=%s).",
            requested_key,
        )


class Mxfp4MoEKernelOracle(MoEKernelOracle[Mxfp4MoeBackend]):
    """MXFP4 MoE backend selection for one deployment configuration."""

    name = "Mxfp4"
    placeholder_backend = Mxfp4MoeBackend.NONE

    def backend_to_kernel_cls(
        self, backend: Mxfp4MoeBackend
    ) -> list[type[mk.FusedMoEExperts]]:
        return backend_to_kernel_cls(backend)


def _requested_kernel_cls(
    backend: Mxfp4MoeBackend,
    config: FusedMoEConfig,
) -> list[type[mk.FusedMoEExperts]]:
    """Kernel classes for an explicitly requested backend. The LoRA-aware
    TRT-LLM experts are opt-in: "auto" keeps its current LoRA selection."""
    candidates = backend_to_kernel_cls(backend)
    if not config.is_lora_enabled or backend not in TRTLLM_BACKENDS:
        return candidates
    if backend == Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8:
        raise ValueError(
            Mxfp4MoEKernelOracle(config, kMxfp4Static).make_log_unsupported(
                backend,
                "expert LoRA is not supported with MXFP8 activations; use "
                "moe_backend='flashinfer_trtllm'",
            )
        )
    from vllm.model_executor.layers.fused_moe.experts.trtllm_lora_moe import (
        TrtLlmMxfp4LoRAExperts,
    )

    return [TrtLlmMxfp4LoRAExperts, *candidates]


def _filter_by_activation(
    backends: list[Mxfp4MoeBackend],
    requested_activation_key: QuantKey | None,
) -> list[Mxfp4MoeBackend]:
    """Pick variants matching `requested_activation_key`, followed by BF16
    variants as a higher-precision fallback unless VLLM_STRICT_QUANT_SCHEME
    forbids it; without one, prefer BF16 if the list has any, else keep explicit
    non-BF16 picks (e.g. the `_afp8` aliases). An explicit BF16 override rules
    out quantized-only backends."""
    override_is_set = _user_moe_activation_override_is_set()
    if (
        Mxfp4MoeBackend.HUMMING in backends
        and (envs.VLLM_STRICT_QUANT_SCHEME or override_is_set)
        and _humming_lacks_activation(requested_activation_key, override_is_set)
    ):
        backends = [b for b in backends if b != Mxfp4MoeBackend.HUMMING]
    bf16 = [b for b in backends if _backend_activation_key(b) is None]
    if requested_activation_key is not None:
        matching = [
            b
            for b in backends
            if _backend_activation_key(b) == requested_activation_key
            or b == Mxfp4MoeBackend.EMULATION
        ]
        if envs.VLLM_STRICT_QUANT_SCHEME:
            bf16 = [
                b
                for b in bf16
                if _applies_requested_activation(b, requested_activation_key)
            ]
        return matching + [b for b in bf16 if b not in matching]
    if bf16:
        return bf16
    if override_is_set and _user_moe_activation_override() is None:
        return []
    return backends


def _get_requested_backends(
    runner_backend: MoEBackend,
    requested_activation_key: QuantKey | None,
) -> list[Mxfp4MoeBackend]:
    backends = map_mxfp4_backend(runner_backend)
    if runner_backend == "b12x":
        if envs.VLLM_B12X_MOE_FP4_FORCE_A16:
            backends = [Mxfp4MoeBackend.B12X_MXFP4_BF16]
        # An explicit override, including BF16, must pass the activation filter.
        if _user_moe_activation_override_is_set():
            return _filter_by_activation(backends, requested_activation_key)
        # With no requested activation, keep b12x's backend order.
        if requested_activation_key is None:
            return backends
        # Outside strict mode, b12x can choose its precision for MXFP4 checkpoints.
        if (
            requested_activation_key == kMxfp4Dynamic
            and not envs.VLLM_STRICT_QUANT_SCHEME
        ):
            return backends
    return _filter_by_activation(backends, requested_activation_key)


def select_mxfp4_moe_backend(
    config: FusedMoEConfig,
    activation_key: QuantKey | None = None,
    *,
    prefer_native_bf16: bool = False,
) -> tuple[Mxfp4MoeBackend, type[mk.FusedMoEExperts]]:
    """Select the primary MXFP4 MoE backend.

    Args:
        config: MoE configuration
        activation_key: Optional activation quantization key declared by
            the checkpoint. Backends that match it are preferred, with BF16
            activation backends as a fallback.
            Use kFp8StaticTensorSym for W4A8 scheme.
        prefer_native_bf16: Try native BF16 kernels before emulation for
            checkpoint-default MXFP4 activations in non-strict auto selection.

    Note: Shape-specific fallbacks may still occur at runtime.
    Returns `NONE` and a placeholder experts class for requantization sources.

    """
    # TODO: migrate to oracle base method.
    source = Mxfp4MoEKernelOracle.maybe_skip_for_requantization_source()
    if source is not None:
        return source

    runner_backend = config.moe_backend
    requested_activation_key = _resolve_activation_key(activation_key)

    activation_format = config.activation_format

    if runner_backend != "auto":
        requested_backends = _get_requested_backends(
            runner_backend, requested_activation_key
        )
        if activation_format.is_batched:
            requested_backends = [
                Mxfp4MoeBackend.BATCHED_MARLIN if b == Mxfp4MoeBackend.MARLIN else b
                for b in requested_backends
            ]
        if not requested_backends:
            strict = (
                " (VLLM_STRICT_QUANT_SCHEME=1 forbids running it with BF16 activations)"
                if envs.VLLM_STRICT_QUANT_SCHEME
                else ""
            )
            raise ValueError(
                f"moe_backend={runner_backend!r} does not support "
                f"activation={requested_activation_key}{strict}"
            )
        oracle = Mxfp4MoEKernelOracle(config, kMxfp4Static, requested_activation_key)
        last_error: Exception | None = None
        for requested_backend in requested_backends:
            act_key = (
                requested_activation_key
                if requested_backend == Mxfp4MoeBackend.EMULATION
                else _backend_activation_key(requested_backend)
            )
            try:
                selected = oracle.return_or_raise(
                    requested_backend,
                    kernel_classes=_requested_kernel_cls(requested_backend, config),
                    activation_key=act_key,
                )
            except ValueError as e:
                last_error = e
            else:
                _warn_on_bf16_fallback(requested_backend, requested_activation_key)
                return selected
        assert last_error is not None
        raise last_error

    # Select kernels in order of backend.
    AVAILABLE_BACKENDS = _filter_by_activation(
        _get_priority_backends_for_gpt_oss(), requested_activation_key
    )
    if (
        prefer_native_bf16
        and requested_activation_key == kMxfp4Dynamic
        and not envs.VLLM_STRICT_QUANT_SCHEME
        and not _user_moe_activation_override_is_set()
    ):
        AVAILABLE_BACKENDS.sort(
            key=lambda backend: backend == Mxfp4MoeBackend.EMULATION
        )

    unsupported_reasons: list[tuple[Mxfp4MoeBackend, str | None]] = []
    oracle = Mxfp4MoEKernelOracle(config, kMxfp4Static, requested_activation_key)
    for backend in AVAILABLE_BACKENDS:
        # EMULATION takes the requested key, other backends use their own
        act_key = (
            requested_activation_key
            if backend == Mxfp4MoeBackend.EMULATION
            else _backend_activation_key(backend)
        )
        kernel_cls, rejected = oracle.try_backend(backend, activation_key=act_key)
        if kernel_cls is not None:
            logger.debug_once(oracle.make_log_backend(backend))
            _warn_on_bf16_fallback(backend, requested_activation_key)
            return backend, kernel_cls
        unsupported_reasons.extend((backend, reason) for _, reason in rejected)

    unsupported_log = "; ".join(
        [
            f"backend: {backend.value}, reason: {reason}"
            for backend, reason in unsupported_reasons
        ]
    )
    raise NotImplementedError(
        "No MXFP4 MoE backend supports the deployment configuration. "
        f"weight_key=kMxfp4Static, activation_key={activation_key}. "
        f"Candidate backends were: "
        f"{[backend.value for backend in AVAILABLE_BACKENDS]}. "
        f"Unsupported reasons: {unsupported_log}. "
    )


def select_deepseek_v4_mxfp4_moe_backend(
    config: FusedMoEConfig,
) -> tuple[Mxfp4MoeBackend, type[mk.FusedMoEExperts] | None]:
    """Select the MXFP4 MoE backend with MXFP8 activation as top priority.
    Falls back through BF16 and other backends.
    """
    activation_format = (
        mk.FusedMoEActivationFormat.BatchedExperts
        if config.use_batched_activation_format
        else mk.FusedMoEActivationFormat.Standard
    )

    priority_backends = _get_priority_backends()

    # Iterate priority backends: TRTLLM MXFP8, then Triton.
    for backend in priority_backends:
        activation_key = _backend_activation_key(backend)
        for k_cls in backend_to_kernel_cls(backend):
            supported, reason = k_cls.is_supported_config(
                k_cls, config, kMxfp4Static, activation_key, activation_format
            )
            if supported:
                logger.info_once("Using %s MXFP4 MoE backend.", backend.value)
                return backend, k_cls
            else:
                logger.debug_once(
                    "MXFP4 MoE backend %s does not support the deployment configuration: %s",
                    backend.value,
                    reason,
                )

    raise NotImplementedError(
        "No MXFP4 MoE backend supports the deployment configuration."
    )


def mxfp4_round_up_hidden_size_and_intermediate_size(
    backend: Mxfp4MoeBackend,
    hidden_size: int,
    intermediate_size: int,
    activation: MoEActivation | None = None,
) -> tuple[int, int]:
    """Round up hidden_size and intermediate_size based on backend requirements."""
    if backend in FLASHINFER_MOE_EP_MXFP4_BACKENDS:
        # The megakernel takes the model's dimensions and validates them itself.
        return hidden_size, intermediate_size
    if backend in B12X_BACKENDS:
        # b12x plans for the exact model dimensions. B12xExperts validates the
        # required MXFP4 block alignment before selecting the backend.
        return hidden_size, intermediate_size
    if backend == Mxfp4MoeBackend.EMULATION:
        # Emulation has no kernel tile; it only needs OCP MX block alignment so the
        # per-block scale buffers (`dim // OCP_MX_BLOCK_SIZE`) aren't floor-truncated
        # by a non-block-aligned TP/DP shard (e.g. 2880 // 4 = 720).
        intermediate_size = round_up(intermediate_size, OCP_MX_BLOCK_SIZE)
        hidden_size = round_up(hidden_size, OCP_MX_BLOCK_SIZE)
    elif backend == Mxfp4MoeBackend.DEEPGEMM_MXFP4:
        # DeepGEMM requires M/N/K alignment
        intermediate_size = round_up(intermediate_size, 128)
        hidden_size = round_up(hidden_size, 128)
    elif backend == Mxfp4MoeBackend.CUTLASS_MXFP4_MXFP4:
        # CUTLASS scale tiles cover 128 rows by 128 elements
        intermediate_size = round_up(intermediate_size, 128)
        hidden_size = round_up(hidden_size, 128)
    elif backend in (Mxfp4MoeBackend.MARLIN, Mxfp4MoeBackend.BATCHED_MARLIN):
        intermediate_size = round_up(intermediate_size, 128)
        if current_platform.is_xpu():
            hidden_size = round_up(hidden_size, 128)
        else:
            hidden_size = round_up(hidden_size, 256)
    elif backend in TRTLLM_BACKENDS:
        intermediate_size = round_up(intermediate_size, 128)
        hidden_size = round_up(hidden_size, 256)
    elif backend in (
        Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_BF16,
        Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_MXFP8,
        Mxfp4MoeBackend.FLASHINFER_CUTEDSL_MXFP4_MXFP8,
    ):
        intermediate_size = round_up(intermediate_size, 128)
        hidden_size = round_up(hidden_size, 128)
    elif current_platform.is_rocm():
        from vllm.platforms.rocm import get_cdna_version

        is_situ_or_silu = activation in (
            MoEActivation.SITU,
            MoEActivation.SILU,
        )

        # K3's AITER A16W4 SiTU kernel handles K3's native intermediate size
        # (moe_intermediate 3072; e.g. 384/partition at TP8). Align to 128
        # rather than the generic ROCm 256 round-up, which would inflate
        # weights and OOM.
        aiter_uses_128 = backend in (
            Mxfp4MoeBackend.AITER_MXFP4_BF16,
            Mxfp4MoeBackend.AITER_MXFP4_MXFP8,
            Mxfp4MoeBackend.AITER_FLYDSL_MXFP4_BF16,
        )

        # matmul_ogs uses block_k=128 for MXFP4 on pre-CDNA4 GPUs.
        # CDNA4's F16xMXFP4 configuration uses block_k=256.
        triton_uses_128 = (
            backend == Mxfp4MoeBackend.TRITON_UNFUSED and get_cdna_version() != 4
        )
        aiter_w4a4 = backend == Mxfp4MoeBackend.AITER_MXFP4_MXFP4

        intermediate_alignment = (
            128
            if aiter_w4a4 or (is_situ_or_silu and (aiter_uses_128 or triton_uses_128))
            else 256
        )
        # W4A4 stage 1 still requires a 256-aligned hidden dimension.
        hidden_alignment = 256 if aiter_w4a4 else intermediate_alignment

        intermediate_size = round_up(intermediate_size, intermediate_alignment)
        hidden_size = round_up(hidden_size, hidden_alignment)
    elif backend == Mxfp4MoeBackend.CPU:
        # CPU AMX kernel uses BLOCK_N=32, align to 32
        intermediate_size = round_up(intermediate_size, 32)
        hidden_size = round_up(hidden_size, 32)
    else:
        intermediate_size = round_up(intermediate_size, 64)
    return hidden_size, intermediate_size


def _interleave_gate_up_rows(t: torch.Tensor) -> torch.Tensor:
    """Interleave the gate/up rows of weights, scales, or bias along dim 1."""
    assert t.size(1) % 2 == 0, f"expected an even gate/up row count, got {t.size(1)}"
    gate, up = t.chunk(2, dim=1)
    return torch.stack((gate, up), dim=2).flatten(1, 2)


def convert_gpt_oss_weight_to_mxfp4_moe_kernel_format(
    mxfp4_backend: Mxfp4MoeBackend,
    layer: torch.nn.Module,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    w13_weight_scale: torch.Tensor,
    w2_weight_scale: torch.Tensor,
    w13_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    _cache_permute_indices: dict[torch.Size, torch.Tensor] | None = None,
    activation: MoEActivation | None = None,
    use_separated_a4w4: bool = False,
    activation_key: QuantKey | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    if mxfp4_backend == Mxfp4MoeBackend.TRITON:
        # The hctlass W4A16 GEMM consumes N-major block scales
        # (``[experts, K / 32, N]``), so transpose them here, as part of the
        # kernel-format conversion, instead of on every forward inside
        # ``hctlassEx_fused_moe_mxfp4_w4a16_gemm``. They are registered on the
        # layer so that the quantization config the experts read keeps aliasing
        # the layer's parameters.
        replace_parameter(
            layer,
            "w13_weight_scale",
            w13_weight_scale.transpose(1, 2).contiguous(),
        )
        replace_parameter(
            layer,
            "w2_weight_scale",
            w2_weight_scale.transpose(1, 2).contiguous(),
        )
        w13_weight_scale = layer.w13_weight_scale
        w2_weight_scale = layer.w2_weight_scale
        return (
            w13_weight,
            w2_weight,
            w13_weight_scale,
            w2_weight_scale,
            w13_bias,
            w2_bias,
        )
    else:
        raise ValueError(
            f"Unsupported mxfp4_backend for Mxfp4MoEMethod: {mxfp4_backend}. "
            f"Expected TRTLLM, Triton, AITER, XPU, or emulation backend."
        )


def make_mxfp4_moe_kernel(
    moe_quant_config: FusedMoEQuantConfig,
    moe_config: FusedMoEConfig,
    experts_cls: type[mk.FusedMoEExperts],
    mxfp4_backend: Mxfp4MoeBackend,
    routing_tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> mk.FusedMoEKernel:
    """Create a FusedMoEKernel for the given MXFP4 backend."""
    _validate_mxfp4_experts_config(experts_cls, moe_config, mxfp4_backend)

    is_monolithic = issubclass(experts_cls, mk.FusedMoEExpertsMonolithic)

    prepare_finalize = maybe_make_prepare_finalize(
        moe=moe_config,
        quant_config=moe_quant_config,
        routing_tables=routing_tables,
        allow_new_interface=True,
        use_monolithic=is_monolithic,
    )
    assert prepare_finalize is not None

    logger.info_once("Using %s", prepare_finalize.__class__.__name__)
    logger.info_once("Using %s", experts_cls.__name__)

    # Create Experts.
    if prepare_finalize.activation_format == mk.FusedMoEActivationFormat.BatchedExperts:
        max_num_tokens = prepare_finalize.max_num_tokens_per_rank()
        assert max_num_tokens is not None
        experts = experts_cls(
            moe_config=moe_config,
            quant_config=moe_quant_config,
            max_num_tokens=max_num_tokens,
            num_dispatchers=prepare_finalize.num_dispatchers(),
        )
    else:
        experts = experts_cls(
            moe_config=moe_config,
            quant_config=moe_quant_config,
        )
    return weights

    kernel = mk.FusedMoEKernel(
        prepare_finalize,
        experts,
    )

def make_mxfp4_moe_quant_config(
    mxfp4_backend: Mxfp4MoeBackend,
    w1_scale: Union[torch.Tensor, "PrecisionConfig"],
    w2_scale: Union[torch.Tensor, "PrecisionConfig"],
    gemm1_alpha: float | None = None,
    gemm1_beta: float | None = None,
    swiglu_limit: float | None = None,
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    a1_scale: torch.Tensor | None = None,
    a2_scale: torch.Tensor | None = None,
    layer: "RoutedExperts | None" = None,
    moe_config: FusedMoEConfig | None = None,
    activation_key: QuantKey | None = None,
) -> FusedMoEQuantConfig | None:
    """Create a FusedMoEQuantConfig for the given MXFP4 backend.

    Pass `moe_config` and the `activation_key` given to backend selection to set
    the AITER experts' `deferred_activation_key`; the user override applies to
    `activation_key` here as it does there."""
    if mxfp4_backend in FLASHINFER_MOE_EP_MXFP4_BACKENDS:
        # The megakernel quantizes activations itself and owns its scales.
        return FusedMoEQuantConfig.make("nvfp4", weight_dtype="mxfp4")
    if mxfp4_backend in (
        Mxfp4MoeBackend.B12X_MXFP4_MXFP8,
        Mxfp4MoeBackend.AITER_TRITON_MXFP4_MXFP8,
    ):
        return mxfp4_mxfp8_moe_quant_config(
            w1_bias=w1_bias,
            w2_bias=w2_bias,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            gemm1_alpha=gemm1_alpha,
            gemm1_beta=gemm1_beta,
            gemm1_clamp_limit=swiglu_limit,
        )
    if mxfp4_backend == Mxfp4MoeBackend.DEEPGEMM_MXFP4:
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            GroupShape,
        )


def mxfp4_round_up_hidden_size_and_intermediate_size(
    backend: Mxfp4MoeBackend,
    hidden_size: int,
    intermediate_size: int,
    activation: MoEActivation | None = None,
) -> tuple[int, int]:
    """Round up hidden_size and intermediate_size based on backend requirements."""
    if backend == Mxfp4MoeBackend.TRITON:
        return hidden_size, intermediate_size
    else:
        # NOTE(mars): fall back to upstream impl
        from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
            mxfp4_round_up_hidden_size_and_intermediate_size as vllm_mxfp4_round_up_hidden_size_and_intermediate_size,
        )

        return vllm_mxfp4_round_up_hidden_size_and_intermediate_size(
            backend, hidden_size, intermediate_size, activation
        )

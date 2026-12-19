# mars model registry

- Upstream baseline: vLLM `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` (v0.34.0).
- Prior baseline: mars `c67bedb8` on `master` (vLLM v0.33.0).
- Registry entry: `vllm_mars/models/__init__.py`.

The registry keeps vLLM's `ModelRegistry.register_model` extension point and resolves
every registered architecture through a local `vllm_mars.models` implementation.
Architectures and their local owners:

| Architecture | Local implementation |
| --- | --- |
| CosyVoice2ForCausalLM | `vllm_mars.models.cosyvoice2` |
| DeepSeekMTPModel / DeepseekV32MTPModel | `vllm_mars.models.deepseek_mtp` |
| DeepseekV2ForCausalLM / DeepseekV3ForCausalLM / DeepseekV32ForCausalLM / GlmMoeDsaForCausalLM | `vllm_mars.models.deepseek_v2` |
| DeepseekV4ForCausalLM / DeepSeekV4MTPModel / DSparkDraftModel | `vllm_mars.models.deepseek_v4` |
| DeepseekV41ForCausalLM / DSparkDeepseekV4ForCausalLM / DSparkV41DraftModel | `vllm_mars.models.deepseek_v41` |
| Step3p5ForCausalLM / Step3p5MTP | `vllm_mars.models.step3p5`, `vllm_mars.models.step3p5_mtp` |
| Qwen4ExpForCausalLM / Qwen4ExpForConditionalGeneration / Qwen4ExpMTP | `vllm_mars.models.qwen4_exp` |
| Glm5NextForCausalLM / Glm5NextForConditionalGeneration / Glm5NextMTPModel | `vllm_mars.models.glm5next` |
| MiniMaxM3SparseForCausalLM / MiniMaxM3SparseForConditionalGeneration / MiniMaxM3MTP / DSparkMiniMaxDraftModel | `vllm_mars.models.minimax_m3` |

The v0.34 registry continues to call `ModelRegistry.register_model`. Register each
architecture string against the local class, including MTP and DSpark aliases.
Keep draft registration in sync with the model selected by the target
speculative config. The `GlmMoeDsaForCausalLM` mapping uses the local DeepSeek
DSA implementation and shares its indexer and cache contracts.

---
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
license: other
license_name: qwen-community-1.0
license_link: LICENSE
pipeline_tag: image-text-to-text
tags:
- qwen
- moe
- quantized
- compressed-tensors
- w4a8
- int8
- int4
- autoround
- vllm
- intel-xpu
- intel-arc
---

# Qwen3.8-Flash-Next-W4A8-AutoRound

A standard AutoRound W4A8 checkpoint of [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) in compressed-tensors format: int4 routed experts, INT8 (W8A8) everywhere else that is quantized, per-token dynamic INT8 activations. Router, embeddings, n-gram tables and vision tower stay BF16 as in the base. Produced with Lumnus' [AutoRound fork](https://github.com/Lumnus/auto-round), with the INT8 activation rounding in the tuning loop.

## Who it is for

Recommended for Intel Arc Pro B70 users with the kit [github.com/Lumnus/b70-flash-next](https://github.com/Lumnus/b70-flash-next/tree/v0.35.0-b70.8) (release `v0.35.0-b70.8`, which carries the presets). Useful on any GPU with INT4/INT8 support (other Intel, AMD, NVIDIA Ampere such as the RTX 3090, and newer) with any engine that loads AutoRound / compressed-tensors INT4/INT8 checkpoints.

## Quick start

Kit presets in release `v0.35.0-b70.8` (4 cards or 2 cards, 262,144 context):

```bash
MODEL_PATH=<MODEL_PATH> VENV=/opt/b70/venv VLLM_TREE=/opt/b70/vllm-l35 \
  l35/engine/serve.sh qwen38-flash-next qfn4-l35d8d-8   # 2 cards: qfn2-l35d8d-8
```

Generic path, any engine with the support above:

```bash
vllm serve Lumnus/Qwen3.8-Flash-Next-W4A8-AutoRound --trust-remote-code
```

## Results

4 x Arc Pro B70, kit engine `l35` (vLLM 0.35.0rc2 line), 4-card preset with the drafter below, thinking off.

| measure | result |
|---|---|
| MMLU (300-question subset) / TruthfulQA MC1 (200) | 0.913 / 0.890 |
| Decode, 1 stream, code / prose | 294.1 / 126.6 tok/s |
| Decode, 16 concurrent streams (2K prompts), aggregate | 898.4 tok/s |
| Prefill, 32K prompt, uncached | 7,529 tok/s |
| KV cache capacity | 1,003,328 tokens |

Quality rows were taken on an earlier build of the same engine line.

## Drafter

Speculative decoding with [Lumnus/Qwen3.8-Flash-Next-DFlash2-INT8](https://huggingface.co/Lumnus/Qwen3.8-Flash-Next-DFlash2-INT8); the presets use it.

## Known limits

1. Stray Han characters can appear on non-Chinese prompts, as in the base; the kit presets mask them (`B70_CJK_MASK=1`).
2. Measured on B70 with the kit engine only.

Tag `v1`.

## License and attribution

Derivative of Qwen3.8-Flash-Next under the Qwen Community License 1.0; `LICENSE` is the base's, unchanged. Base model and tokenizer by the Qwen team; the quantized tensors are offered under the same license. Quantization with Lumnus' fork of [Intel AutoRound](https://github.com/intel/auto-round) (Apache-2.0). Lumnus is not affiliated with Qwen, Intel or the vLLM project.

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

# Qwen3.8-Flash-Next-W4A8-AutoRound: Qwen3.8-Flash-Next, W4A8 (int4 experts, INT8 activations)

> [!Note]
> Produced for and tested with the kit [github.com/Lumnus/b70-flash-next](https://github.com/Lumnus/b70-flash-next) (`main`), on Intel Arc Pro B70 cards. This is a generic AutoRound INT4/INT8 checkpoint in compressed-tensors format: any AutoRound INT4/INT8-capable engine can run it, or be adapted to run it. What was and was not tested is under [Known limits](#known-limits).

int4 experts with INT8 activations; INT8 attention, shared expert and head. A generic AutoRound INT4/INT8 checkpoint, produced for and tested with the b70-flash-next kit; the card lists what was measured.

This is a quantization of [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (125B parameters, 6B active, plus a 51B-parameter n-gram embedding and a 4B MTP layer, as the base card counts them; 512 experts, 10 routed and 1 shared per token). The matrix multiplies of the dense parts and of the experts run on the card's integer units: weights in INT8 or int4, per-token dynamic INT8 activations.

The repository holds one checkpoint. Later checkpoints are published as new tags of this repository (see [Revisions](#revisions)).

## What is quantized, and what is not

| part | storage | activations |
|---|---|---|
| Routed experts (gate/up/down, 512 per layer, 48 layers) | int4, symmetric, group size 128, `pack-quantized` | per-token dynamic INT8 (W4A8) |
| Attention q/k/v/o projections | INT8 weights, per channel, symmetric | per-token dynamic INT8 (W8A8) |
| Gated DeltaNet in/out projections | INT8 | INT8 |
| Shared expert (gate/up/down) and shared-expert gate | INT8 | INT8 |
| Gated residual (hyper-connection) up, down and block-inject projections | INT8 | INT8 |
| Final hyper-connection mixer, up and down | INT8 | INT8 |
| PLE key/value projection | INT8 | INT8 |
| LM head | INT8, calibrated | INT8 |
| Router (`mlp.gate`), GDN `in_proj_a` / `in_proj_b`, sparse-attention indexer projection | BF16 | BF16 |
| Token embedding, n-gram embedding tables, vision tower, MTP layer | BF16 (as in the base; the n-gram shards are byte-identical copies of the base files) | BF16 |

The `quantization_config` in `config.json` lists the exact module patterns (`compressed-tensors`, format `mixed-precision`).

Calibration of the INT8 and int4 parts is done under the INT8 activation rounding the engine applies at serving time: the tuning loop quantizes the activations the same way, not as a weight-only fit followed by activation rounding at run time.

Weight shards: `model-qfn-*.safetensors` are the quantized dense parts and experts; `src-model-*-of-00131.safetensors` are unmodified shards of the base model (the n-gram embedding tables). Both sets are listed in `model.safetensors.index.json`.

## Engine

The measured rows below were taken with the kit's engine branch `l35` (built on vLLM v0.35.0rc2) with our XPU kernels and Triton build, on Intel Arc Pro B70 cards; the checkpoint was produced for it and tested on it. The checkpoint itself is a generic AutoRound INT4/INT8 checkpoint in compressed-tensors format (format `mixed-precision`); any AutoRound INT4/INT8-capable engine can run it, or be adapted to run it.

The `chat_template.jinja` in this repository is the template the measurements used: Qwen's template for this model with an effort map added. It accepts the `reasoning_effort` values none, off, minimal, low, medium, high, xhigh and max and maps them (none and off turn thinking off; minimal maps to low; high and max map to xhigh), and it renders the same text as Qwen's template for ordinary chat, thinking and tool inputs.

Kit: [github.com/Lumnus/b70-flash-next](https://github.com/Lumnus/b70-flash-next) (`main`).

| part | version |
|---|---|
| vLLM | [`Lumnus/vllm`](https://github.com/Lumnus/vllm), release commit `34534f032e` (`v0.35.0rc2` + our line); the speed rows below were taken on its parent `8b5c7c4e0f` |
| kernels | [`Lumnus/vllm-xpu-kernels`](https://github.com/Lumnus/vllm-xpu-kernels), `0.1.18+l35.k35h.611481e14` |
| Triton | `triton-xpu 3.9.1+gitcfbcbc60.l35` (ours) on stock PyTorch 2.15 XPU |
| host stack | Intel `xe` driver, compute-runtime 26.40.40196.8, oneAPI 2026.2 |

The commit after `8b5c7c4e0f` carries one change relevant to serving: request validation accepts `reasoning_effort: "ultra"`. The 4-card preset was booted on `34534f032e` for a start and a generation only; its speed and gate rows are from `8b5c7c4e0f`. The 2-card preset was booted and gated on `34534f032e`.

How to run it:

1. Install the stack as [INSTALL.md](https://github.com/Lumnus/b70-flash-next) of the kit describes (stock packages, our two wheels, the engine tree).
2. Download this repository to `<MODEL_PATH>`.
3. Start a preset with the kit's `serve.sh`:

```bash
MODEL_PATH=<MODEL_PATH> VENV=/opt/b70/venv VLLM_TREE=/opt/b70/vllm-l35 \
  l35/engine/serve.sh qwen38-flash-next qfn4-l35d8d-8
MODEL_PATH=<MODEL_PATH> VENV=/opt/b70/venv VLLM_TREE=/opt/b70/vllm-l35 \
  l35/engine/serve.sh qwen38-flash-next qfn2-l35d8d-8
```

What the two presets are:

1. **4 cards, 16 slots, 262,144 context.** Tensor parallel 4 with expert parallelism, dense FlashAttention, INT8 per-token-head KV cache, DFlash2 speculative decoding (7 draft tokens) with the W8A8 drafter [Lumnus/Qwen3.8-Flash-Next-DFlash2-INT8](https://huggingface.co/Lumnus/Qwen3.8-Flash-Next-DFlash2-INT8), 128 GiB of pinned host RAM as KV tier, the 49 GiB INT8 PLE table in host RAM.
2. **2 cards (cards 0 and 3), 4 slots, 262,144 context.** Tensor parallel 2 with expert parallelism, 18 GiB of routed experts per card held in host RAM and staged to the card for prefill, an expert store of about 59 GB on local NVMe built at the first start, the PLE table read from NVMe through a 4 GiB row cache, 8 GiB host KV tier, the same drafter.

A first start has no saved expert placement and decodes slower until the expert load balancer has moved under real traffic for a few minutes; the kit's README describes the two commands. The 2-card preset builds its expert store at the first start, which adds minutes to that boot.

The serving presets set `B70_CJK_MASK=1`: a serving-side mask that removes Han characters from answers to non-Chinese prompts (see [Known limits](#known-limits), item 4).

The kit's earlier presets serve Intel's W4A16 AutoRound weights; this checkpoint is for the INT8-execution presets.

## Measured results

Every row names its engine. Numbers come from our own host (AMD EPYC 7402, 256 GB RAM, NVMe, four Arc Pro B70 cards), with no other client on the engine in any timed speed row, thinking off, `ignore_eos`, 512 tokens out unless a row says otherwise. Gates and subsets are engine regression checks, not model benchmarks.

### Gates and determinism (release engine)

| check | 4 cards (`8b5c7c4e0f`) | 2 cards (`34534f032e`) |
|---|---|---|
| Burst, burst with prefix hits | 0 bad (burst, burst with prefix hits both pass) | 0 of 186 and 0 of 267 bad |
| Structured output, plain output | pass | 36 ok, 18 plain-ok |
| Image input | pass | pass, "red, green, blue" |
| Needle retrieval, 32K / 64K / 128K tokens, depths 10 / 50 / 90 % | 9 of 9 | 9 of 9 |
| Greedy decode, 8 prompts, 256 tokens, against our earlier capture | passes as near-ties: 8 of 8 first divergences are near-tie tokens, none outside tolerance (the new kernels changed arithmetic, so token-for-token identity to the older capture does not hold) | against the 2-card capture of the same preset: 8 of 8 identical |
| Prompt of about 41K tokens, cold run against warm prefix restore | identical | not run |
| Boot to ready | 281 s | 281 s |
| Free VRAM per card after gates and speed rows | not recorded in the record read | 1.65 / 1.80 GiB (cards 0 / 3) |

### Speed, 4 cards (release engine, D8 preset)

| row | result |
|---|---|
| 16 concurrent requests, 2K-token prompts: aggregate decode, tok/s | 898.4 (three runs: 897.2 / 910.2 / 887.8) |
| 1 stream, prose / code, tok/s (temperature 0.7 / 0) | 126.6 / 294.1 |
| 1 stream, code after a 21K-token context, tok/s | 231.6 (238.1 / 225.2) |
| Concurrency ladder, code: 1 / 4 / 8 / 12 streams, aggregate tok/s | 291 / 862 / 1,345 / 1,616 |
| Concurrency ladder, prose: 1 / 4 / 8 / 12 streams, aggregate tok/s | 130 / 361 / 563 / 685 |
| Prefill, 32K prompt, uncached, tok/s | 7,529 |
| Prefill, 131K prompt, uncached, tok/s | 5,952 |
| KV cache capacity | 1,003,328 tokens |

Drafter acceptance (DFlash2, 7 draft tokens, W8A8 drafter, one stream):

| text | accepted draft tokens per step | share of drafts accepted |
|---|---|---|
| prose | 1.35 / 1.31 (two runs) | 0.19 / 0.19 |
| code | 4.32 / 4.62 (two runs) | 0.62 / 0.66 |

Acceptance follows the text: the drafter pays on code and barely on prose. The speed rows above were taken with this drafter in place; we have not measured this checkpoint on the release engine without the drafter, so the drafter's own contribution to the speed is not isolated here.

### Speed, 2 cards (release engine, D8 preset)

| row | result |
|---|---|
| 16 concurrent requests on 4 slots (12 queued), 2K-token prompts: aggregate decode, tok/s | 69.2 (three runs: 68.2 / 69.1 / 70.2) |
| KV cache capacity | 1,134,273 tokens |
| 1-stream decode, concurrency ladder, long-prompt prefill | not measured on the release engine |

The 2-card figure is a queue-bound row at one shape (16 streams on 4 slots); it is not comparable to the 4-card 16-stream row. Single-stream speed on two cards depends on the host-memory expert tier and is the row to read for interactive use; we have not taken it on this engine.

### Quality

Quality was measured on earlier engine states of this checkpoint and has not been repeated on the release engine. The weights are the same file set; the engine changed.

| measure | this checkpoint, engine `0e74a156da` (release-candidate predecessor) | this checkpoint, our earlier engine line (first measurement) | predecessor checkpoint, same earlier line |
|---|---|---|---|
| MMLU, 300-question subset, medium effort, temperature 0 | 0.913 | 0.920 | 0.930 |
| TruthfulQA MC1, 200-question subset, same settings | 0.890 | 0.890 | 0.890 |
| Needle retrieval at 32K, 64K, 128K tokens, depths 10 / 50 / 90 % | 9 of 9 | 9 of 9 | 9 of 9 |

1. Against our earlier capture of this checkpoint (0.927 / 0.895), the `0e74a156da` run differs by +1 / -5 questions on MMLU (exact p 0.22) and +2 / -3 on TruthfulQA (p 1.0). On the earlier line against the predecessor: +2 / -5 (p 0.45) and +2 / -2 (p 1.0). No difference at these sizes.
2. Task accuracy on these subsets is level across the columns. The subsets are small (300 and 200 questions); differences of a few points are inside the noise.
3. The comparison checkpoint is the predecessor INT8 checkpoint of ours and Intel's AutoRound W4A16 weights executed in BF16. A comparison against the unquantized BF16 base is not in this card.
4. Bulgarian replay with the serving-time Han mask switched off (a private replay set; counts only; earlier engine line): answers containing Han characters 15 of 80 and 43 of 80 on the two sessions. The calibration does not remove the stray-Chinese behaviour; the serving presets mask it.

## Calibration

Method: produced with Lumnus' AutoRound fork ([github.com/Lumnus/auto-round](https://github.com/Lumnus/auto-round), branch `lumnus/xpu-w4a8`), a fork of Intel AutoRound (signed rounding, block-wise tuning), with activation quantization in the loop, warm-started from the predecessor checkpoint's export and tuned for 80 further iterations (learning rate 0.002), batch 8, all 48 blocks, 128 samples of 2,048 tokens. The INT8 hyper-connection down and block-inject projections, the final mixer down projection, the shared-expert gate and the PLE key/value projection were added in this round; the head was tuned in a separate pass.

Calibration text, by category (proportions of the sample set: 37.5 / 25 / 18.75 / 18.75 %):

1. General English text: the public `pile-10k` subset of The Pile (web, books, papers, code).
2. Agent transcripts: synthetic tool-using sessions generated in a sandbox on public projects, rendered with the model's chat template, English with tool-call markup.
3. Code: Python source of vLLM (Apache-2.0).
4. Bulgarian: Bulgarian Wikipedia articles.

Private session captures were excluded from the calibration data. The held-out evaluation sets used during tuning are disjoint from the calibration sets, checked by source unit.

## Known limits

1. Limited testing. What was run: engine gates on 4 and 2 cards, 300-question MMLU and 200-question TruthfulQA subsets, needle retrieval to 128K, a few behaviour probes, Bulgarian replay. Long agentic workloads, a soak run, coding benchmarks and a comparison against the BF16 base are not done.
2. All rows were measured with the kit's engine on Intel Arc Pro B70 (Battlemage) cards.
3. Quality rows come from earlier engine states; speed rows on the 4-card preset come from the parent of the release commit; the 2-card preset has one speed row (queue-bound) and no single-stream row.
4. Stray Han characters on non-English prompts persist as in the base model and the predecessor checkpoints; the presets' serving-side mask removes them unless the user's own message contains Chinese or asks for it, and a legitimate Chinese gloss inside a non-Chinese conversation is masked too (send `cjk_mask: false` to keep it).
5. Instruction following: in one probe at temperature 0 the model added a Markdown title line that the prompt had excluded; the predecessor did not. One sample, not repeated, on the earlier engine line.
6. The calibration set may overlap the text of the logit corpus used in earlier internal measurements; not checked.
7. Two cards at near-full context: an earlier engine line had a defect where a prompt close to the full context length could stop the engine in a two-card INT8-KV configuration (a scratch buffer sized in the wrong block unit). We have not re-tested a near-full-context prompt on two cards on the release engine with this checkpoint.
8. The sparse-attention (S8) variant of the preset serves this checkpoint too (4 cards: 2K x 16 decode 841.1; 2 cards: 64.1 on 4 slots), with two cold runs of the same prompt differing from each other; this card's measurements are for the dense (D8) preset.

## Revisions

Derived from base revision `de4b8e4` of Qwen/Qwen3.8-Flash-Next (the base's own `chat_template.jinja` at that revision is the template the shipped one extends). `main` carries the recommended checkpoint. This one is tagged `v1`. Successor checkpoints are uploaded as new commits on `main` with their own tag; older tags stay available through `revision="v1"`.

## License and attribution

This repository is a derivative work of Qwen3.8-Flash-Next and is distributed under the Qwen Community License 1.0. The `LICENSE` file from the base model is included unchanged, as the license requires. Copyright (c) 2026 Qwen.

Conditions that pass to you with the weights:

1. Keep the license and copyright notice with any copy or substantial portion.
2. If you use the model or a derivative in a commercial product or service above 100,000,000 monthly active users or US$ 20,000,000 monthly revenue, display the model name prominently in its user interface.
3. If you or your affiliates run a Model as a Service or AI Work Assistant business, you need a separate license from Qwen for commercial use; internal use that does not make the model, its outputs or its capabilities available to third parties is exempt. Read the full terms in `LICENSE`.

The base model's weights and tokenizer are the work of the Qwen team. Quantization tooling: [Lumnus' AutoRound fork](https://github.com/Lumnus/auto-round), a fork of [Intel AutoRound](https://github.com/intel/auto-round) (Apache-2.0). Engine: [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0) with the B70 patch series of our kit; see the kit's credits for the people whose work it builds on. The calibration texts keep their own licenses (The Pile subset; Bulgarian Wikipedia under CC BY-SA; vLLM under Apache-2.0).

The quantization work in this repository (the modified tensors, `model-qfn-*`) is offered under the same Qwen Community License 1.0 as the base.

Lumnus is not affiliated with or endorsed by Intel, the Qwen team or the vLLM project; product names describe what this runs on and is built from.


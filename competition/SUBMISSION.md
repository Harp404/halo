# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): nemotron-3.5-lightning-sft-ep8
- Best-use tracks: none
- Team lead: @Harp404 (team: @Harp404, @amiteshsinghsps-star)
- Branch of the public fork that holds the final code: work

## What changed and why

Lightning's 23 Mamba mixers run between their projections as one autograd op: a Triton causal conv, the time step, a
grouped SSD scan whose value heads read their group's shared B and C without a copy (state and query/key-gradient
kernels adapted from fla), and the D skip with the grouped gated norm in one kernel each way. Inside Halo's checkpoint
the first pass keeps its outputs and the recompute replays them under a per-device memory ledger, so a Mamba recompute
launches almost nothing; Halo's checkpointing plan now prices each layer by its own measured bytes and runs by default
for Nemotron-H, so short rows drop recompute where memory allows. Around them: relu2 and RMSNorm as Triton kernels,
the router's fp32 logits on the tensor cores (tf32x3), the shared expert overlapped with the EP dispatch, AdamWBF16's
multi-tensor launch on Hopper, and wider Hopper configs for fla's output kernel. Every kernel is warmed at load. The
tokenization and data-processing rows encode raw text on gigatoken's encoder, ids bit-identical, in a worker per CPU.

## Result

Measured on 8x H200 (Nebius, image hopper-1.3.0), base f08583f6 vs head, tokens/s per GPU, every check of the kit ok.
The first three points ran at the kit's 3 repeats a side; the deadline cut the rest to 1 repeat a side, which the
organizers allow (apsys, Discord). The kit writes no result block for a mixed run, so `result` stays empty and the
judges' rerun decides; the max-batch points use the base's largest batch, found by the kit.

| Point | Base | Head | Speedup | Repeats |
|---|---|---|---|---|
| 1k x 1 | 2,549 | 3,885 | 1.52x | 3 |
| 1k x 32 (max) | 8,137 | 15,417 | 1.90x | 3 |
| 2k x 1 | 4,827 | 7,623 | 1.58x | 3 |
| 2k x 20 (max) | 8,197 | 15,368 | 1.88x | 1 |
| 4k x 1 | 6,426 | 12,386 | 1.93x | 1 |
| 4k x 11 (max) | 8,139 | 15,138 | 1.86x | 1 |
| 8k x 1 | 7,281 | 15,744 | 2.16x | 1 |
| 8k x 6 (max) | 7,963 | 14,785 | 1.86x | 1 |
| 16k x 1 | 7,504 | 14,320 | 1.91x | 1 |
| 16k x 3 (max) | 7,677 | 14,145 | 1.84x | 1 |
| 32k x 1 (= max) | 7,291 | 13,086 | 1.80x | 1 |

Geometric mean over the 12 points (32k x 1 counted for both of its points): about 1.83x. CPU rows on their own
reference: tokenization 7.24x, data-processing 5.94x (kit, 3 repeats, every check ok).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-sft-ep8 --base f08583f65e4bb927f0f3d61d6d16daaa01ef7824
```

8 GPUs, measured on 8x H200; minutes pending the official run.

## What it builds on

- flash-linear-attention (fla, MIT): the grouped scan's state, output and query/key-gradient kernels are adapted from
  `chunk_fwd_kernel_h`, `chunk_bwd_kernel_dh` and `chunk_bwd_kernel_dqkwg`; fla's own output and dv kernels are called.
- gigatoken: the encoder behind `tokenizer_backend: hf` for bulk raw text, where it reproduces the tokenizer's ids.

## Limits

- Not bit-identical to the base, each within the kit's loss checks and disclosed: the scan, conv and norms change
  summation order; the router's logits are tf32x3 (closer to fp64 than the base's fp32 GEMM); the shared-expert overlap
  reorders a gradient sum. Token ids and packed rows are bit-identical.
- The fused Mamba path needs heads and states at least 16 wide; a narrower mixer takes the torch scan.
- Measured on H200 only. Communication (DeepEP, about a fifth of the ep8 step) is unchanged: a symmetric-memory
  transport we built is exact but only level with DeepEP, so it is not part of this submission.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Harp404, 2026-12-04

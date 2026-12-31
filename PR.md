<!-- markdownlint-disable -->

### Motivation

On Hopper, DeepSeek-V4.1-Flash can already use block FP8 for both output projections. The [grouped `wo_a` GEMM](https://github.com/vllm-project/vllm/blob/cf7709fcc01a39eb5b86f65361e297f150f8557b/vllm/models/deepseek_v4/nvidia/ops/o_proj.py#L82-L107) materializes an 8,192-element BF16 row that `wo_b` reads back to quantize. At TP1 that adds 32 KiB of logical write and read traffic per token per layer.

This change fuses the K128 activation cast into the grouped GEMM epilogue. It removes that intermediate and one independent quantization launch per eligible projection. It applies directly to public vLLM main at `cf7709fcc01a39eb5b86f65361e297f150f8557b`. No other PR, weight-loader fix or modified DeepGEMM library is required.

### Modifications

- Add an SM90a grouped WGMMA kernel. Each CTA owns a full 128-column output group. Round the accumulator to BF16 in registers to preserve the original rounding point, then emit E4M3 values and power-of-two FP32 scales.
- Pass this pair directly to `wo_b` through `QuantizedActivation`. Check the scale shape, column-major strides and four-row alignment. Support both DeepGEMM and the dynamic FlashInfer/DeepGEMM backend.
- Restrict dispatch to compatible TP1 projections with 32–2,048 local token rows. Keep FlashInfer swapAB below 32 rows and the existing paths for larger prefills, adapters requiring unquantized inputs, GEMM-RS and replacement callbacks. Weight conversion, attention, KV storage, scheduler and layer selection are unchanged.

### Result

**Draft.** All 400 fused real-weight cases matched the reference FP8 bytes and scales. All 480 cases, including the 80 fallbacks, matched the final BF16 output. The local projection improvement is larger than the measured whole-model change.

| Local rows | DeepGEMM latency reduction | Dynamic backend latency reduction |
|---:|---:|---:|
| 32 | 2.42% | 2.35% |
| 96 | 3.19% | 3.40% |
| 256 | 6.81% | 6.75% |
| 384 | 12.04% | 11.80% |
| 512 | 2.54% | 3.28% |
| 1,025 | 9.91% | 9.91% |
| 2,048 | 1.94% | 2.04% |

The table reports median per-layer reductions for the entire inverse-RoPE through `wo_b` segment. Across 18 eligible sizes the reductions ranged from 1.52% to 12.04%. Measurements used layers 0, 19 and 39, real checkpoint weights, seeded BF16 inputs, 60 ABBA rounds, CUDA Graph replay, CUDA events and a separate 160 MiB cache flush before each sample.

| Eight H100s, full model | main | Candidate | Change |
|---|---:|---:|---:|
| WikiText-2 NLL, 262,144 positions | 1.219674 | 1.219386 | −0.000289 |
| GSM8K 5-shot, 1,319 questions | 1,197 | 1,184 | −0.99 pp |
| MATH-500, 500 questions | 487 | 489 | +0.40 pp |
| Offline output tok/s, 32 requests per GPU | 12,373 | 12,390 | +0.14% |
| Offline output tok/s, 96 requests per GPU | 29,592 | 29,630 | +0.13% |
| Offline output tok/s, 256 requests per GPU | 56,525 | 56,735 | +0.37% |

The paired 95% NLL interval was [−0.00228, +0.00172]. GSM8K lost 41 questions and gained 28, with a paired 95% interval of [−2.20, +0.23] percentage points. MATH-500 gained six and lost four, with an interval of [−0.80, +1.60]. These results do not establish task-level equivalence.

**Streaming service.** The median of three `vllm bench serve` trials was **−0.88%** in output throughput. Mean time per output token improved by 4.16%, but mean time to first token increased by 24.88%. The serving runs varied substantially. This draft makes no overall serving speedup claim.

| Metric, median of three trials | main | Candidate |
|---|---:|---:|
| Output tok/s | 14,120.55 | 13,996.98 |
| Mean TTFT (ms) | 1,013.76 | 1,266.03 |
| P50 TTFT (ms) | 1,085.97 | 1,696.17 |
| P99 TTFT (ms) | 1,856.81 | 1,837.43 |
| Mean TPOT (ms) | 28.35 | 27.17 |
| P95 end-to-end latency (ms) | 4,958.61 | 5,259.66 |
| P99 end-to-end latency (ms) | 5,491.35 | 5,280.71 |

The stock streaming client used loopback, four Python frontends, 512 warmup requests, then 1,536 requests per trial at concurrency 512 with 16 input and 128 output tokens. There were zero failed requests. Throughput was 12,052 / 14,121 / 16,740 on main and 12,265 / 14,651 / 13,997 on the candidate. A single server process group per variant limits attribution of the TTFT and throughput differences.

Before timing, same-input comparisons on actual attention outputs across all eight ranks and 40 layers matched **504,627,200 FP8 codes and 3,942,400 scales**. These probes were removed before the benchmark. The eight workers also observed fusion during CUDA graph capture.

A separate post-benchmark GSM8K repeat used three passes over the same 1,319 questions on each server. Main scored 1,195 / 1,195 / 1,185 and the candidate scored 1,200 / 1,179 / 1,185. The mean difference was −0.28 percentage points [−0.99, +0.45]. The interval resamples question IDs after averaging the three paired outcomes. This is a separate scheduling regime from the original offline run and was added after seeing its GSM8K difference.

<details>
<summary>Validation, reproducibility and limitations</summary>

Both engines used the original DeepSeek-V4.1-Flash checkpoint, TP1 / DP8 / EP8, standard FlashMLA sparse attention, DeepGEMM MegaMoE, FP8 KV, 4 GiB KV per device, full decode graphs and no speculation or prefix caching. Only the 40 main `wo_a` and 40 `wo_b` projections were selected for `fp8_per_block`. Rank-0 weight and scale hashes matched across both engines. Untimed probes confirmed 1,600 FP8 handoffs at 32, 96, 512, 1,025 and 1,344 rows and 320 BF16 handoffs at 31 rows. All 1,920 reference probes used BF16.

The layer audit used 40 real weight pairs at 12 row counts. It covered 1,836,646,400 FP8 codes, 14,348,800 scales, 1,573,888,000 BF16 output values and 80 graph replays. Odd-pitch checks under full-graph torch.compile also matched eager execution. Independent checks confirmed the adapter, reduce-scatter and custom-callback guards.

Both arms used public Python source at `cf7709fcc01a39eb5b86f65361e297f150f8557b`, with the working-tree patch on the candidate. Patch SHA256 `4df25fd53af161b09c4861e0b63d7c37d9d8d0a2b3a11bdd19cc3fafe122b390`. Both used identical [precompiled vLLM extensions](https://wheels.vllm.ai/fe4146a734ea6233159488d3fb370c71157fb6e8/vllm/). The candidate also loaded the three new stable ABI CUDA translation units compiled separately with NVCC 13.0.88 and CUTLASS 4.8.1. Full source-wheel build and hosted CI remain outstanding.

The equivalent command for an in-tree build is below. The local run used a small pytest launcher to load the new op before collection.

```bash
.venv/bin/python -m pytest -q --tb=short --disable-warnings \
  tests/kernels/test_sm90_wo_a_fp8.py tests/fusion/test_quant_activation_contract.py
```

```text
41 passed, 6 skipped, 1 warning in 27.39s
```

The next two results used `-k consumes` on the new test file, first with E8M0 disabled and then with TMA-aligned scales disabled.

```text
1 passed, 6 deselected, 1 warning in 6.70s
1 passed, 6 deselected, 1 warning in 7.50s
```

Kernel correctness used Python 3.12.3. All reported timings and model evaluations used Python 3.14.10 and PyTorch 2.14.0+cu130. The review bundle includes the following standalone driver, exact arguments, per-rank timings, grade records and offline rescoring. Run once for each checkout, named base and port.

```bash
PYTHONPATH="$TREE:$PWD/src" "$PY" -m torch.distributed.run \
  --nnodes=1 --master-addr=127.0.0.1 --master-port=29491 --nproc-per-node=8 \
  src/ra_eval.py --tag "$VARIANT" --variant "$VARIANT" \
  --tasks coverage,perf,wiki,gsm,math --batches 1,31,32,96,128,256 \
  --prompt-len 4 --repeats 13 --warmup 3 --max-m 2048
```

The loopback service recipe in the review bundle expands to the stock `vllm serve` and `vllm bench serve` commands. The server and client flags are recorded per run in `protocol.json`.

```bash
cd /study
PYTHONPATH="$BASE:$PWD/src" "$PY" http/driver.py base httpbase run
PYTHONPATH="$PORT:$PWD/src" "$PY" http/driver.py port httpport run
```

Each offline generation request has four input tokens and 64 output tokens. Median throughput uses the slowest rank per repeat. Output throughput moved by −0.43%, −0.24%, +0.14%, +0.13%, +0.16% and +0.37% across the six sizes. Single-request prefill rates changed by +2.09%, +1.29% and −0.11% at 512, 1,025 and 1,344 tokens. Both runs logged JIT activity during setup and around the small-batch transition. There was one offline engine per variant. Several changes are comparable to run-to-run variation.

Accuracy uses 10,000 paired bootstrap draws over problem IDs or four consecutive WikiText windows. Greedy GSM8K uses the upstream prompts and numeric extractor, seed 42 and a 256-token cap. MATH-500 uses zero-shot chat with thinking disabled, a 4,096-token cap and math-verify on the last boxed answer. Missing final answers count as incorrect.

</details>

---

### Details

[#73392](https://github.com/vllm-project/vllm/pull/73392) addresses the attention-to-`wo_a` boundary and delivers BF16 to `wo_b`. This PR optimizes the next boundary with the existing sparse attention path. [#63202](https://github.com/vllm-project/vllm/pull/63202) addresses general FP8-input dispatch. Here the producer preserves small-M swapAB and uses the existing DeepGEMM branch when the handoff is eligible.

The new tests are wired to the H100 DeepSeek V4 job. The Linux-targeted type check passed. The macOS pre-commit run reported the same 32 ty diagnostics as clean main. The other applicable hooks passed.

AI assistance was used for implementation, testing and drafting.

---

<details>
<summary> Pull Request Checklist </summary>

- [x] I used vLLM's `/pr-checklist` skill. (Mandatory for agents, optional for humans).
- [x] AI assistance was used during the creation of this PR.

- [ ] **Design Fit:** Minimizes impact on core components, reuses existing functionality, and justifies added complexity.
- [ ] **Testing and Validation:** Validates the change and ensures any added tests are meaningful and reliable, with CI coverage or documented CI resource constraints and validation performed outside CI.
- [ ] **Code Quality and Style:** Keeps code and comments clear and concise, and updates relevant documentation and examples.
- [ ] **Pull Request Contents:** Includes a brief summary and relevant links, supports claims with evidence, explains root causes and implementation trade-offs, and follows the contributing guide.
</details>

**BEFORE SUBMITTING, PLEASE READ <https://docs.vllm.ai/en/latest/contributing>** (anything written below this line will be removed by GitHub Actions)

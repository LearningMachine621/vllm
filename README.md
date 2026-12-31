# SM90 grouped output projection

[Proposed patch](route-a.patch) · [PR description](PR.md) · [Source and binary hashes](evidence/revision.json)

Only the patch changes vLLM. The rest of this directory is standalone test and measurement material. The patch starts from public [vLLM main at cf7709fcc01a](https://github.com/vllm-project/vllm/commit/cf7709fcc01a39eb5b86f65361e297f150f8557b). No stacked changes, external attention patches or DeepGEMM changes are required. The choice of FP8 target layers uses existing online quantization. It leaves the existing weight conversion intact.

## Recompute from archived measurements

From this directory, install the scoring dependencies into a separate environment. The offline audit only needs NumPy. Use Python 3.12+ and leave assertions enabled.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r evidence/scorer-versions.txt
.venv/bin/python -IB check.py
.venv/bin/python -B src/ra_tests.py -v
```

The audit verifies checksums, graph and matrix results, the expected routes, matching weights, input hashes, test scores and paired intervals. An optional synthetic hook test requires PyTorch. The archive contains per-question grades and output hashes. Scoring fresh text requires the GPU runs below. Generated text, raw top-k IDs, model weights and unredacted machine logs are excluded.

## Reproduce with two clean builds

Use two **separate** absolute source directories named `base` and `port`. Both should be at the commit above. In a shared Linux CUDA environment with the vLLM build dependencies installed, compile the matching native extensions for each checkout according to [vLLM's source build guide](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/). Build for Hopper with CUDA 12.8 or later. The candidate's ordinary CUDA build includes the new op in `vllm._C`. The benchmark driver also accepts an optional `WOA_LIB` for the separately compiled test library. Leave it unset when using an in-tree build.

```bash
export BASE=/path/to/base PORT=/path/to/port
for repo in "$BASE" "$PORT"; do
    test "$(git -C "$repo" rev-parse HEAD)" = cf7709fcc01a39eb5b86f65361e297f150f8557b
    git -C "$repo" apply --check "$PWD/route-a.patch"
done
git -C "$PORT" apply "$PWD/route-a.patch"
# Compile each checkout and set PY to its compatible interpreter.
export PY=/absolute/path/to/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 VLLM_PLUGINS="" VLLM_NO_USAGE_STATS=1
export VLLM_USE_DEEP_GEMM=1 VLLM_USE_DEEP_GEMM_E8M0=1
export VLLM_USE_DEEP_GEMM_TMA_ALIGNED_SCALES=1
export PYTHONPATH="$PORT:$PWD/src"
(
  cd "$PORT"
  "$PY" -m pytest -q --tb=short --disable-warnings \
    tests/kernels/test_sm90_wo_a_fp8.py tests/fusion/test_quant_activation_contract.py
)
```

The measurements used the same public [precompiled vLLM libraries](https://wheels.vllm.ai/fe4146a734ea6233159488d3fb370c71157fb6e8/vllm/) on both sides. A matching whole wheel for the pinned main revision was unavailable. The three new stable ABI CUDA translation units were compiled with NVCC 13.0.88, SM90a and CUTLASS 4.8.1, and loaded in the candidate process. The [CMake selection check](evidence/cmake.log) covers SM90, non-SM90 and mixed target sets. A complete source build in hosted CI remains outstanding. The kernel tests and layer-level reference audit used Python 3.12.3. Performance and task evaluation used Python 3.14.10, PyTorch 2.14.0+cu130, Triton 3.8.0, FlashInfer 0.7.3, Transformers 5.22.2 and Humming 0.1.22. This isolated environment reused pure Python dependencies and CUDA libraries from the host image. The optional DeepEP, Mooncake and NIXL backends were unused.

## Real weights and timings

Mount [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) at `/model`. These commands assume `PY` points to a performance-eligible Python in the candidate environment. Use 3.14.4+ or 3.13.13+. All measurements here are on H100 80 GB. Single-GPU cases use the candidate in both arms and pass the normal WO-B callback explicitly to force the unfused reference. The original path still uses its own dispatch. The inputs to these local tests are seeded BF16 tensors. End-to-end comparisons below use separately loaded engines.

```bash
mkdir -p results
export PYTHONPATH="$PORT:$PWD/src"
CUDA_VISIBLE_DEVICES=0 "$PY" src/weights.py
for backend in auto deep_gemm; do
    file=$backend
    if [ "$backend" = deep_gemm ]; then file=direct; fi
    CUDA_VISIBLE_DEVICES=0 "$PY" src/projection.py --backend "$backend" \
      --layers 0,19,39 --rounds 60 --upper 2048 \
      --rows 1,16,31,32,35,64,96,128,129,192,256,384,512,768,960,1024,1025,1344,1536,1792,2048,2049,4096 \
      --out "results/$file.json"
done
.venv/bin/python -B src/measurements.py --root results
```

For each layer and row count, capture each path, warm the graphs, write a separate 160 MiB buffer before each timed replay, and use CUDA events around the complete inverse-RoPE to WO-B output segment. The order is ABBA for 60 rounds. Report the median of the per-layer medians and the range across layers. No scaling to service throughput is implied.

## Full-model A/B

Download [GSM8K](https://github.com/vllm-project/vllm/blob/cf7709fcc01a39eb5b86f65361e297f150f8557b/tests/evals/gsm8k/gsm8k_eval.py) from the vLLM public CI mirror, [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) and [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext). The input script validates digests and uses the mounted tokenizer. All eight GPUs must be free. Preserve the same Python environment across variants.

```bash
bash get_inputs.sh
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=512
export VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1
export PYTHONHASHSEED=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export TOKENIZERS_PARALLELISM=false
for variant in base port; do
    tree=$BASE
    if [ "$variant" = port ]; then tree=$PORT; fi
    PYTHONPATH="$tree:$PWD/src" "$PY" -m torch.distributed.run \
      --nnodes=1 --master-addr=127.0.0.1 --master-port=29491 --nproc-per-node=8 \
      src/ra_eval.py --tag "$variant" --variant "$variant" --tasks coverage,perf,wiki,gsm,math \
      --batches 1,31,32,96,128,256 --prompt-len 4 --repeats 13 --warmup 3 --max-m 2048
done
.venv/bin/python -B src/ra_analyze.py --root results --tags base port \
  --output results/scores/route_a.json --save-drift
```

Each rank serves the full TP1 model with DP8, EP8, DeepGEMM MegaMoE, FP8 KV with a 4 GiB budget, FULL_DECODE_ONLY and no prefix caching or speculative decoding. Only the main 40 WO-A and 40 WO-B projections use online block FP8. The validation hook inventories weights and checks the real WO-B input types for six prompt sizes before timing. Hooks are removed outside those probes. Decode generates 64 tokens with EOS ignored. Longer prefills generate a single token. Each repetition uses the slowest rank, and medians summarize the repeated output rate.

The WikiText comparison uses 256 windows and 262,144 aligned prediction positions. The reported changes are candidate minus reference. The text intervals use four-window circular blocks, with 2, 8 and 16 as sensitivity checks. Greedy GSM8K uses the first five training examples, seed 42, 256 output tokens and upstream last-number extraction. MATH-500 uses zero-shot chat with thinking disabled and 4,096 output tokens. The last boxed answer is graded with math-verify 0.9.0. Missing or malformed answers count as errors. The grader resamples paired question IDs 10,000 times. These intervals are conditional on the measured runs.

## Streaming service and repeated questions

The optional server workflow expects this bundle mounted at `/study` and two absolute checkout paths named `base` and `port`. The [worker probe](http/ra_http_worker.py) registers the candidate kernel if needed. An ordinary source build with the op registered directly needs no extra library. The command binds only to loopback. Run a single server at a time on an idle 8-GPU host.

```bash
cd /study
export VLLM_USE_RUST_FRONTEND=0 VLLM_USE_RUST_BENCH=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENABLE_V1_MULTIPROCESSING=1
export VLLM_ENGINE_READY_TIMEOUT_S=1800
PYTHONPATH="$PORT:$PWD/src" "$PY" http/driver.py port httpcheck check
PYTHONPATH="$BASE:$PWD/src" "$PY" http/driver.py base httpbase run
PYTHONPATH="$PORT:$PWD/src" "$PY" http/driver.py port httpport run
.venv/bin/python -B http/compare.py results/httpbase results/httpport
.venv/bin/python -B src/repeats.py results
```

[Server and client arguments](http/driver.py) are also recorded for each arm in `data/http*/protocol.json`. Each four-frontend server accepts an untimed 257-token request per rank. On the candidate, the probe passes those same attention activations through the reference WO-A path and CUDA quantizer for each of 40 layers. It records mismatch counts and removes itself before timed traffic. These probes establish actual handoffs. They do not count how many decode requests in the timed interval used each route.

The stock Python `vllm bench serve` client uses streaming OpenAI completions on loopback, fixed seed 42, 512 warmup requests before trial 1, then three trials of 1,536 requests each, 16 input tokens and 128 generated tokens, concurrency up to 512. Each server process group is reused for all three trials. The reported median of a percentile is the median of the three individual trial percentiles. Frontend, scheduling and cold-cache effects contribute to each measurement. This is a single-host rate test, not a production trace.

After timing, [the separate client](http/retest.py) repeats the same 1,319 GSM8K prompts three times per server at concurrency 192. Seeds and parser match the offline run. Dynamic batching differs from the offline driver, so the two experiments are reported separately. The interval resamples 1,319 matched IDs after averaging their three paired correctness differences. The repeated runs do not triple the effective number of questions.

# Pre-submission review

## Design

[The patch](route-a.patch) applies to the unmodified upstream commit, including the existing online block-weight cast. [A second application check](evidence/latest_apply.json) on the two later commits through [4fe34243e1a5](https://github.com/vllm-project/vllm/commit/4fe34243e1a58d74dfa06100300859996dff04f1) reproduced all 16 changed files byte for byte. GPU results are pinned to [cf7709fcc01a](https://github.com/vllm-project/vllm/commit/cf7709fcc01a39eb5b86f65361e297f150f8557b).

The active change is at the boundary between two output projections. The existing attention implementation, checkpoint format, layer selection, KV format and scheduling remain independent. The official [pinned DeepGEMM API](https://github.com/vllm-project/DeepGEMM/blob/6ac329befe1ba5916911a7491f9ead8bf1e99041/csrc/apis/einsum.hpp#L257-L303) restricts the FP8 output pair to SM100. The new implementation lives entirely within vLLM. It uses CUTLASS architecture primitives already available in the build. The main tradeoff is the maintenance cost of a shape-specific Hopper kernel and two compiled row tiles.

The [attention-side change in #73392](https://github.com/vllm-project/vllm/pull/73392) and the [specialized decode work in #64893](https://github.com/vllm-project/vllm/pull/64893) touch related execution stages. The tested path uses regular FlashMLA. [#63202](https://github.com/vllm-project/vllm/pull/63202) proposes broader support for consuming FP8 input, including the small-M case. The producer in this patch retains the original small-M behavior. No pending change was applied.

## Validation

- Hopper CI selection is added to the DeepSeek V4 H100 test job. The pre-quantized activation contract suite already has its own job. The H100 unit suite and the two environment-off checks are archived under `data/`. The native kernel was compiled in a standalone stable ABI library from the proposed source files. A full vLLM wheel rebuild, hosted CI and execution on other GPU families were outside this review.
- Separate tests cover the actual supported route and the unchanged paths for small and large M, alternative callbacks, unquantized adapter requirements and bound GEMM-RS. The guard checks simulate the need for an unquantized input. They do not exercise a live LoRA adapter or a multi-GPU reduce-scatter.
- The primary comparison deliberately holds weight bytes and the active output target set constant. The [reproduction guide](README.md) identifies the input files, harness and limitations. The HTTP tests include a same-input projection probe before timing, then independent streaming measurements and separate repeated GSM8K runs.
- The [type checks](evidence/ty-checkout-linux.log) used the repository's ty tool version, hook dependencies and Linux target. The macOS hook still reports the same 32 platform diagnostics on both clean and patched source. The other applicable hooks passed.

## Human review

The proposed [PR body](PR.md) retains the upstream checklist and AI disclosure. A human contributor must understand and review every changed line, run the tests, check for overlapping changes at submission time, and sign their own commit under the [project's contribution policy](https://github.com/vllm-project/vllm/blob/cf7709fcc01a39eb5b86f65361e297f150f8557b/AGENTS.md#contribution-policy-mandatory) and [DCO](https://github.com/vllm-project/vllm/blob/cf7709fcc01a39eb5b86f65361e297f150f8557b/docs/contributing/README.md#dco-and-signed-off-by). The archive includes the local patch and evidence. It does not include a signed commit or a hosted submission.

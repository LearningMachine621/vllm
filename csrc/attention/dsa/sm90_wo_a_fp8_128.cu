// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include "sm90_wo_a_fp8_kernel.cuh"

namespace vllm::sm90_wo_a {

cudaError_t launch_128(const Params& p, cudaStream_t stream) {
  return launch<128, 6>(p, stream);
}

}  // namespace vllm::sm90_wo_a

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include <cuda.h>
#include <cuda_runtime.h>

namespace vllm::sm90_wo_a {

struct Params {
  CUtensorMap a, b, sa;
  const float* sb;
  int sb0, sb1, sb2;
  int m;
  uint4* q;
  float* s;
};

cudaError_t launch_64(const Params& p, cudaStream_t stream);
cudaError_t launch_128(const Params& p, cudaStream_t stream);

}  // namespace vllm::sm90_wo_a

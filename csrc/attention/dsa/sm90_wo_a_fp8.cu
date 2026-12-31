// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include "torch_utils.h"
#include <torch/csrc/stable/library.h>
#include <torch/headeronly/core/ScalarType.h>
#include <cudaTypedefs.h>

#include "sm90_wo_a_fp8.h"

namespace {

// As in fused_mqa_topk, resolve the driver API without linking libcuda.
CUtensorMap tensor_map(void* ptr, CUtensorMapDataType dtype, int k, int rows,
                       int64_t stride1, int64_t stride2, int bk, int br,
                       CUtensorMapSwizzle sw) {
  static const auto encode = [] {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult status;
    auto err = cudaGetDriverEntryPointByVersion(
        "cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &status);
    STD_TORCH_CHECK(err == cudaSuccess && status == cudaDriverEntryPointSuccess,
                    "cuTensorMapEncodeTiled unavailable");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }();
  cuuint64_t sizes[] = {cuuint64_t(k), cuuint64_t(rows), 8};
  cuuint64_t strides[] = {cuuint64_t(stride1), cuuint64_t(stride2)};
  cuuint32_t box[] = {cuuint32_t(bk), cuuint32_t(br), 1};
  cuuint32_t steps[] = {1, 1, 1};
  CUtensorMap tm;
  auto err = encode(&tm, dtype, 3, ptr, sizes, strides, box, steps,
                    CU_TENSOR_MAP_INTERLEAVE_NONE, sw,
                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  STD_TORCH_CHECK(err == CUDA_SUCCESS,
                  "wo_a TMA descriptor failed: ", int(err));
  return tm;
}

using torch::headeronly::ScalarType;
using torch::stable::Tensor;

void sm90_wo_a_fp8_out(const Tensor& a, const Tensor& sa, const Tensor& b,
                       const Tensor& sb, Tensor& q, Tensor& s) {
  STD_TORCH_CHECK(a.is_cuda(), "wo_a expects CUDA tensors");
  auto dev = a.get_device_index();
  auto check = [dev](const Tensor& x, ScalarType type, const char* name) {
    STD_TORCH_CHECK(
        x.is_cuda() && x.get_device_index() == dev && x.scalar_type() == type,
        name, " has incorrect dtype or device");
    STD_TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, name,
                    " must be 16-byte aligned");
  };
  check(a, ScalarType::Float8_e4m3fn, "activation");
  check(b, ScalarType::Float8_e4m3fn, "weight");
  check(sa, ScalarType::Float, "activation scales");
  check(sb, ScalarType::Float, "weight scales");
  check(q, ScalarType::Float8_e4m3fn, "output");
  check(s, ScalarType::Float, "output scales");
  STD_TORCH_CHECK(a.dim() == 3 && a.size(1) == 8 && a.size(2) == 4096 &&
                      a.stride(2) == 1 && a.stride(0) % 16 == 0 &&
                      a.stride(1) % 16 == 0,
                  "Expected [M, 8, 4096] with 16-byte aligned rows");
  const auto m = a.size(0);
  STD_TORCH_CHECK(m < (1 << 21), "wo_a token count exceeds indexing range");
  const auto pitch = (m + 3) & ~3LL;
  STD_TORCH_CHECK(b.dim() == 3 && b.size(0) == 8 && b.size(1) == 1024 &&
                      b.size(2) == 4096 && b.is_contiguous(),
                  "Expected contiguous grouped weights [8, 1024, 4096]");
  STD_TORCH_CHECK(sa.dim() == 3 && sa.size(0) == m && sa.size(1) == 8 &&
                      sa.size(2) == 32 && sa.stride(0) == 1 &&
                      sa.stride(1) == 32 * pitch && sa.stride(2) == pitch,
                  "Expected column-major TMA activation scales [M, 8, 32]");
  STD_TORCH_CHECK(sb.dim() == 3 && sb.size(0) == 8 && sb.size(1) == 8 &&
                      sb.size(2) == 32 && sb.stride(0) < (1 << 25) &&
                      sb.stride(1) < (1 << 25) && sb.stride(2) < (1 << 25),
                  "Expected grouped weight scales [8, 8, 32]");
  STD_TORCH_CHECK(
      q.dim() == 2 && q.size(0) == m && q.size(1) == 8192 && q.is_contiguous(),
      "Expected contiguous output [M, 8192]");
  STD_TORCH_CHECK(s.dim() == 2 && s.size(0) == m && s.size(1) == 64 &&
                      s.stride(0) == 1 && s.stride(1) == pitch,
                  "Expected column-major TMA output scales [M, 64]");
  if (m == 0) return;
  const torch::stable::accelerator::DeviceGuard guard(dev);
  STD_TORCH_CHECK(get_device_prop()->major == 9,
                  "wo_a FP8 output requires SM90");
  using namespace vllm::sm90_wo_a;
  const int bm = m <= 128 ? 64 : 128;
  Params p{
      tensor_map(a.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, 4096, m,
                 a.stride(0), a.stride(1), 128, bm, CU_TENSOR_MAP_SWIZZLE_128B),
      tensor_map(b.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, 4096, 1024, 4096,
                 1024 * 4096, 128, 128, CU_TENSOR_MAP_SWIZZLE_128B),
      tensor_map(sa.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, m, 32,
                 sa.stride(2) * 4, sa.stride(1) * 4, bm, 1,
                 CU_TENSOR_MAP_SWIZZLE_NONE),
      sb.const_data_ptr<float>(),
      int(sb.stride(0)),
      int(sb.stride(1)),
      int(sb.stride(2)),
      int(m),
      static_cast<uint4*>(q.mutable_data_ptr()),
      s.mutable_data_ptr<float>()};
  const auto stream = get_current_cuda_stream(dev);
  const auto err = bm == 64 ? launch_64(p, stream) : launch_128(p, stream);
  STD_TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
}

}  // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(_C, m) {
  m.def(
      "sm90_wo_a_fp8_out(Tensor a, Tensor sa, Tensor b, Tensor sb, "
      "Tensor! q, Tensor! s) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("sm90_wo_a_fp8_out", TORCH_BOX(&sm90_wo_a_fp8_out));
}

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Hopper grouped output projection. One CTA owns a full 128-column
// quantization group, so no inter-CTA reduction or BF16 workspace is needed.
#pragma once

#include "sm90_wo_a_fp8.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <utility>

#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/arch/mma_sm90_gmma.hpp>

namespace vllm::sm90_wo_a {
namespace {
using Barrier = cutlass::arch::ClusterTransactionBarrier;
using Load = cute::SM90_TMA_LOAD_3D;

template <int BM, int Stages>
struct Shared {
  alignas(1024) unsigned char a[Stages][BM * 128];
  alignas(1024) unsigned char b[Stages][128 * 128];
  alignas(128) float sa[Stages][BM];
  float sb[32];
  uint64_t full[Stages];
  uint64_t empty[Stages];
  alignas(128) uint4 scratch[BM][8];
};

__device__ __forceinline__ uint64_t matrix_desc(const unsigned char* p) {
  // WGMMA K-major, 128 B swizzle, 1024 B between groups of eight rows.
  return (__cvta_generic_to_shared(p) >> 4) | (64ull << 32) | (1ull << 62);
}

template <size_t... I>
__device__ __forceinline__ void mma(uint64_t a, uint64_t b, float* acc,
                                    bool add, std::index_sequence<I...>) {
  using namespace cute::SM90::GMMA;
  MMA_64x128x32_F32E4M3E4M3_SS_TN<>::fma(a, b, acc[I]...,
                                         add ? ScaleOut::One : ScaleOut::Zero);
}

__device__ __forceinline__ uint32_t quant_pair(__nv_bfloat162 x, float inv) {
  float2 a = __bfloat1622float2(x);
  return __nv_cvt_float2_to_fp8x2(make_float2(a.x * inv, a.y * inv),
                                  __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ void epilogue(float* acc, uint4 scratch[][8],
                                         uint4* q, float* s, int m, int row0,
                                         int col_block) {
  // Each quad owns two rows, each lane owns a pair of values every 8 columns.
  int lane = threadIdx.x & 31;
  int warp_row = (threadIdx.x / 32) * 16;
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int row = warp_row + lane / 4 + h * 8;
    __nv_bfloat162 pairs[16];
    __nv_bfloat162 hi = __float2bfloat162_rn(0.f);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      // Reproduce the unfused BF16 materialization before quantization.
      pairs[j] = __float22bfloat162_rn(
          make_float2(acc[4 * j + 2 * h], acc[4 * j + 2 * h + 1]));
      hi = __hmax2(hi, __habs2(pairs[j]));
    }
    float2 halves = __bfloat1622float2(hi);
    float maximum = fmaxf(halves.x, halves.y);
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, 2));
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, 1));
    // Round up to the next power of two with the same scale floor as
    // per_token_group_fp8_quant.
    const auto raw = __float_as_uint(fmaxf(maximum * (1.f / 448.f), 1.e-10f));
    const auto e = (raw + 0x7fffffu) & 0x7f800000u;
    const float inv = __uint_as_float(0x7f000000u - e);
    if ((lane & 3) == 0 && row0 + row < m) {
      s[col_block * ((m + 3) & ~3) + row0 + row] = __uint_as_float(e);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      unsigned lo = quant_pair(pairs[2 * j], inv);
      unsigned up = quant_pair(pairs[2 * j + 1], inv);
      auto* dst = reinterpret_cast<unsigned*>(&scratch[row][j ^ (row & 7)]);
      dst[lane & 3] = lo | (up << 16);
    }
  }
  __syncwarp();
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    int r = warp_row + 4 * t + lane / 8;
    int c = lane & 7;
    uint4 p = scratch[r][c ^ (r & 7)];
    uint4 v = make_uint4(
        __byte_perm(p.x, p.y, 0x5410), __byte_perm(p.z, p.w, 0x5410),
        __byte_perm(p.x, p.y, 0x7632), __byte_perm(p.z, p.w, 0x7632));
    if (row0 + r < m) {
      q[(row0 + r) * 512 + col_block * 8 + c] = v;
    }
  }
}

template <int BM, int Stages>
__global__ __launch_bounds__(BM * 2 + 128, 1) void project(
    const __grid_constant__ CUtensorMap map_a,
    const __grid_constant__ CUtensorMap map_b,
    const __grid_constant__ CUtensorMap map_sa, const float* sb, int sb0,
    int sb1, int sb2, int m, uint4* q, float* s) {
  constexpr int math_threads = BM * 2;
  extern __shared__ __align__(1024) unsigned char buf[];
  auto& sm = *reinterpret_cast<Shared<BM, Stages>*>(buf);
  auto* full = reinterpret_cast<Barrier*>(sm.full);
  auto* empty = reinterpret_cast<Barrier*>(sm.empty);
  const int group = blockIdx.z;
  const int n = blockIdx.x;
  const int col = 8 * group + n;
  const int row0 = blockIdx.y * BM;
  const int tid = threadIdx.x;

  if (tid == math_threads) {
    cute::prefetch_tma_descriptor(&map_a);
    cute::prefetch_tma_descriptor(&map_b);
    cute::prefetch_tma_descriptor(&map_sa);
#pragma unroll
    for (int j = 0; j < Stages; ++j) {
      full[j].init(1);
      empty[j].init(math_threads / 32);
    }
    cutlass::arch::fence_barrier_init();
  }
  __syncthreads();

  if (tid >= math_threads) {
    cutlass::arch::warpgroup_reg_dealloc<40>();
    if (tid == math_threads) {
      constexpr uint64_t hint =
          static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL);
#pragma unroll 4
      for (int k = 0; k < 32; ++k) {
        const int st = k % Stages;
        if (k >= Stages) empty[st].wait(((k / Stages) - 1) & 1);
        full[st].arrive_and_expect_tx((BM + 128) * 128 + BM * 4);
        Load::copy(&map_a, &sm.full[st], hint, sm.a[st], k * 128, row0, group);
        Load::copy(&map_b, &sm.full[st], hint, sm.b[st], k * 128, n * 128,
                   group);
        Load::copy(&map_sa, &sm.full[st], hint, sm.sa[st], row0, k, group);
      }
    }
    return;
  }
  cutlass::arch::warpgroup_reg_alloc<232>();
  // Overlap the single 128-byte weight-scale load with the TMA prologue.
  if (tid < 32) sm.sb[tid] = sb[group * sb0 + n * sb1 + tid * sb2];
  cutlass::arch::NamedBarrier::sync(math_threads, 0);
  const int a_row = (tid >> 7) * 64;
  const int r = (tid >> 5) * 16 + (tid & 31) / 4;
  float acc[64] = {};
  float partial[64] = {};
#pragma unroll 8
  for (int k = 0; k < 32; ++k) {
    const int st = k % Stages;
    float wx = sm.sb[k];
    full[st].wait((k / Stages) & 1);
    float lo = sm.sa[st][r] * wx;
    float hi = sm.sa[st][r + 8] * wx;
    uint64_t a = matrix_desc(sm.a[st] + a_row * 128);
    uint64_t b = matrix_desc(sm.b[st]);
    cute::warpgroup_arrive();
#pragma unroll
    for (int i = 0; i < 4; ++i)
      mma(a + 2 * i, b + 2 * i, partial, i != 0,
          std::make_index_sequence<64>{});
    cute::warpgroup_commit_batch();
    cute::warpgroup_wait<0>();
#pragma unroll
    for (int i = 0; i < 64; ++i) cute::warpgroup_fence_operand(partial[i]);
    if ((tid & 31) == 0) empty[st].arrive();
#pragma unroll
    for (int i = 0; i < 64; ++i)
      acc[i] = fmaf(partial[i], (i & 2) ? hi : lo, acc[i]);
  }
  epilogue(acc, sm.scratch, q, s, m, row0, col);
}

template <int BM, int Stages>
cudaError_t launch(const Params& p, cudaStream_t stream) {
  constexpr int smem = sizeof(Shared<BM, Stages>);
  static_assert(smem <= 227 * 1024);
  auto err = cudaFuncSetAttribute(
      project<BM, Stages>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (err != cudaSuccess) return err;
  const dim3 grid(8, (p.m + BM - 1) / BM, 8);
  project<BM, Stages><<<grid, BM * 2 + 128, smem, stream>>>(
      p.a, p.b, p.sa, p.sb, p.sb0, p.sb1, p.sb2, p.m, p.q, p.s);
  return cudaGetLastError();
}

}  // namespace
}  // namespace vllm::sm90_wo_a

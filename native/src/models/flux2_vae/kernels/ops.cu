#include "models/flux2_vae/kernels/ops.h"

#include "core/check.h"

#include <cuda_fp16.h>

#include <cmath>
#include <cstddef>

namespace tela::flux2_vae::kernels {
namespace {

constexpr int k_threads = 256;

inline unsigned blocks_for(std::size_t n, int threads) noexcept {
  return static_cast<unsigned>((n + static_cast<std::size_t>(threads) - 1u) / static_cast<std::size_t>(threads));
}

template <int SrcDtype>
__global__ void __launch_bounds__(k_threads)
    pack_conv_oihw_to_ohwi_bf16_kernel(const void* __restrict__ src, __nv_bfloat16* __restrict__ dst, int c_out,
                                       int c_in, int kk) {
  const std::size_t total = std::size_t(c_out) * c_in * kk;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int ci = int(idx % c_in);
  std::size_t rem = idx / c_in;
  const int k_idx = int(rem % kk);
  const int co = int(rem / kk);
  const std::size_t src_idx = (std::size_t(co) * c_in + ci) * kk + k_idx;
  float val = 0.0f;
  if constexpr (SrcDtype == 0) {
    val = reinterpret_cast<const float*>(src)[src_idx];
  } else if constexpr (SrcDtype == 1) {
    val = __half2float(reinterpret_cast<const __half*>(src)[src_idx]);
  } else {
    dst[idx] = reinterpret_cast<const __nv_bfloat16*>(src)[src_idx];
    return;
  }
  dst[idx] = __float2bfloat16_rn(val);
}

__global__ void __launch_bounds__(k_threads)
    rgb_u8_to_nhwc_bf16_kernel(const std::uint8_t* __restrict__ rgb_u8, __nv_bfloat16* __restrict__ out_nhwc,
                               std::size_t total) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx < total) out_nhwc[idx] = __float2bfloat16_rn(float(rgb_u8[idx]) * (1.0f / 127.5f) - 1.0f);
}

__global__ void __launch_bounds__(k_threads)
    nhwc_bf16_to_rgb_u8_kernel(const __nv_bfloat16* __restrict__ in_nhwc, std::uint8_t* __restrict__ rgb_u8,
                               std::size_t total) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx < total) {
    const float v = fminf(fmaxf(__bfloat162float(in_nhwc[idx]), -1.0f), 1.0f);
    rgb_u8[idx] = static_cast<std::uint8_t>(rintf((v + 1.0f) * 127.5f));
  }
}

__global__ void __launch_bounds__(k_threads)
    nhwc_bf16_to_nchw_f32_slice_kernel(const __nv_bfloat16* __restrict__ in_nhwc, float* __restrict__ out_nchw, int hw,
                                       int in_c, int out_c) {
  const std::size_t total = std::size_t(out_c) * hw;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int pos = int(idx % hw);
  const int c = int(idx / hw);
  out_nchw[idx] = __bfloat162float(in_nhwc[std::size_t(pos) * in_c + c]);
}

__global__ void __launch_bounds__(k_threads)
    nchw_f32_to_nhwc_bf16_kernel(const float* __restrict__ in_nchw, __nv_bfloat16* __restrict__ out_nhwc, int c_dim,
                                 int hw) {
  const std::size_t total = std::size_t(hw) * c_dim;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int c = int(idx % c_dim);
  const int pos = int(idx / c_dim);
  out_nhwc[idx] = __float2bfloat16_rn(in_nchw[std::size_t(c) * hw + pos]);
}

}

void pack_conv_oihw_to_ohwi_bf16(const void* src, int src_dtype, __nv_bfloat16* dst, int c_out, int c_in, int k,
                                 cudaStream_t stream) {
  TELA_CHECK(src && dst && c_out > 0 && c_in > 0 && k > 0, "flux2_vae::pack_conv_oihw_to_ohwi_bf16: invalid args");
  const int kk = k * k;
  const std::size_t total = std::size_t(c_out) * c_in * kk;
  const unsigned grid = blocks_for(total, k_threads);
  if (src_dtype == 0) {
    pack_conv_oihw_to_ohwi_bf16_kernel<0><<<grid, k_threads, 0, stream>>>(src, dst, c_out, c_in, kk);
  } else if (src_dtype == 1) {
    pack_conv_oihw_to_ohwi_bf16_kernel<1><<<grid, k_threads, 0, stream>>>(src, dst, c_out, c_in, kk);
  } else {
    pack_conv_oihw_to_ohwi_bf16_kernel<2><<<grid, k_threads, 0, stream>>>(src, dst, c_out, c_in, kk);
  }
  CUDA_CHECK(cudaGetLastError());
}

void rgb_u8_to_nhwc_bf16(const std::uint8_t* rgb_u8, __nv_bfloat16* out_nhwc, int h, int w, cudaStream_t stream) {
  TELA_CHECK(rgb_u8 && out_nhwc && h > 0 && w > 0, "flux2_vae::rgb_u8_to_nhwc_bf16: invalid args");
  const std::size_t total = std::size_t(h) * w * 3;
  rgb_u8_to_nhwc_bf16_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(rgb_u8, out_nhwc, total);
  CUDA_CHECK(cudaGetLastError());
}

void nhwc_bf16_to_rgb_u8(const __nv_bfloat16* in_nhwc, std::uint8_t* rgb_u8, int h, int w, cudaStream_t stream) {
  TELA_CHECK(in_nhwc && rgb_u8 && h > 0 && w > 0, "flux2_vae::nhwc_bf16_to_rgb_u8: invalid args");
  const std::size_t total = std::size_t(h) * w * 3;
  nhwc_bf16_to_rgb_u8_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(in_nhwc, rgb_u8, total);
  CUDA_CHECK(cudaGetLastError());
}

void nhwc_bf16_to_nchw_f32_slice(const __nv_bfloat16* in_nhwc, float* out_nchw, int h, int w, int in_c, int out_c,
                                 cudaStream_t stream) {
  TELA_CHECK(in_nhwc && out_nchw && h > 0 && w > 0 && out_c > 0 && out_c <= in_c,
             "flux2_vae::nhwc_bf16_to_nchw_f32_slice: invalid args");
  const int hw = h * w;
  const std::size_t total = std::size_t(out_c) * hw;
  nhwc_bf16_to_nchw_f32_slice_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      in_nhwc, out_nchw, hw, in_c, out_c);
  CUDA_CHECK(cudaGetLastError());
}

void nchw_f32_to_nhwc_bf16(const float* in_nchw, __nv_bfloat16* out_nhwc, int c, int h, int w, cudaStream_t stream) {
  TELA_CHECK(in_nchw && out_nhwc && c > 0 && h > 0 && w > 0, "flux2_vae::nchw_f32_to_nhwc_bf16: invalid args");
  const int hw = h * w;
  const std::size_t total = std::size_t(hw) * c;
  nchw_f32_to_nhwc_bf16_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(in_nchw, out_nhwc, c, hw);
  CUDA_CHECK(cudaGetLastError());
}

}

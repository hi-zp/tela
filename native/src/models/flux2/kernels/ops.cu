#include "models/flux2/kernels/ops.h"

#include "core/check.h"
#include "kernels/common/philox.cuh"

#include <cmath>
#include <cstddef>

namespace tela::models::flux2::kernels {
namespace {

constexpr int k_threads = 256;

inline unsigned blocks_for(std::size_t n, int threads) noexcept {
  return static_cast<unsigned>((n + static_cast<std::size_t>(threads) - 1u) / static_cast<std::size_t>(threads));
}

__global__ void __launch_bounds__(k_threads)
    silu_bf16_kernel(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx < count) {
    const float v = __bfloat162float(x[idx]);
    out[idx] = __float2bfloat16_rn(v / (1.0f + expf(-v)));
  }
}

__global__ void __launch_bounds__(k_threads)
    layer_norm_modulate_bf16_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ shift,
                                    const __nv_bfloat16* __restrict__ scale, __nv_bfloat16* __restrict__ out, int rows,
                                    int cols, float eps) {
  const int r = int(blockIdx.x);
  if (r >= rows) return;
  const __nv_bfloat16* xr = x + std::size_t(r) * cols;
  __nv_bfloat16* orow = out + std::size_t(r) * cols;

  float sum = 0.0f;
  float sum_sq = 0.0f;
  for (int c = int(threadIdx.x); c < cols; c += k_threads) {
    const float v = __bfloat162float(xr[c]);
    sum += v;
    sum_sq += v * v;
  }
  __shared__ float s_sum[8];
  __shared__ float s_sq[8];
  for (int off = 16; off > 0; off >>= 1) {
    sum += __shfl_down_sync(0xffffffffu, sum, off);
    sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, off);
  }
  const int lane = int(threadIdx.x) & 31;
  const int warp = int(threadIdx.x) >> 5;
  if (lane == 0) {
    s_sum[warp] = sum;
    s_sq[warp] = sum_sq;
  }
  __syncthreads();
  if (warp == 0) {
    float ws = (lane < 8) ? s_sum[lane] : 0.0f;
    float wq = (lane < 8) ? s_sq[lane] : 0.0f;
    for (int off = 4; off > 0; off >>= 1) {
      ws += __shfl_down_sync(0xffffffffu, ws, off);
      wq += __shfl_down_sync(0xffffffffu, wq, off);
    }
    if (lane == 0) {
      const float mean = ws / float(cols);
      const float var = fmaxf(wq / float(cols) - mean * mean, 0.0f);
      s_sum[0] = mean;
      s_sq[0] = rsqrtf(var + eps);
    }
  }
  __syncthreads();
  const float mean = s_sum[0];
  const float inv_std = s_sq[0];
  for (int c = int(threadIdx.x); c < cols; c += k_threads) {
    const float n = (__bfloat162float(xr[c]) - mean) * inv_std;
    const float s = __bfloat162float(scale[c]);
    const float b = __bfloat162float(shift[c]);
    orow[c] = __float2bfloat16_rn(fmaf(n, 1.0f + s, b));
  }
}

__global__ void __launch_bounds__(k_threads)
    gate_residual_add_bf16_kernel(__nv_bfloat16* __restrict__ h, const __nv_bfloat16* __restrict__ y,
                                  const __nv_bfloat16* __restrict__ gate, int rows, int cols) {
  const std::size_t total = std::size_t(rows) * cols;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int c = int(idx % cols);
  h[idx] = __float2bfloat16_rn(fmaf(__bfloat162float(gate[c]), __bfloat162float(y[idx]), __bfloat162float(h[idx])));
}

__global__ void __launch_bounds__(k_threads)
    swiglu_strided_bf16_kernel(const __nv_bfloat16* __restrict__ in_base, int in_row_stride, int in_col_offset,
                               __nv_bfloat16* __restrict__ out_base, int out_row_stride, int out_col_offset, int rows,
                               int hidden_dim) {
  const std::size_t total = std::size_t(rows) * hidden_dim;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int r = int(idx / hidden_dim);
  const int c = int(idx % hidden_dim);
  const __nv_bfloat16* in_row = in_base + std::size_t(r) * in_row_stride + in_col_offset;
  const float g = __bfloat162float(in_row[c]);
  const float u = __bfloat162float(in_row[hidden_dim + c]);
  const float silu_g = g / (1.0f + expf(-g));
  out_base[std::size_t(r) * out_row_stride + out_col_offset + c] = __float2bfloat16_rn(silu_g * u);
}

__global__ void __launch_bounds__(128)
    qk_rmsnorm_rope_4d_bf16_kernel(const __nv_bfloat16* __restrict__ qkv_in, int qkv_row_stride,
                                   const __nv_bfloat16* __restrict__ q_norm_w,
                                   const __nv_bfloat16* __restrict__ k_norm_w, const float* __restrict__ cos_table,
                                   const float* __restrict__ sin_table, __nv_bfloat16* __restrict__ q_out,
                                   __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ v_out, int tokens,
                                   int rope_tok_offset, int heads, int head_dim, float eps) {
  const int th = int(blockIdx.x);
  const int tok = th / heads;
  const int h = th % heads;
  if (tok >= tokens) return;

  const int d = int(threadIdx.x);
  if (d >= head_dim) return;
  const int width = heads * head_dim;
  const __nv_bfloat16* row = qkv_in + std::size_t(tok) * qkv_row_stride;
  const int off = h * head_dim + d;
  const float qv = __bfloat162float(row[off]);
  const float kv = __bfloat162float(row[width + off]);
  const __nv_bfloat16 vv = row[2 * width + off];

  __shared__ float s_q[128];
  __shared__ float s_k[128];
  __shared__ float s_q_sq[4];
  __shared__ float s_k_sq[4];

  float q_sq = qv * qv;
  float k_sq = kv * kv;
  for (int s = 16; s > 0; s >>= 1) {
    q_sq += __shfl_down_sync(0xffffffffu, q_sq, s);
    k_sq += __shfl_down_sync(0xffffffffu, k_sq, s);
  }
  const int lane = d & 31;
  const int warp = d >> 5;
  if (lane == 0) {
    s_q_sq[warp] = q_sq;
    s_k_sq[warp] = k_sq;
  }
  __syncthreads();
  const float q_inv = rsqrtf((s_q_sq[0] + s_q_sq[1] + s_q_sq[2] + s_q_sq[3]) / float(head_dim) + eps);
  const float k_inv = rsqrtf((s_k_sq[0] + s_k_sq[1] + s_k_sq[2] + s_k_sq[3]) / float(head_dim) + eps);
  s_q[d] = qv * q_inv * (q_norm_w ? __bfloat162float(q_norm_w[d]) : 1.0f);
  s_k[d] = kv * k_inv * (k_norm_w ? __bfloat162float(k_norm_w[d]) : 1.0f);
  __syncthreads();

  const int half = head_dim >> 1;
  const int pair = d >> 1;
  const int is_odd = d & 1;
  const std::size_t r_idx = std::size_t(rope_tok_offset + tok) * half + pair;
  const float c = cos_table[r_idx];
  const float s = sin_table[r_idx];
  const float q0 = s_q[pair << 1];
  const float q1 = s_q[(pair << 1) + 1];
  const float k0 = s_k[pair << 1];
  const float k1 = s_k[(pair << 1) + 1];

  const std::size_t out_idx = std::size_t(tok) * width + off;
  q_out[out_idx] = __float2bfloat16_rn(is_odd ? (q0 * s + q1 * c) : (q0 * c - q1 * s));
  k_out[out_idx] = __float2bfloat16_rn(is_odd ? (k0 * s + k1 * c) : (k0 * c - k1 * s));
  v_out[out_idx] = vv;
}

__global__ void __launch_bounds__(k_threads)
    copy_2d_bf16_kernel(const __nv_bfloat16* __restrict__ src, int src_stride, __nv_bfloat16* __restrict__ dst,
                        int dst_stride, int rows, int cols) {
  const std::size_t total = std::size_t(rows) * cols;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int r = int(idx / cols);
  const int c = int(idx % cols);
  dst[std::size_t(r) * dst_stride + c] = src[std::size_t(r) * src_stride + c];
}

__global__ void __launch_bounds__(k_threads)
    f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx < count) dst[idx] = __float2bfloat16_rn(src[idx]);
}

__global__ void __launch_bounds__(k_threads)
    euler_step_f32_kernel(float* __restrict__ z, const __nv_bfloat16* __restrict__ v, float delta, std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx < count) z[idx] = fmaf(__bfloat162float(v[idx]), delta, z[idx]);
}

__global__ void __launch_bounds__(128)
    sinusoidal_timestep_bf16_kernel(float timestep, __nv_bfloat16* __restrict__ out, int half_dim) {
  const int i = int(blockIdx.x) * 128 + int(threadIdx.x);
  if (i >= half_dim) return;
  constexpr float k_log_max = 9.210340371976184f;
  const float freq = __expf(-k_log_max * float(i) / float(half_dim));
  const float arg = timestep * 1000.0f * freq;
  out[i] = __float2bfloat16_rn(__cosf(arg));
  out[half_dim + i] = __float2bfloat16_rn(__sinf(arg));
}

}

void silu_bf16(const __nv_bfloat16* x, __nv_bfloat16* out, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  TELA_CHECK(x && out, "flux2::silu_bf16: null pointer");
  silu_bf16_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(x, out, count);
  CUDA_CHECK(cudaGetLastError());
}

void layer_norm_modulate_bf16(const __nv_bfloat16* x, const __nv_bfloat16* shift, const __nv_bfloat16* scale,
                              __nv_bfloat16* out, int rows, int cols, float eps, cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  TELA_CHECK(x && shift && scale && out, "flux2::layer_norm_modulate_bf16: null pointer");
  layer_norm_modulate_bf16_kernel<<<static_cast<unsigned>(rows), k_threads, 0, stream>>>(x, shift, scale, out, rows,
                                                                                         cols, eps);
  CUDA_CHECK(cudaGetLastError());
}

void gate_residual_add_bf16(__nv_bfloat16* h, const __nv_bfloat16* y, const __nv_bfloat16* gate, int rows, int cols,
                            cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  TELA_CHECK(h && y && gate, "flux2::gate_residual_add_bf16: null pointer");
  const std::size_t total = std::size_t(rows) * cols;
  gate_residual_add_bf16_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(h, y, gate, rows, cols);
  CUDA_CHECK(cudaGetLastError());
}

void swiglu_strided_bf16(const __nv_bfloat16* in_base, int in_row_stride, int in_col_offset, __nv_bfloat16* out_base,
                         int out_row_stride, int out_col_offset, int rows, int hidden_dim, cudaStream_t stream) {
  if (rows <= 0 || hidden_dim <= 0) return;
  TELA_CHECK(in_base && out_base, "flux2::swiglu_strided_bf16: null pointer");
  const std::size_t total = std::size_t(rows) * hidden_dim;
  swiglu_strided_bf16_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      in_base, in_row_stride, in_col_offset, out_base, out_row_stride, out_col_offset, rows, hidden_dim);
  CUDA_CHECK(cudaGetLastError());
}

void qk_rmsnorm_rope_4d_bf16(const __nv_bfloat16* qkv_in, int qkv_row_stride, const __nv_bfloat16* q_norm_w,
                             const __nv_bfloat16* k_norm_w, const float* cos_table, const float* sin_table,
                             __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out, int tokens,
                             int rope_tok_offset, int heads, int head_dim, float eps, cudaStream_t stream) {
  if (tokens <= 0 || heads <= 0) return;
  TELA_CHECK(qkv_in && cos_table && sin_table && q_out && k_out && v_out && head_dim == 128,
             "flux2::qk_rmsnorm_rope_4d_bf16: invalid args");
  qk_rmsnorm_rope_4d_bf16_kernel<<<static_cast<unsigned>(tokens * heads), 128, 0, stream>>>(
      qkv_in, qkv_row_stride, q_norm_w, k_norm_w, cos_table, sin_table, q_out, k_out, v_out, tokens, rope_tok_offset,
      heads, head_dim, eps);
  CUDA_CHECK(cudaGetLastError());
}

void copy_2d_bf16(const __nv_bfloat16* src, int src_stride, __nv_bfloat16* dst, int dst_stride, int rows, int cols,
                  cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  TELA_CHECK(src && dst, "flux2::copy_2d_bf16: null pointer");
  const std::size_t total = std::size_t(rows) * cols;
  copy_2d_bf16_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(src, src_stride, dst, dst_stride, rows,
                                                                              cols);
  CUDA_CHECK(cudaGetLastError());
}

void f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  TELA_CHECK(src && dst, "flux2::f32_to_bf16: null pointer");
  f32_to_bf16_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(src, dst, count);
  CUDA_CHECK(cudaGetLastError());
}

void euler_step_f32(float* z, const __nv_bfloat16* v, float delta, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  TELA_CHECK(z && v, "flux2::euler_step_f32: null pointer");
  euler_step_f32_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(z, v, delta, count);
  CUDA_CHECK(cudaGetLastError());
}

void sinusoidal_timestep_bf16(float timestep, __nv_bfloat16* out, int embed_dim, cudaStream_t stream) {
  TELA_CHECK(out && embed_dim > 0 && (embed_dim % 2) == 0, "flux2::sinusoidal_timestep_bf16: invalid args");
  const int half = embed_dim / 2;
  sinusoidal_timestep_bf16_kernel<<<blocks_for(static_cast<std::size_t>(half), 128), 128, 0, stream>>>(
      timestep, out, half);
  CUDA_CHECK(cudaGetLastError());
}

void fill_normal_philox(float* out, std::size_t count, std::uint64_t seed, cudaStream_t stream) {
  tela::kernels::fill_normal_philox(out, count, seed, 0, stream);
}

}

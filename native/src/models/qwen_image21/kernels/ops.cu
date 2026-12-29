#include "models/qwen_image21/kernels/ops.h"

#include "core/check.h"
#include "kernels/common/philox.cuh"

#include <cmath>
#include <cstddef>

namespace tela::models::qwen_image21::kernels {
namespace {

constexpr int k_threads = 256;

inline unsigned grid_for(std::size_t n, int threads) noexcept {
  return static_cast<unsigned>((n + static_cast<std::size_t>(threads) - 1u) / static_cast<std::size_t>(threads));
}

__global__ void __launch_bounds__(k_threads)
    zero_centered_rmsnorm_bf16_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
                                      __nv_bfloat16* __restrict__ out, int rows, int cols, float eps) {
  const int r = int(blockIdx.x);
  if (r >= rows) return;
  const __nv_bfloat16* xr = x + std::size_t(r) * cols;
  __nv_bfloat16* orow = out + std::size_t(r) * cols;

  float sq = 0.0f;
  for (int c = int(threadIdx.x); c < cols; c += k_threads) {
    const float v = __bfloat162float(xr[c]);
    sq += v * v;
  }
  __shared__ float s_sq[8];
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
  const int lane = int(threadIdx.x) & 31;
  const int warp = int(threadIdx.x) >> 5;
  if (lane == 0) s_sq[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float w = (lane < 8) ? s_sq[lane] : 0.0f;
    for (int off = 4; off > 0; off >>= 1) w += __shfl_down_sync(0xffffffffu, w, off);
    if (lane == 0) s_sq[0] = rsqrtf(w / float(cols) + eps);
  }
  __syncthreads();
  const float inv = s_sq[0];
  for (int c = int(threadIdx.x); c < cols; c += k_threads) {
    const float wv = __bfloat162float(weight[c]) + 1.0f;
    orow[c] = __float2bfloat16_rn(__bfloat162float(xr[c]) * inv * wv);
  }
}

__global__ void __launch_bounds__(k_threads)
    gelu_tanh_bf16_kernel(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= count) return;
  const float v = __bfloat162float(x[idx]);
  constexpr float k_s2pi = 0.7978845608028654f;
  const float inner = k_s2pi * (v + 0.044715f * v * v * v);
  out[idx] = __float2bfloat16_rn(0.5f * v * (1.0f + tanhf(inner)));
}

__global__ void __launch_bounds__(k_threads)
    silu_bf16_kernel(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx < count) {
    const float v = __bfloat162float(x[idx]);
    out[idx] = __float2bfloat16_rn(v / (1.0f + __expf(-v)));
  }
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

__global__ void __launch_bounds__(k_threads)
    layer_norm_scale_split_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                       const __nv_bfloat16* __restrict__ scale_prefix,
                                       const __nv_bfloat16* __restrict__ scale_target, __nv_bfloat16* __restrict__ out,
                                       int rows, int prefix_len, int cols, float eps) {
  const int r = int(blockIdx.x);
  if (r >= rows) return;
  const __nv_bfloat16* xr = x + std::size_t(r) * cols;
  __nv_bfloat16* orow = out + std::size_t(r) * cols;
  const __nv_bfloat16* sc = (r < prefix_len) ? scale_prefix : scale_target;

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
    orow[c] = __float2bfloat16_rn(n * (1.0f + __bfloat162float(sc[c])));
  }
}

__global__ void __launch_bounds__(k_threads)
    tanh_gate_residual_split_bf16_kernel(__nv_bfloat16* __restrict__ h, const __nv_bfloat16* __restrict__ y,
                                         const __nv_bfloat16* __restrict__ gate_prefix,
                                         const __nv_bfloat16* __restrict__ gate_target, int rows, int prefix_len,
                                         int cols) {
  const std::size_t total = std::size_t(rows) * cols;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int r = int(idx / cols);
  const int c = int(idx % cols);
  const float g = tanhf(__bfloat162float((r < prefix_len ? gate_prefix : gate_target)[c]));
  h[idx] = __float2bfloat16_rn(fmaf(g, __bfloat162float(y[idx]), __bfloat162float(h[idx])));
}

__global__ void __launch_bounds__(k_threads)
    swiglu_bf16_kernel(const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ out, int rows,
                       int hidden_dim) {
  const std::size_t total = std::size_t(rows) * hidden_dim;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int r = int(idx / hidden_dim);
  const int c = int(idx % hidden_dim);
  const __nv_bfloat16* row = in + std::size_t(r) * (2 * hidden_dim);
  const float g = __bfloat162float(row[c]);
  const float u = __bfloat162float(row[hidden_dim + c]);
  out[idx] = __float2bfloat16_rn((g / (1.0f + __expf(-g))) * u);
}

__global__ void __launch_bounds__(128)
    qk_rmsnorm_rope_3d_bf16_kernel(const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ q_norm_w,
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
  const __nv_bfloat16* row = qkv + std::size_t(tok) * (3 * width);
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

__global__ void __launch_bounds__(128)
    causal_attn_segment_bf16_kernel(const __nv_bfloat16* __restrict__ q_all, const __nv_bfloat16* __restrict__ k_all,
                                    const __nv_bfloat16* __restrict__ v_all, __nv_bfloat16* __restrict__ out_seg,
                                    int seg_start, int seg_len, int heads, int head_dim) {
  const int th = int(blockIdx.x);
  const int qi_local = th / heads;
  const int h = th % heads;
  if (qi_local >= seg_len) return;
  const int d = int(threadIdx.x);
  if (d >= head_dim) return;

  const int width = heads * head_dim;
  const int qi = seg_start + qi_local;
  const int kv_limit = qi + 1;
  const float qv = __bfloat162float(q_all[std::size_t(qi) * width + h * head_dim + d]);
  const float scale = rsqrtf(float(head_dim));

  __shared__ float s_warp[4];
  __shared__ float s_score[1];
  float m_val = -1e30f;
  float l_val = 0.0f;
  float acc = 0.0f;

  for (int ki = 0; ki < kv_limit; ++ki) {
    const std::size_t k_idx = std::size_t(ki) * width + h * head_dim + d;
    float dot = qv * __bfloat162float(k_all[k_idx]);
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    const int lane = d & 31;
    const int warp = d >> 5;
    if (lane == 0) s_warp[warp] = dot;
    __syncthreads();
    if (d == 0) s_score[0] = (s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]) * scale;
    __syncthreads();
    const float sc = s_score[0];
    const float new_m = fmaxf(m_val, sc);
    const float alpha = __expf(m_val - new_m);
    const float p = __expf(sc - new_m);
    l_val = l_val * alpha + p;
    m_val = new_m;
    acc = acc * alpha + p * __bfloat162float(v_all[k_idx]);
  }
  out_seg[std::size_t(qi_local) * width + h * head_dim + d] = __float2bfloat16_rn(acc / fmaxf(l_val, 1e-12f));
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

__global__ void __launch_bounds__(k_threads)
    vae_rms_norm_nhwc_bf16_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ gamma,
                                  __nv_bfloat16* __restrict__ out, int pixels, int channels, int apply_silu) {
  const int p = int(blockIdx.x);
  if (p >= pixels) return;
  const __nv_bfloat16* xr = x + std::size_t(p) * channels;
  __nv_bfloat16* orow = out + std::size_t(p) * channels;

  float sq = 0.0f;
  for (int c = int(threadIdx.x); c < channels; c += k_threads) {
    const float v = __bfloat162float(xr[c]);
    sq += v * v;
  }
  __shared__ float s_sq[8];
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
  const int lane = int(threadIdx.x) & 31;
  const int warp = int(threadIdx.x) >> 5;
  if (lane == 0) s_sq[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float w = (lane < 8) ? s_sq[lane] : 0.0f;
    for (int off = 4; off > 0; off >>= 1) w += __shfl_down_sync(0xffffffffu, w, off);
    if (lane == 0) {
      const float norm = fmaxf(sqrtf(w), 1e-12f);
      s_sq[0] = sqrtf(float(channels)) / norm;
    }
  }
  __syncthreads();
  const float scale = s_sq[0];
  for (int c = int(threadIdx.x); c < channels; c += k_threads) {
    float v = __bfloat162float(xr[c]) * scale * gamma[c];
    if (apply_silu) v = v / (1.0f + __expf(-v));
    orow[c] = __float2bfloat16_rn(v);
  }
}

__global__ void __launch_bounds__(k_threads)
    vae_dup_up_add_nhwc_bf16_kernel(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst, int in_h,
                                    int in_w, int in_c, int out_c, int factor_t) {
  const int out_h = in_h * 2;
  const int out_w = in_w * 2;
  const std::size_t total = std::size_t(out_h) * out_w * out_c;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int c = int(idx % out_c);
  const std::size_t pix = idx / out_c;
  const int ow = int(pix % out_w);
  const int oh = int(pix / out_w);
  const int ih = oh >> 1;
  const int iw = ow >> 1;
  const int fh = oh & 1;
  const int fw = ow & 1;
  const int repeats = (out_c * factor_t * 4) / in_c;
  const int t_idx = factor_t - 1;
  const int flat_c = ((c * factor_t + t_idx) * 2 + fh) * 2 + fw;
  const int src_c = flat_c / repeats;
  const float v = __bfloat162float(src[(std::size_t(ih) * in_w + iw) * in_c + src_c]);
  dst[idx] = __float2bfloat16_rn(__bfloat162float(dst[idx]) + v);
}

__global__ void __launch_bounds__(k_threads)
    vae_avg_down_add_nhwc_bf16_kernel(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst, int in_h,
                                      int in_w, int in_c, int out_c, int factor_t, int factor_s) {
  const int out_h = in_h / factor_s;
  const int out_w = in_w / factor_s;
  const std::size_t total = std::size_t(out_h) * out_w * out_c;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int oc = int(idx % out_c);
  const std::size_t pix = idx / out_c;
  const int ow = int(pix % out_w);
  const int oh = int(pix / out_w);
  const int factor = factor_t * factor_s * factor_s;
  const int group_size = (in_c * factor) / out_c;
  const int base_flat = oc * group_size;
  float sum = 0.0f;
  for (int g = 0; g < group_size; ++g) {
    const int flat = base_flat + g;
    const int sc = flat / factor;
    const int rem = flat % factor;
    const int ft = rem / (factor_s * factor_s);
    const int srem = rem % (factor_s * factor_s);
    const int fh = srem / factor_s;
    const int fw = srem % factor_s;
    if (ft == factor_t - 1) {
      const int ih = oh * factor_s + fh;
      const int iw = ow * factor_s + fw;
      sum += __bfloat162float(src[(std::size_t(ih) * in_w + iw) * in_c + sc]);
    }
  }
  dst[idx] = __float2bfloat16_rn(__bfloat162float(dst[idx]) + sum / float(group_size));
}

__global__ void __launch_bounds__(k_threads)
    vae_zero_pad_br_nhwc_bf16_kernel(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst, int h,
                                     int w, int c) {
  const int ph = h + 1;
  const int pw = w + 1;
  const std::size_t total = std::size_t(ph) * pw * c;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int ch = int(idx % c);
  const std::size_t pix = idx / c;
  const int x = int(pix % pw);
  const int y = int(pix / pw);
  dst[idx] = (y < h && x < w) ? src[(std::size_t(y) * w + x) * c + ch] : __float2bfloat16_rn(0.0f);
}

__global__ void __launch_bounds__(k_threads)
    vae_attn_nhwc_bf16_kernel(const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ out, int pixels,
                              int channels) {
  const int qi = int(blockIdx.x);
  if (qi >= pixels) return;
  const int tid = int(threadIdx.x);
  const float scale = rsqrtf(float(channels));
  const __nv_bfloat16* q_row = qkv + std::size_t(qi) * (3 * channels);

  float m_val = -1e30f;
  float l_val = 0.0f;
  __shared__ float s_dot[8];
  __shared__ float s_w[1];

  float acc[8];
  for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

  for (int ki = 0; ki < pixels; ++ki) {
    const __nv_bfloat16* k_row = qkv + std::size_t(ki) * (3 * channels) + channels;
    const __nv_bfloat16* v_row = k_row + channels;
    float dot = 0.0f;
    for (int c = tid; c < channels; c += k_threads) {
      dot += __bfloat162float(q_row[c]) * __bfloat162float(k_row[c]);
    }
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) s_dot[warp] = dot;
    __syncthreads();
    if (warp == 0) {
      float w = (lane < 8) ? s_dot[lane] : 0.0f;
      for (int off = 4; off > 0; off >>= 1) w += __shfl_down_sync(0xffffffffu, w, off);
      if (lane == 0) s_w[0] = w * scale;
    }
    __syncthreads();
    const float score = s_w[0];
    const float new_m = fmaxf(m_val, score);
    const float alpha = __expf(m_val - new_m);
    const float p = __expf(score - new_m);
    l_val = l_val * alpha + p;
    m_val = new_m;
    int slot = 0;
    for (int c = tid; c < channels && slot < 8; c += k_threads, ++slot) {
      acc[slot] = acc[slot] * alpha + p * __bfloat162float(v_row[c]);
    }
  }
  const float inv_l = 1.0f / fmaxf(l_val, 1e-12f);
  __nv_bfloat16* o_row = out + std::size_t(qi) * channels;
  int slot = 0;
  for (int c = tid; c < channels && slot < 8; c += k_threads, ++slot) {
    o_row[c] = __float2bfloat16_rn(acc[slot] * inv_l);
  }
}

__global__ void __launch_bounds__(k_threads)
    vae_rgb_u8_to_rgba_nhwc_bf16_kernel(const std::uint8_t* __restrict__ rgb, __nv_bfloat16* __restrict__ dst,
                                        int pixels) {
  const int p = int(blockIdx.x) * k_threads + int(threadIdx.x);
  if (p >= pixels) return;
  const std::uint8_t* s = rgb + std::size_t(p) * 3u;
  __nv_bfloat16* d = dst + std::size_t(p) * 4u;
  d[0] = __float2bfloat16_rn(float(s[0]) * (1.0f / 127.5f) - 1.0f);
  d[1] = __float2bfloat16_rn(float(s[1]) * (1.0f / 127.5f) - 1.0f);
  d[2] = __float2bfloat16_rn(float(s[2]) * (1.0f / 127.5f) - 1.0f);
  d[3] = __float2bfloat16_rn(1.0f);
}

__global__ void __launch_bounds__(k_threads)
    vae_rgba_nhwc_bf16_to_rgb_u8_kernel(const __nv_bfloat16* __restrict__ src, std::uint8_t* __restrict__ rgb,
                                        int pixels) {
  const int p = int(blockIdx.x) * k_threads + int(threadIdx.x);
  if (p >= pixels) return;
  const __nv_bfloat16* s = src + std::size_t(p) * 4u;
  std::uint8_t* d = rgb + std::size_t(p) * 3u;
  for (int c = 0; c < 3; ++c) {
    const float v = fminf(fmaxf(__bfloat162float(s[c]), -1.0f), 1.0f);
    d[c] = static_cast<std::uint8_t>(rintf((v + 1.0f) * 127.5f));
  }
}

__global__ void __launch_bounds__(k_threads)
    vae_chw_f32_to_nhwc_bf16_kernel(const float* __restrict__ src_chw, __nv_bfloat16* __restrict__ dst_nhwc, int c,
                                    int hw) {
  const std::size_t total = std::size_t(c) * hw;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int ch = int(idx % c);
  const int p = int(idx / c);
  dst_nhwc[idx] = __float2bfloat16_rn(src_chw[std::size_t(ch) * hw + p]);
}

__global__ void __launch_bounds__(k_threads)
    vae_nhwc_bf16_to_chw_f32_kernel(const __nv_bfloat16* __restrict__ src_nhwc, float* __restrict__ dst_chw, int c,
                                    int hw) {
  const std::size_t total = std::size_t(c) * hw;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int p = int(idx % hw);
  const int ch = int(idx / hw);
  dst_chw[idx] = __bfloat162float(src_nhwc[std::size_t(p) * c + ch]);
}

__global__ void __launch_bounds__(k_threads)
    vae_add_inplace_bf16_kernel(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src,
                                std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx < count) dst[idx] = __float2bfloat16_rn(__bfloat162float(dst[idx]) + __bfloat162float(src[idx]));
}

}

void zero_centered_rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* weight, __nv_bfloat16* out, int rows,
                                int cols, float eps, cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  zero_centered_rmsnorm_bf16_kernel<<<static_cast<unsigned>(rows), k_threads, 0, stream>>>(x, weight, out, rows, cols,
                                                                                           eps);
  CUDA_CHECK(cudaGetLastError());
}

void gelu_tanh_bf16(const __nv_bfloat16* x, __nv_bfloat16* out, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  gelu_tanh_bf16_kernel<<<grid_for(count, k_threads), k_threads, 0, stream>>>(x, out, count);
  CUDA_CHECK(cudaGetLastError());
}

void silu_bf16(const __nv_bfloat16* x, __nv_bfloat16* out, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  silu_bf16_kernel<<<grid_for(count, k_threads), k_threads, 0, stream>>>(x, out, count);
  CUDA_CHECK(cudaGetLastError());
}

void sinusoidal_timestep_bf16(float timestep, __nv_bfloat16* out, int embed_dim, cudaStream_t stream) {
  const int half = embed_dim / 2;
  sinusoidal_timestep_bf16_kernel<<<grid_for(static_cast<std::size_t>(half), 128), 128, 0, stream>>>(timestep, out,
                                                                                                     half);
  CUDA_CHECK(cudaGetLastError());
}

void layer_norm_scale_split_bf16(const __nv_bfloat16* x, const __nv_bfloat16* scale_prefix,
                                 const __nv_bfloat16* scale_target, __nv_bfloat16* out, int rows, int prefix_len,
                                 int cols, float eps, cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  layer_norm_scale_split_bf16_kernel<<<static_cast<unsigned>(rows), k_threads, 0, stream>>>(
      x, scale_prefix, scale_target, out, rows, prefix_len, cols, eps);
  CUDA_CHECK(cudaGetLastError());
}

void tanh_gate_residual_split_bf16(__nv_bfloat16* h, const __nv_bfloat16* y, const __nv_bfloat16* gate_prefix,
                                   const __nv_bfloat16* gate_target, int rows, int prefix_len, int cols,
                                   cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  const std::size_t total = std::size_t(rows) * cols;
  tanh_gate_residual_split_bf16_kernel<<<grid_for(total, k_threads), k_threads, 0, stream>>>(
      h, y, gate_prefix, gate_target, rows, prefix_len, cols);
  CUDA_CHECK(cudaGetLastError());
}

void swiglu_bf16(const __nv_bfloat16* in, __nv_bfloat16* out, int rows, int hidden_dim, cudaStream_t stream) {
  if (rows <= 0 || hidden_dim <= 0) return;
  const std::size_t total = std::size_t(rows) * hidden_dim;
  swiglu_bf16_kernel<<<grid_for(total, k_threads), k_threads, 0, stream>>>(in, out, rows, hidden_dim);
  CUDA_CHECK(cudaGetLastError());
}

void qk_rmsnorm_rope_3d_bf16(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
                             const float* cos_table, const float* sin_table, __nv_bfloat16* q_out,
                             __nv_bfloat16* k_out, __nv_bfloat16* v_out, int tokens, int rope_tok_offset, int heads,
                             int head_dim, float eps, cudaStream_t stream) {
  if (tokens <= 0 || heads <= 0) return;
  qk_rmsnorm_rope_3d_bf16_kernel<<<static_cast<unsigned>(tokens * heads), 128, 0, stream>>>(
      qkv, q_norm_w, k_norm_w, cos_table, sin_table, q_out, k_out, v_out, tokens, rope_tok_offset, heads, head_dim,
      eps);
  CUDA_CHECK(cudaGetLastError());
}

void causal_attn_segment_bf16(const __nv_bfloat16* q_all, const __nv_bfloat16* k_all, const __nv_bfloat16* v_all,
                              __nv_bfloat16* out_seg, int seg_start, int seg_len, int heads, int head_dim,
                              cudaStream_t stream) {
  if (seg_len <= 0 || heads <= 0) return;
  causal_attn_segment_bf16_kernel<<<static_cast<unsigned>(seg_len * heads), 128, 0, stream>>>(
      q_all, k_all, v_all, out_seg, seg_start, seg_len, heads, head_dim);
  CUDA_CHECK(cudaGetLastError());
}

void f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  f32_to_bf16_kernel<<<grid_for(count, k_threads), k_threads, 0, stream>>>(src, dst, count);
  CUDA_CHECK(cudaGetLastError());
}

void euler_step_f32(float* z, const __nv_bfloat16* v, float delta, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  euler_step_f32_kernel<<<grid_for(count, k_threads), k_threads, 0, stream>>>(z, v, delta, count);
  CUDA_CHECK(cudaGetLastError());
}

void fill_normal_philox(float* out, std::size_t count, std::uint64_t seed, cudaStream_t stream) {
  tela::kernels::fill_normal_philox(out, count, seed, 0, stream);
}

void vae_rms_norm_nhwc_bf16(const __nv_bfloat16* x, const float* gamma, __nv_bfloat16* out, int pixels, int channels,
                            bool apply_silu, cudaStream_t stream) {
  if (pixels <= 0 || channels <= 0) return;
  vae_rms_norm_nhwc_bf16_kernel<<<static_cast<unsigned>(pixels), k_threads, 0, stream>>>(
      x, gamma, out, pixels, channels, apply_silu ? 1 : 0);
  CUDA_CHECK(cudaGetLastError());
}

void vae_dup_up_add_nhwc_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, int in_h, int in_w, int in_c, int out_c,
                              int factor_t, cudaStream_t stream) {
  const std::size_t total = std::size_t(in_h * 2) * std::size_t(in_w * 2) * out_c;
  if (total == 0) return;
  vae_dup_up_add_nhwc_bf16_kernel<<<grid_for(total, k_threads), k_threads, 0, stream>>>(
      src, dst, in_h, in_w, in_c, out_c, factor_t);
  CUDA_CHECK(cudaGetLastError());
}

void vae_avg_down_add_nhwc_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, int in_h, int in_w, int in_c, int out_c,
                                int factor_t, int factor_s, cudaStream_t stream) {
  const std::size_t total = std::size_t(in_h / factor_s) * std::size_t(in_w / factor_s) * out_c;
  if (total == 0) return;
  vae_avg_down_add_nhwc_bf16_kernel<<<grid_for(total, k_threads), k_threads, 0, stream>>>(
      src, dst, in_h, in_w, in_c, out_c, factor_t, factor_s);
  CUDA_CHECK(cudaGetLastError());
}

void vae_zero_pad_br_nhwc_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, int h, int w, int c, cudaStream_t stream) {
  const std::size_t total = std::size_t(h + 1) * std::size_t(w + 1) * c;
  if (total == 0) return;
  vae_zero_pad_br_nhwc_bf16_kernel<<<grid_for(total, k_threads), k_threads, 0, stream>>>(src, dst, h, w, c);
  CUDA_CHECK(cudaGetLastError());
}

void vae_attn_nhwc_bf16(const __nv_bfloat16* qkv, __nv_bfloat16* out, int pixels, int channels, cudaStream_t stream) {
  if (pixels <= 0 || channels <= 0) return;
  TELA_CHECK(channels <= 2048, "qwen_image21::vae_attn_nhwc_bf16: channels > 2048 unsupported");
  vae_attn_nhwc_bf16_kernel<<<static_cast<unsigned>(pixels), k_threads, 0, stream>>>(qkv, out, pixels, channels);
  CUDA_CHECK(cudaGetLastError());
}

void vae_rgb_u8_to_rgba_nhwc_bf16(const std::uint8_t* rgb, __nv_bfloat16* dst, int pixels, cudaStream_t stream) {
  if (pixels <= 0) return;
  vae_rgb_u8_to_rgba_nhwc_bf16_kernel<<<grid_for(static_cast<std::size_t>(pixels), k_threads), k_threads, 0, stream>>>(
      rgb, dst, pixels);
  CUDA_CHECK(cudaGetLastError());
}

void vae_rgba_nhwc_bf16_to_rgb_u8(const __nv_bfloat16* src, std::uint8_t* rgb, int pixels, cudaStream_t stream) {
  if (pixels <= 0) return;
  vae_rgba_nhwc_bf16_to_rgb_u8_kernel<<<grid_for(static_cast<std::size_t>(pixels), k_threads), k_threads, 0, stream>>>(
      src, rgb, pixels);
  CUDA_CHECK(cudaGetLastError());
}

void vae_chw_f32_to_nhwc_bf16(const float* src_chw, __nv_bfloat16* dst_nhwc, int c, int h, int w, cudaStream_t stream) {
  const int hw = h * w;
  const std::size_t total = std::size_t(c) * hw;
  if (total == 0) return;
  vae_chw_f32_to_nhwc_bf16_kernel<<<grid_for(total, k_threads), k_threads, 0, stream>>>(src_chw, dst_nhwc, c, hw);
  CUDA_CHECK(cudaGetLastError());
}

void vae_nhwc_bf16_to_chw_f32(const __nv_bfloat16* src_nhwc, float* dst_chw, int c, int h, int w, cudaStream_t stream) {
  const int hw = h * w;
  const std::size_t total = std::size_t(c) * hw;
  if (total == 0) return;
  vae_nhwc_bf16_to_chw_f32_kernel<<<grid_for(total, k_threads), k_threads, 0, stream>>>(src_nhwc, dst_chw, c, hw);
  CUDA_CHECK(cudaGetLastError());
}

void vae_add_inplace_bf16(__nv_bfloat16* dst, const __nv_bfloat16* src, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  vae_add_inplace_bf16_kernel<<<grid_for(count, k_threads), k_threads, 0, stream>>>(dst, src, count);
  CUDA_CHECK(cudaGetLastError());
}

}

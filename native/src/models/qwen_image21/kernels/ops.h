#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::models::qwen_image21::kernels {

void zero_centered_rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* weight, __nv_bfloat16* out, int rows,
                                int cols, float eps, cudaStream_t stream);

void gelu_tanh_bf16(const __nv_bfloat16* x, __nv_bfloat16* out, std::size_t count, cudaStream_t stream);

void silu_bf16(const __nv_bfloat16* x, __nv_bfloat16* out, std::size_t count, cudaStream_t stream);

void sinusoidal_timestep_bf16(float timestep, __nv_bfloat16* out, int embed_dim, cudaStream_t stream);

void layer_norm_scale_split_bf16(const __nv_bfloat16* x, const __nv_bfloat16* scale_prefix,
                                 const __nv_bfloat16* scale_target, __nv_bfloat16* out, int rows, int prefix_len,
                                 int cols, float eps, cudaStream_t stream);

void tanh_gate_residual_split_bf16(__nv_bfloat16* h, const __nv_bfloat16* y, const __nv_bfloat16* gate_prefix,
                                   const __nv_bfloat16* gate_target, int rows, int prefix_len, int cols,
                                   cudaStream_t stream);

void swiglu_bf16(const __nv_bfloat16* in, __nv_bfloat16* out, int rows, int hidden_dim, cudaStream_t stream);

void qk_rmsnorm_rope_3d_bf16(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
                             const float* cos_table, const float* sin_table, __nv_bfloat16* q_out,
                             __nv_bfloat16* k_out, __nv_bfloat16* v_out, int tokens, int rope_tok_offset, int heads,
                             int head_dim, float eps, cudaStream_t stream);

void causal_attn_segment_bf16(const __nv_bfloat16* q_all, const __nv_bfloat16* k_all, const __nv_bfloat16* v_all,
                              __nv_bfloat16* out_seg, int seg_start, int seg_len, int heads, int head_dim,
                              cudaStream_t stream);

void f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t count, cudaStream_t stream);

void euler_step_f32(float* z, const __nv_bfloat16* v, float delta, std::size_t count, cudaStream_t stream);

void fill_normal_philox(float* out, std::size_t count, std::uint64_t seed, cudaStream_t stream);

void vae_rms_norm_nhwc_bf16(const __nv_bfloat16* x, const float* gamma, __nv_bfloat16* out, int pixels, int channels,
                            bool apply_silu, cudaStream_t stream);

void vae_dup_up_add_nhwc_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, int in_h, int in_w, int in_c, int out_c,
                              int factor_t, cudaStream_t stream);

void vae_avg_down_add_nhwc_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, int in_h, int in_w, int in_c, int out_c,
                                int factor_t, int factor_s, cudaStream_t stream);

void vae_zero_pad_br_nhwc_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, int h, int w, int c, cudaStream_t stream);

void vae_attn_nhwc_bf16(const __nv_bfloat16* qkv, __nv_bfloat16* out, int pixels, int channels, cudaStream_t stream);

void vae_rgb_u8_to_rgba_nhwc_bf16(const std::uint8_t* rgb, __nv_bfloat16* dst, int pixels, cudaStream_t stream);

void vae_rgba_nhwc_bf16_to_rgb_u8(const __nv_bfloat16* src, std::uint8_t* rgb, int pixels, cudaStream_t stream);

void vae_chw_f32_to_nhwc_bf16(const float* src_chw, __nv_bfloat16* dst_nhwc, int c, int h, int w, cudaStream_t stream);

void vae_nhwc_bf16_to_chw_f32(const __nv_bfloat16* src_nhwc, float* dst_chw, int c, int h, int w, cudaStream_t stream);

void vae_add_inplace_bf16(__nv_bfloat16* dst, const __nv_bfloat16* src, std::size_t count, cudaStream_t stream);

}

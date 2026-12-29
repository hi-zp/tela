#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::models::flux2::kernels {

void silu_bf16(const __nv_bfloat16* x, __nv_bfloat16* out, std::size_t count, cudaStream_t stream);

void layer_norm_modulate_bf16(const __nv_bfloat16* x, const __nv_bfloat16* shift, const __nv_bfloat16* scale,
                              __nv_bfloat16* out, int rows, int cols, float eps, cudaStream_t stream);

void gate_residual_add_bf16(__nv_bfloat16* h, const __nv_bfloat16* y, const __nv_bfloat16* gate, int rows, int cols,
                            cudaStream_t stream);

void swiglu_strided_bf16(const __nv_bfloat16* in_base, int in_row_stride, int in_col_offset, __nv_bfloat16* out_base,
                         int out_row_stride, int out_col_offset, int rows, int hidden_dim, cudaStream_t stream);

void qk_rmsnorm_rope_4d_bf16(const __nv_bfloat16* qkv_in, int qkv_row_stride, const __nv_bfloat16* q_norm_w,
                             const __nv_bfloat16* k_norm_w, const float* cos_table, const float* sin_table,
                             __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out, int tokens,
                             int rope_tok_offset, int heads, int head_dim, float eps, cudaStream_t stream);

void copy_2d_bf16(const __nv_bfloat16* src, int src_stride, __nv_bfloat16* dst, int dst_stride, int rows, int cols,
                  cudaStream_t stream);

void f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t count, cudaStream_t stream);

void euler_step_f32(float* z, const __nv_bfloat16* v, float delta, std::size_t count, cudaStream_t stream);

void sinusoidal_timestep_bf16(float timestep, __nv_bfloat16* out, int embed_dim, cudaStream_t stream);

void fill_normal_philox(float* out, std::size_t count, std::uint64_t seed, cudaStream_t stream);

}

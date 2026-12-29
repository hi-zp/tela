#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tela::flux2_vae::kernels {

void pack_conv_oihw_to_ohwi_bf16(const void* src, int src_dtype, __nv_bfloat16* dst, int c_out, int c_in, int k,
                                 cudaStream_t stream);

void rgb_u8_to_nhwc_bf16(const std::uint8_t* rgb_u8, __nv_bfloat16* out_nhwc, int h, int w, cudaStream_t stream);

void nhwc_bf16_to_rgb_u8(const __nv_bfloat16* in_nhwc, std::uint8_t* rgb_u8, int h, int w, cudaStream_t stream);

void nhwc_bf16_to_nchw_f32_slice(const __nv_bfloat16* in_nhwc, float* out_nchw, int h, int w, int in_c, int out_c,
                                 cudaStream_t stream);

void nchw_f32_to_nhwc_bf16(const float* in_nchw, __nv_bfloat16* out_nhwc, int c, int h, int w, cudaStream_t stream);

}

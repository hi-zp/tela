#pragma once

#include "kernels/linear/linear.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace tela::models::qwen_image21 {

inline constexpr int k_default_turbo_steps = 8;
inline constexpr int k_default_base_steps = 28;
inline constexpr int k_spatial_multiple = 16;
inline constexpr int k_latent_channels = 64;
inline constexpr int k_head_dim = 128;
inline constexpr int k_time_embed_dim = 256;
inline constexpr float k_norm_eps = 1e-6f;
inline constexpr double k_rope_theta = 10000.0;
inline constexpr std::array<int, 3> k_axes_dims_rope = {16, 56, 56};

inline constexpr int k_min_image_side = 256;
inline constexpr int k_max_image_side = 8192;
inline constexpr std::int64_t k_max_image_pixels = 4096LL * 4096LL;
inline constexpr double k_max_aspect_ratio = 6.0;
inline constexpr int k_max_refs = 8;
inline constexpr std::size_t k_min_vram_bytes = std::size_t(6) << 30;

inline constexpr std::array<float, 64> k_latents_mean = {
    0.5126f,  0.7721f,  -0.0631f, 1.3506f,  -0.7855f, -2.1025f, -0.3458f, 1.3722f,
    1.8873f,  -1.7177f, -0.6510f, 0.2732f,  0.7562f,  -0.6163f, -1.0277f, 3.8363f,
    2.0210f,  0.0472f,  0.9320f,  2.0087f,  2.4954f,  -0.1391f, -1.4249f, 1.8464f,
    -0.5236f, 1.2826f,  3.7046f,  -1.3035f, 2.7286f,  -1.4518f, -1.9036f, -1.9955f,
    -0.0342f, -1.0265f, -0.7636f, 3.0555f,  0.0746f,  -3.0751f, -0.1076f, 1.7376f,
    -1.0914f, -1.9435f, -0.2784f, -1.3680f, 0.4809f,  -0.4433f, 0.3764f,  0.5729f,
    -2.0595f, 1.0960f,  -1.3260f, -2.0211f, -5.0179f, 0.5275f,  4.0162f,  1.8505f,
    0.3026f,  1.9373f,  1.4937f,  0.2632f,  0.5547f,  -1.7121f, -0.1562f, 0.0304f,
};

inline constexpr std::array<float, 64> k_latents_std = {
    3.2001f, 3.2936f, 3.4321f, 3.0091f, 3.1061f, 4.0379f, 4.0705f, 3.7910f,
    3.0785f, 3.6500f, 3.9308f, 3.0904f, 2.8778f, 3.7675f, 3.7320f, 5.0756f,
    3.2864f, 4.0397f, 3.1317f, 4.0443f, 2.9249f, 3.9454f, 3.0988f, 4.2489f,
    3.4896f, 3.8513f, 3.9323f, 3.4719f, 3.7498f, 4.2830f, 3.5694f, 4.2467f,
    3.9037f, 3.2947f, 5.0770f, 3.5075f, 3.2700f, 3.4767f, 2.8063f, 5.1125f,
    3.5327f, 4.7833f, 3.1286f, 4.1819f, 3.8527f, 3.8312f, 3.5605f, 4.3875f,
    3.9624f, 4.0168f, 3.5643f, 4.0550f, 5.5614f, 4.2963f, 4.4080f, 3.4959f,
    3.8747f, 3.7608f, 3.5735f, 3.1490f, 3.7662f, 3.6746f, 3.4563f, 3.8161f,
};

struct ArchConfig {
  std::string prefix;
  int hidden = 4096;
  int num_layers = 32;
  int num_heads = 32;
  int head_dim = k_head_dim;
  int mlp_dim = 12288;
  int in_channels = k_latent_channels;
  int out_channels = k_latent_channels;
  int context_in_dim = 4096;
  bool fused_mlp = true;
  linear::Format ckpt_format = linear::Format::bf16;

  bool operator==(const ArchConfig&) const = default;
};

}

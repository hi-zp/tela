#pragma once

#include "kernels/linear/linear.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace tela::models::flux2 {

inline constexpr int k_default_distilled_steps = 4;
inline constexpr int k_default_base_steps = 28;
inline constexpr float k_default_distilled_cfg = 1.0f;
inline constexpr float k_default_base_cfg = 4.0f;

inline constexpr int k_patch_size = 2;
inline constexpr int k_ae_scale_factor = 8;
inline constexpr int k_spatial_multiple = k_patch_size * k_ae_scale_factor;

inline constexpr int k_min_image_side = 256;
inline constexpr int k_max_image_side = 8192;
inline constexpr std::int64_t k_max_image_pixels = 4096LL * 4096LL;
inline constexpr double k_max_aspect_ratio = 6.0;
inline constexpr int k_max_text_tokens = 512;
inline constexpr std::int32_t k_qwen3_pad_token_id = 151643;
inline constexpr int k_max_refs = 10;
inline constexpr int k_ref_time_step = 10;

inline constexpr int k_head_dim = 128;
inline constexpr int k_time_embed_dim = 256;
inline constexpr float k_norm_eps = 1e-6f;
inline constexpr float k_bn_eps = 1e-4f;
inline constexpr double k_rope_theta = 2000.0;
inline constexpr std::array<int, 4> k_axes_dims_rope = {32, 32, 32, 32};
inline constexpr std::array<int, 3> k_qwen3_tap_layers = {8, 17, 26};
inline constexpr std::size_t k_min_vram_bytes = std::size_t(4) << 30;

struct ArchConfig {
  std::string prefix;
  int hidden = 0;
  int num_layers = 0;
  int num_single_layers = 0;
  int num_heads = 0;
  int head_dim = k_head_dim;
  int mlp_dim = 0;
  int in_channels = 128;
  int out_channels = 128;
  int joint_attention_dim = 0;
  bool is_diffusers = false;
  bool has_guidance = false;
  linear::Format ckpt_format = linear::Format::bf16;

  int total_blocks() const noexcept { return num_layers + num_single_layers; }
  int ae_channels() const noexcept { return in_channels / (k_patch_size * k_patch_size); }
  int expected_text_hidden() const noexcept {
    return joint_attention_dim / static_cast<int>(k_qwen3_tap_layers.size());
  }
  bool operator==(const ArchConfig&) const = default;
};

}

#pragma once

#include "core/safetensors.h"
#include "engine/inpaint.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "models/flux2/config.h"
#include "models/flux2_vae/flux2_vae.h"
#include "models/qwen3vl/qwen3vl.h"

#include <cuda_bf16.h>

#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::models::flux2 {

struct Options {
  std::filesystem::path vae;
  int steps = k_default_distilled_steps;
  bool has_explicit_steps = false;
  float cfg = k_default_distilled_cfg;
  bool has_explicit_cfg = false;
  std::optional<linear::Format> dit_quant;
  text_encoder::WeightPrecision text_precision = text_encoder::WeightPrecision::int8;
  bool has_explicit_text_precision = false;
  std::filesystem::path canvas;
  engine::MaskSpec mask;
  float denoise = 1.f;
  engine::DiffDiffusion diff_diffusion = engine::DiffDiffusion::auto_;
};

std::span<const engine::OptionDef> option_defs() noexcept;
std::optional<ArchConfig> probe_arch(const Safetensors& st);
engine::ModelSpec probe_model_spec(const ArchConfig& arch) noexcept;
std::optional<engine::ModelSpec> probe_model_spec(const Safetensors& st);

Options parse(const engine::Options& base);
void validate(const engine::Options& base);
linear::Format resolve_weight_format(const ArchConfig& arch, const Options& opts);

std::filesystem::path resolve_vae_path(const engine::Options& base, const Options& opts, bool emit_log = true);
std::filesystem::path resolve_text_encoder_path(const engine::Options& base, const Options& opts,
                                                const ArchConfig& arch, bool emit_log = true);
std::filesystem::path resolve_tokenizer_path(const engine::Options& base);

double empirical_mu(int image_seq_len, int num_steps) noexcept;
std::vector<float> flow_match_schedule(int height, int width, int steps);
std::vector<__nv_bfloat16> build_sinusoidal_embeddings(std::span<const float> t_values,
                                                       int embed_dim = k_time_embed_dim);

void check_image_size(std::string_view name, int width, int height);
std::pair<int, int> snap_reference_size(int width, int height);
std::string format_prompt(std::string_view prompt);

std::vector<float> patchify_bn_2x2(std::span<const float> z_chw, const flux2_vae::BnStats& bn, int grid_h, int grid_w,
                                   int ae_ch);
std::vector<float> unpatchify_bn_2x2(std::span<const float> tokens, const flux2_vae::BnStats& bn, int grid_h,
                                     int grid_w, int ae_ch);

}

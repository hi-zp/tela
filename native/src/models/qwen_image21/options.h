#pragma once

#include "core/safetensors.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "kernels/linear/linear.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/qwen_image21/config.h"

#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::models::qwen_image21 {

struct Options {
  int steps = k_default_turbo_steps;
  bool has_explicit_steps = false;
  std::optional<linear::Format> dit_quant;
  text_encoder::WeightPrecision text_precision = text_encoder::WeightPrecision::int8;
  bool has_explicit_text_precision = false;
  std::filesystem::path vae;
};

std::span<const engine::OptionDef> option_defs() noexcept;
std::optional<ArchConfig> probe_arch(const Safetensors& st);
engine::ModelSpec probe_model_spec(const ArchConfig& arch) noexcept;
std::optional<engine::ModelSpec> probe_model_spec(const Safetensors& st);

Options parse(const engine::Options& base);
void validate(const engine::Options& base);
linear::Format resolve_weight_format(const ArchConfig& arch, const Options& opts);

std::filesystem::path resolve_vae_path(const engine::Options& base, const Options& opts, bool emit_log = true);
std::filesystem::path resolve_text_encoder_path(const engine::Options& base, const Options& opts, bool emit_log = true);
std::filesystem::path resolve_tokenizer_path(const engine::Options& base);

double compute_shift_mu(int image_seq_len) noexcept;
std::vector<float> flow_match_schedule(int height, int width, int steps);

void check_image_size(std::string_view name, int width, int height);
std::pair<int, int> snap_reference_size(int width, int height);
std::string format_prompt(std::string_view prompt, int num_refs = 0);

void normalize_latent_chw(std::span<float> z_chw, int h, int w) noexcept;
void denormalize_latent_chw(std::span<float> z_chw, int h, int w) noexcept;

}

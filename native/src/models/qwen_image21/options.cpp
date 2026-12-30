#include "models/qwen_image21/options.h"

#include "core/check.h"
#include "core/parse.h"
#include "models/common/quantize.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::qwen_image21 {
namespace {

namespace fs = std::filesystem;
using parse::ascii_lower;
using parse::fail;
using parse::split_pair;

[[noreturn]] void bad_ckpt(const Safetensors& st, const std::string& msg) {
  throw parse::ValidationError(st.path().string() + ": " + msg, "checkpoint");
}

text_encoder::WeightPrecision parse_qwen_te_precision(std::string_view value) {
  const std::string low = ascii_lower(value);
  if (low == "auto" || low == "int8") return text_encoder::WeightPrecision::int8;
  if (low == "bf16") return text_encoder::WeightPrecision::bf16;
  if (low == "int4" || low == "w4a8") return text_encoder::WeightPrecision::w4a8;
  if (low == "w4a16") return text_encoder::WeightPrecision::int4;
  if (low == "nvfp4") return text_encoder::WeightPrecision::nvfp4;
  if (low == "nvfp4a8") return text_encoder::WeightPrecision::nvfp4a8;
  fail("quant", value, "text must be one of auto int8 int4 w4a8 w4a16 nvfp4 nvfp4a8 bf16");
}

bool has_qwen_tokenizer_files(const fs::path& dir) noexcept {
  std::error_code ec;
  return fs::is_directory(dir, ec) && !ec &&
         (fs::is_regular_file(dir / "tokenizer.json", ec) ||
          (fs::is_regular_file(dir / "vocab.json", ec) && fs::is_regular_file(dir / "merges.txt", ec)));
}

int snap_side(int v, int m) noexcept {
  const int rounded = ((v + m / 2) / m) * m;
  return std::clamp(rounded, k_min_image_side, k_max_image_side);
}

}

std::span<const engine::OptionDef> option_defs() noexcept {
  using engine::HttpPolicy;
  using engine::OptionDef;
  using engine::OptionKind;
  static constexpr OptionDef k_defs[] = {
      {.key = "vae", .kind = OptionKind::model_asset, .http = HttpPolicy::deny, .model_subdir = "vae"},
  };
  return k_defs;
}

std::optional<ArchConfig> probe_arch(const Safetensors& st) {
  static constexpr std::string_view k_req[] = {
      "img_in.weight",
      "txt_in.text_norm.weight",
      "txt_in.in_layer.weight",
      "modulation.1.weight",
      "transformer_blocks.0.attn.to_q.weight",
      "proj_out.weight",
  };
  const auto pfx_opt = quant::detect_safetensors_prefix(st, k_req);
  if (!pfx_opt) return std::nullopt;
  const std::string& pfx = *pfx_opt;

  ArchConfig cfg;
  cfg.prefix = pfx;
  const TensorView& img_in = quant::require_tensor(st, pfx + "img_in.weight", "checkpoint");
  const TensorView& txt_in = quant::require_tensor(st, pfx + "txt_in.in_layer.weight", "checkpoint");
  const TensorView& proj_out = quant::require_tensor(st, pfx + "proj_out.weight", "checkpoint");
  if (img_in.shape.size() != 2 || img_in.shape[0] <= 0 || img_in.shape[1] != k_latent_channels) {
    bad_ckpt(st, "invalid img_in.weight shape");
  }
  cfg.hidden = static_cast<int>(img_in.shape[0]);
  cfg.in_channels = static_cast<int>(img_in.shape[1]);
  if (txt_in.shape.size() != 2 || txt_in.shape[0] != cfg.hidden || txt_in.shape[1] <= 0) {
    bad_ckpt(st, "invalid txt_in.in_layer.weight shape");
  }
  cfg.context_in_dim = static_cast<int>(txt_in.shape[1]);
  if (proj_out.shape.size() != 2 || proj_out.shape[1] != cfg.hidden || proj_out.shape[0] != k_latent_channels) {
    bad_ckpt(st, "invalid proj_out.weight shape");
  }
  cfg.out_channels = static_cast<int>(proj_out.shape[0]);
  if ((cfg.hidden % k_head_dim) != 0) bad_ckpt(st, "Qwen-Image-2.1 hidden must be divisible by 128");
  cfg.head_dim = k_head_dim;
  cfg.num_heads = cfg.hidden / k_head_dim;

  cfg.num_layers = 0;
  while (st.has(pfx + "transformer_blocks." + std::to_string(cfg.num_layers) + ".attn.to_q.weight")) ++cfg.num_layers;
  if (cfg.num_layers <= 0) bad_ckpt(st, "missing transformer_blocks");

  const std::string b0 = pfx + "transformer_blocks.0.img_mlp.";
  if (st.has(b0 + "gate_up.weight")) {
    cfg.fused_mlp = true;
    const TensorView& gu = st.at(b0 + "gate_up.weight");
    const std::int64_t exp_cols = (gu.dtype == Dtype::u8) ? (cfg.hidden / 2) : cfg.hidden;
    if (gu.shape.size() != 2 || gu.shape[1] != exp_cols || (gu.shape[0] % 2) != 0) {
      bad_ckpt(st, "invalid img_mlp.gate_up.weight shape");
    }
    cfg.mlp_dim = static_cast<int>(gu.shape[0] / 2);
  } else if (st.has(b0 + "gate_layer.weight") && st.has(b0 + "proj.weight")) {
    cfg.fused_mlp = false;
    const TensorView& gl = st.at(b0 + "gate_layer.weight");
    const std::int64_t exp_cols = (gl.dtype == Dtype::u8) ? (cfg.hidden / 2) : cfg.hidden;
    if (gl.shape.size() != 2 || gl.shape[1] != exp_cols || gl.shape[0] <= 0) {
      bad_ckpt(st, "invalid img_mlp.gate_layer.weight shape");
    }
    cfg.mlp_dim = static_cast<int>(gl.shape[0]);
  } else {
    bad_ckpt(st, "missing img_mlp.gate_up.weight or img_mlp.gate_layer.weight");
  }

  const TensorView& sample_w = st.at(pfx + "transformer_blocks.0.attn.to_q.weight");
  if (sample_w.dtype == Dtype::i8) cfg.ckpt_format = linear::Format::int8;
  else if (sample_w.dtype == Dtype::u8) cfg.ckpt_format = linear::Format::nvfp4;
  else cfg.ckpt_format = linear::Format::bf16;
  return cfg;
}

engine::ModelSpec probe_model_spec(const ArchConfig& arch) noexcept {
  engine::ModelSpec spec{};
  spec.family = "qwen_image21";
  spec.total_blocks = arch.num_layers;
  spec.spatial_multiple = k_spatial_multiple;
  spec.latent_channels = k_latent_channels;
  spec.default_fps = 0.f;
  spec.supports_video = false;
  spec.supports_audio = false;
  spec.requires_prompt = true;
  spec.is_upscaler = false;
  spec.supports_image = true;
  spec.min_vram_bytes = k_min_vram_bytes;
  return spec;
}

std::optional<engine::ModelSpec> probe_model_spec(const Safetensors& st) {
  const auto arch = probe_arch(st);
  if (!arch) return std::nullopt;
  return probe_model_spec(*arch);
}

Options parse(const engine::Options& base) {
  Options opts{};
  if (base.steps > 0) {
    opts.steps = base.steps;
    opts.has_explicit_steps = true;
  }
  if (base.overrides.weights) opts.dit_quant = *base.overrides.weights;
  if (base.has_explicit_text_quant && !base.text_quant.empty()) {
    opts.text_precision = parse_qwen_te_precision(base.text_quant);
    opts.has_explicit_text_precision = (ascii_lower(base.text_quant) != "auto");
  }
  for (const std::string& raw : base.extra) {
    const parse::OptionPair pair = split_pair(raw);
    if (pair.key == "vae") {
      if (pair.value.empty()) fail("vae", pair.value, "path must not be empty");
      opts.vae = parse::path_from_utf8(pair.value);
    } else {
      fail(pair.key, pair.value, "unsupported qwen_image21 option (allowed: vae)");
    }
  }
  return opts;
}

void validate(const engine::Options& base) {
  const Options opts = parse(base);
  if (opts.steps < 1 || opts.steps > 200) fail("steps", std::to_string(opts.steps), "must be in 1..200");
}

linear::Format resolve_weight_format(const ArchConfig& arch, const Options& opts) {
  if (opts.dit_quant) return *opts.dit_quant;
  return arch.ckpt_format;
}

fs::path resolve_vae_path(const engine::Options& base, const Options& opts, bool emit_log) {
  const auto roots = parse::model_search_roots(base.has_explicit_models ? base.models : fs::path{});
  static constexpr std::string_view k_pref[] = {
      "qwen_image_2.1_vae_bf16.safetensors",
      "qwen_image_2.1_vae.safetensors",
      "qwen_image21_vae.safetensors",
  };
  return quant::resolve_vae_asset(opts.vae, base.checkpoint, roots, "qwen_image21 vae", k_pref, "qwen_image_2.1",
                                  "vae", "vae", emit_log);
}

fs::path resolve_text_encoder_path(const engine::Options& base, const Options& opts, bool emit_log) {
  const auto roots = parse::model_search_roots(base.has_explicit_models ? base.models : fs::path{});
  if (!base.text_encoder.empty()) {
    return parse::resolve_model(base.text_encoder, "text_encoders", roots, "text-encoder", true, emit_log);
  }
  std::vector<parse::ModelRoot> search = quant::vae_search_roots(roots, base.checkpoint);
  static constexpr std::string_view k_folders[] = {"text_encoders", "text_encoder", "."};
  if (opts.has_explicit_text_precision && opts.text_precision == text_encoder::WeightPrecision::w4a8) {
    static constexpr std::string_view k_w4[] = {"qwen3vl_8b_w4a8.safetensors"};
    const fs::path p = quant::find_matching_safetensors(search, k_folders, k_w4, "qwen3vl", "8b", "fp8", "32b");
    if (!p.empty()) return p;
  }
  static constexpr std::string_view k_pref[] = {
      "qwen3vl_8b_int8_convrot.safetensors",
      "qwen3vl_8b_w4a8.safetensors",
      "qwen3vl_8b_bf16.safetensors",
  };
  return quant::find_matching_safetensors(search, k_folders, k_pref, "qwen3vl", "8b", "fp8", "32b");
}

fs::path resolve_tokenizer_path(const engine::Options& base) {
  if (!base.tokenizer.empty() && has_qwen_tokenizer_files(base.tokenizer)) return base.tokenizer;
  if (!base.text_encoder.empty()) {
    const fs::path parent = base.text_encoder.parent_path();
    if (has_qwen_tokenizer_files(parent)) return parent;
    if (has_qwen_tokenizer_files(parent / "tokenizer")) return parent / "tokenizer";
  }
  const fs::path bundled = parse::path_from_utf8(TELA_ASSETS_DIR) / "qwen2-tokenizer";
  if (has_qwen_tokenizer_files(bundled)) return bundled;
  throw parse::ValidationError("qwen_image21: Qwen3VL tokenizer directory not found (pass --tokenizer <dir>)",
                               "tokenizer");
}

double compute_shift_mu(int image_seq_len) noexcept {
  constexpr double k_base_seq = 256.0;
  constexpr double k_max_seq = 8192.0;
  constexpr double k_base_shift = 0.5;
  constexpr double k_max_shift = 0.9;
  const double m = (k_max_shift - k_base_shift) / (k_max_seq - k_base_seq);
  const double b = k_base_shift - m * k_base_seq;
  return static_cast<double>(image_seq_len) * m + b;
}

std::vector<float> flow_match_schedule(int height, int width, int steps) {
  TELA_CHECK(steps >= 1 && height > 0 && width > 0, "qwen_image21::flow_match_schedule: invalid args");
  const int gh = height / k_spatial_multiple;
  const int gw = width / k_spatial_multiple;
  const int seq_len = std::max(1, gh * gw);
  const double mu = compute_shift_mu(seq_len);
  const double exp_mu = std::exp(mu);
  constexpr double k_shift_terminal = 0.02;

  std::vector<double> raw(static_cast<std::size_t>(steps));
  for (int i = 0; i < steps; ++i) {
    const double t = 1.0 - static_cast<double>(i) / static_cast<double>(steps);
    raw[static_cast<std::size_t>(i)] = (t >= 1.0) ? 1.0 : (exp_mu / (exp_mu + (1.0 / t - 1.0)));
  }
  const double last = raw.back();
  const double one_minus = 1.0 - last;
  const double scale = (one_minus > 1e-12) ? ((1.0 - k_shift_terminal) / one_minus) : 1.0;

  std::vector<float> sigmas(static_cast<std::size_t>(steps) + 1u);
  for (int i = 0; i < steps; ++i) {
    const double s = 1.0 - (1.0 - raw[static_cast<std::size_t>(i)]) * scale;
    sigmas[static_cast<std::size_t>(i)] = static_cast<float>(std::clamp(s, 0.0, 1.0));
  }
  sigmas[static_cast<std::size_t>(steps)] = 0.0f;
  return sigmas;
}

void check_image_size(std::string_view name, int width, int height) {
  if (width < k_min_image_side || height < k_min_image_side || width > k_max_image_side || height > k_max_image_side) {
    throw parse::ValidationError(
        std::format("qwen_image21: {} size {}x{} out of bounds [{}..{}]", name, width, height, k_min_image_side,
                    k_max_image_side),
        "size");
  }
  if ((width % k_spatial_multiple) != 0 || (height % k_spatial_multiple) != 0) {
    throw parse::ValidationError(
        std::format("qwen_image21: {} size {}x{} must be divisible by {}", name, width, height, k_spatial_multiple),
        "size");
  }
  if (static_cast<std::int64_t>(width) * height > k_max_image_pixels) {
    throw parse::ValidationError(std::format("qwen_image21: {} size {}x{} exceeds max pixel budget", name, width, height),
                                 "size");
  }
  const double ratio = static_cast<double>(std::max(width, height)) / static_cast<double>(std::min(width, height));
  if (ratio > k_max_aspect_ratio) {
    throw parse::ValidationError(
        std::format("qwen_image21: {} aspect ratio {:.2f} exceeds {:.1f}", name, ratio, k_max_aspect_ratio), "size");
  }
}

std::pair<int, int> snap_reference_size(int width, int height) {
  TELA_CHECK(width > 0 && height > 0, "qwen_image21::snap_reference_size: invalid dims");
  double w = static_cast<double>(width);
  double h = static_cast<double>(height);
  const double max_px = 1024.0 * 1024.0;
  if (w * h > max_px) {
    const double s = std::sqrt(max_px / (w * h));
    w *= s;
    h *= s;
  }
  return {snap_side(static_cast<int>(std::lround(w)), k_spatial_multiple),
          snap_side(static_cast<int>(std::lround(h)), k_spatial_multiple)};
}

std::string format_prompt(std::string_view prompt, int num_refs) {
  std::string out;
  out.reserve(prompt.size() + 160 + static_cast<std::size_t>(std::max(num_refs, 0)) * 48u);
  out.append("<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\n");
  for (int i = 0; i < num_refs; ++i) {
    out.append("<image");
    out.append(std::to_string(i + 1));
    out.append("><|vision_start|><|image_pad|><|vision_end|>");
    if (i + 1 < num_refs) out.push_back(' ');
  }
  out.append(prompt);
  out.append("<|im_end|>\n<|im_start|>assistant\n");
  return out;
}

void normalize_latent_chw(std::span<float> z_chw, int h, int w) noexcept {
  const std::size_t plane = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  for (int c = 0; c < k_latent_channels; ++c) {
    const float mean = k_latents_mean[static_cast<std::size_t>(c)];
    const float inv_std = 1.0f / k_latents_std[static_cast<std::size_t>(c)];
    float* p = z_chw.data() + static_cast<std::size_t>(c) * plane;
    for (std::size_t i = 0; i < plane; ++i) p[i] = (p[i] - mean) * inv_std;
  }
}

void denormalize_latent_chw(std::span<float> z_chw, int h, int w) noexcept {
  const std::size_t plane = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  for (int c = 0; c < k_latent_channels; ++c) {
    const float mean = k_latents_mean[static_cast<std::size_t>(c)];
    const float std_v = k_latents_std[static_cast<std::size_t>(c)];
    float* p = z_chw.data() + static_cast<std::size_t>(c) * plane;
    for (std::size_t i = 0; i < plane; ++i) p[i] = p[i] * std_v + mean;
  }
}

}

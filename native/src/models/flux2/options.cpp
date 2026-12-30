#include "models/flux2/options.h"

#include "core/check.h"
#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "models/common/quantize.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::flux2 {
namespace {

namespace fs = std::filesystem;
using parse::ascii_lower;
using parse::fail;
using parse::split_pair;

[[noreturn]] void bad_ckpt(const Safetensors& st, const std::string& msg) {
  throw parse::ValidationError(st.path().string() + ": " + msg, "checkpoint");
}

text_encoder::WeightPrecision parse_text_precision(std::string_view value) {
  const std::string low = ascii_lower(value);
  if (low == "auto" || low == "int8") return text_encoder::WeightPrecision::int8;
  if (low == "bf16") return text_encoder::WeightPrecision::bf16;
  if (low == "int4" || low == "w4a8") return text_encoder::WeightPrecision::w4a8;
  if (low == "w4a16") return text_encoder::WeightPrecision::int4;
  if (low == "nvfp4") return text_encoder::WeightPrecision::nvfp4;
  if (low == "nvfp4a8") return text_encoder::WeightPrecision::nvfp4a8;
  fail("quant", value, "text must be one of auto int8 int4 w4a8 w4a16 nvfp4 nvfp4a8 bf16");
}

bool is_tokenizer_dir(const fs::path& dir) noexcept {
  std::error_code ec;
  return fs::is_directory(dir, ec) && !ec &&
         (fs::is_regular_file(dir / "tokenizer.json", ec) ||
          (fs::is_regular_file(dir / "vocab.json", ec) && fs::is_regular_file(dir / "merges.txt", ec)));
}

int snap_to_multiple(int v, int m) noexcept {
  const int rounded = ((v + m / 2) / m) * m;
  return std::clamp(rounded, k_min_image_side, k_max_image_side);
}

}

std::span<const engine::OptionDef> option_defs() noexcept {
  using engine::HttpPolicy;
  using engine::OptionDef;
  using engine::OptionKind;
  using engine::OptionRole;
  static constexpr OptionDef k_defs[] = {
      {.key = "vae", .kind = OptionKind::model_asset, .http = HttpPolicy::deny, .model_subdir = "vae"},
      {.key = "canvas", .kind = OptionKind::media_input, .http = HttpPolicy::upload_only, .role = OptionRole::edit_canvas},
      {.key = "mask", .kind = OptionKind::media_input, .http = HttpPolicy::upload_only, .role = OptionRole::edit_mask},
      {.key = "denoise", .kind = OptionKind::number, .http = HttpPolicy::allow},
      {.key = "diff-diffusion", .kind = OptionKind::text, .http = HttpPolicy::allow},
  };
  return k_defs;
}

std::optional<ArchConfig> probe_arch(const Safetensors& st) {
  static constexpr std::string_view k_native_req[] = {
      "img_in.weight", "txt_in.weight", "double_stream_modulation_img.lin.weight",
      "double_blocks.0.img_attn.qkv.weight", "single_blocks.0.linear1.weight",
  };
  static constexpr std::string_view k_diff_req[] = {
      "x_embedder.weight", "context_embedder.weight", "double_stream_modulation_img.linear.weight",
      "transformer_blocks.0.attn.to_q.weight", "single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight",
  };

  bool is_diffusers = false;
  std::optional<std::string> pfx_opt = quant::detect_safetensors_prefix(st, k_native_req);
  if (!pfx_opt) {
    pfx_opt = quant::detect_safetensors_prefix(st, k_diff_req);
    if (!pfx_opt) return std::nullopt;
    is_diffusers = true;
  }
  const std::string& pfx = *pfx_opt;

  ArchConfig cfg;
  cfg.prefix = pfx;
  cfg.is_diffusers = is_diffusers;

  const TensorView& img_in = quant::require_tensor(st, pfx + (is_diffusers ? "x_embedder.weight" : "img_in.weight"), "checkpoint");
  const TensorView& txt_in = quant::require_tensor(st, pfx + (is_diffusers ? "context_embedder.weight" : "txt_in.weight"), "checkpoint");
  const TensorView& out_w = quant::require_tensor(st, pfx + (is_diffusers ? "proj_out.weight" : "final_layer.linear.weight"), "checkpoint");

  if (img_in.shape.size() != 2 || img_in.shape[0] <= 0 || img_in.shape[1] <= 0 ||
      (img_in.shape[1] % (k_patch_size * k_patch_size)) != 0) {
    bad_ckpt(st, "invalid img_in/x_embedder.weight shape");
  }
  cfg.hidden = static_cast<int>(img_in.shape[0]);
  cfg.in_channels = static_cast<int>(img_in.shape[1]);

  if (txt_in.shape.size() != 2 || txt_in.shape[0] != cfg.hidden || txt_in.shape[1] <= 0 ||
      (txt_in.shape[1] % static_cast<int>(k_qwen3_tap_layers.size())) != 0) {
    bad_ckpt(st, "invalid txt_in/context_embedder.weight shape");
  }
  cfg.joint_attention_dim = static_cast<int>(txt_in.shape[1]);

  if (out_w.shape.size() != 2 || out_w.shape[1] != cfg.hidden || out_w.shape[0] != cfg.in_channels) {
    bad_ckpt(st, "invalid final_layer.linear/proj_out.weight shape");
  }
  cfg.out_channels = static_cast<int>(out_w.shape[0]);

  if ((cfg.hidden % k_head_dim) != 0) bad_ckpt(st, "FLUX.2 Klein requires hidden divisible by head_dim=128");
  cfg.head_dim = k_head_dim;
  cfg.num_heads = cfg.hidden / k_head_dim;

  const std::string d_stem = is_diffusers ? "transformer_blocks." : "double_blocks.";
  const std::string d_probe = is_diffusers ? ".attn.to_q.weight" : ".img_attn.qkv.weight";
  while (st.has(pfx + d_stem + std::to_string(cfg.num_layers) + d_probe)) ++cfg.num_layers;

  const std::string s_stem = is_diffusers ? "single_transformer_blocks." : "single_blocks.";
  const std::string s_probe = is_diffusers ? ".attn.to_qkv_mlp_proj.weight" : ".linear1.weight";
  while (st.has(pfx + s_stem + std::to_string(cfg.num_single_layers) + s_probe)) ++cfg.num_single_layers;

  if (cfg.num_layers <= 0 || cfg.num_single_layers <= 0) {
    bad_ckpt(st, "missing double_blocks or single_blocks");
  }

  const TensorView& mlp_w = quant::require_tensor(
      st, pfx + d_stem + "0." + (is_diffusers ? "ff.linear_in.weight" : "img_mlp.0.weight"), "checkpoint");
  if (mlp_w.shape.size() != 2 || mlp_w.shape[1] != cfg.hidden || mlp_w.shape[0] <= 0 || (mlp_w.shape[0] % 2) != 0) {
    bad_ckpt(st, "invalid double_blocks.0 SwiGLU input weight shape");
  }
  cfg.mlp_dim = static_cast<int>(mlp_w.shape[0] / 2);

  cfg.has_guidance = st.has(pfx + "guidance_in.in_layer.weight") ||
                     st.has(pfx + "time_guidance_embed.guidance_embedder.linear_1.weight");

  const TensorView& sample_w = st.at(pfx + d_stem + "0" + d_probe);
  if (sample_w.dtype == Dtype::i8) {
    cfg.ckpt_format = linear::Format::int8;
  } else if (sample_w.dtype == Dtype::u8) {
    cfg.ckpt_format = linear::Format::nvfp4;
  } else {
    cfg.ckpt_format = linear::Format::bf16;
  }
  return cfg;
}

engine::ModelSpec probe_model_spec(const ArchConfig& arch) noexcept {
  engine::ModelSpec spec{};
  spec.family = "flux2";
  spec.total_blocks = arch.total_blocks();
  spec.spatial_multiple = k_spatial_multiple;
  spec.latent_channels = arch.ae_channels();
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
    opts.text_precision = parse_text_precision(base.text_quant);
    opts.has_explicit_text_precision = (ascii_lower(base.text_quant) != "auto");
  }
  for (const std::string& raw : base.extra) {
    const parse::OptionPair pair = split_pair(raw);
    const std::string_view key = pair.key;
    const std::string_view value = pair.value;
    if (key == "vae") {
      if (value.empty()) fail("vae", value, "path must not be empty");
      opts.vae = parse::path_from_utf8(value);
    } else if (key == "canvas") {
      parse::set_opt_path(opts.canvas, key, value);
    } else if (key == "mask") {
      opts.mask = engine::inpaint::parse_mask_spec(key, value);
    } else if (key == "denoise") {
      const float d = parse::number<float>(key, value, value);
      if (!(d > 0.f && d <= 1.f)) fail(key, value, "must be in (0, 1]");
      opts.denoise = d;
    } else if (key == "diff-diffusion") {
      opts.diff_diffusion = engine::inpaint::parse_diff_diffusion(key, value);
    } else {
      fail(key, value, "unsupported FLUX.2 option (allowed: vae, canvas, mask, denoise, diff-diffusion)");
    }
  }
  return opts;
}

void validate(const engine::Options& base) {
  const Options opts = parse(base);
  if (opts.steps < 1 || opts.steps > 200) fail("steps", std::to_string(opts.steps), "must be in 1..200");
  if (!opts.mask.path.empty() && opts.canvas.empty()) {
    throw parse::ValidationError("flux2: --mask requires --canvas", "mask");
  }
}

linear::Format resolve_weight_format(const ArchConfig& arch, const Options& opts) {
  if (opts.dit_quant) return *opts.dit_quant;
  return arch.ckpt_format;
}

fs::path resolve_vae_path(const engine::Options& base, const Options& opts, bool emit_log) {
  const auto roots = parse::model_search_roots(base.has_explicit_models ? base.models : fs::path{});
  static constexpr std::string_view k_pref[] = {
      "flux2-vae.safetensors",
      "flux2_vae.safetensors",
      "ae.safetensors",
      "diffusion_pytorch_model.safetensors",
  };
  return quant::resolve_vae_asset(opts.vae, base.checkpoint, roots, "flux2 vae", k_pref, "flux2", "vae", "vae",
                                  emit_log);
}

fs::path resolve_text_encoder_path(const engine::Options& base, const Options& opts, const ArchConfig& arch,
                                   bool emit_log) {
  const auto roots = parse::model_search_roots(base.has_explicit_models ? base.models : fs::path{});
  if (!base.text_encoder.empty())
    return parse::resolve_model(base.text_encoder, "text_encoders", roots, "text-encoder", true, emit_log);
  std::vector<parse::ModelRoot> search = quant::vae_search_roots(roots, base.checkpoint);
  static constexpr std::string_view k_folders[] = {"text_encoders", "text_encoder", "."};
  const bool is_4b = (arch.expected_text_hidden() <= 2560);
  const std::string_view size_tag = is_4b ? "4b" : "8b";
  if (is_4b) {
    static constexpr std::string_view k_pref_4b[] = {
        "qwen3_4b_int8_convrot.safetensors",
        "qwen3_4b.safetensors",
        "qwen3vl_4b_int8_convrot.safetensors",
        "qwen3vl_4b.safetensors",
    };
    return quant::find_matching_safetensors(search, k_folders, k_pref_4b, "qwen3", size_tag, "fp8", "32b");
  }
  if (opts.has_explicit_text_precision && opts.text_precision == text_encoder::WeightPrecision::bf16) {
    static constexpr std::string_view k_pref_8b_bf16[] = {
        "qwen3_8b.safetensors",
        "qwen3vl_8b_bf16.safetensors",
    };
    const fs::path found = quant::find_matching_safetensors(search, k_folders, k_pref_8b_bf16, "qwen3", "8b", "int8", "fp8");
    if (!found.empty()) return found;
  }
  static constexpr std::string_view k_pref_8b[] = {
      "qwen3_8b_int8_convrot.safetensors",
      "qwen3_8b.safetensors",
      "qwen3vl_8b_int8_convrot.safetensors",
      "qwen3vl_8b_bf16.safetensors",
  };
  return quant::find_matching_safetensors(search, k_folders, k_pref_8b, "qwen3", size_tag, "fp8", "32b");
}

fs::path resolve_tokenizer_path(const engine::Options& base) {
  if (!base.tokenizer.empty() && is_tokenizer_dir(base.tokenizer)) return base.tokenizer;
  if (!base.text_encoder.empty()) {
    const fs::path parent = base.text_encoder.parent_path();
    if (is_tokenizer_dir(parent)) return parent;
    if (is_tokenizer_dir(parent / "tokenizer")) return parent / "tokenizer";
  }
  const fs::path bundled = parse::path_from_utf8(TELA_ASSETS_DIR) / "qwen2-tokenizer";
  if (is_tokenizer_dir(bundled)) return bundled;
  throw parse::ValidationError("flux2: Qwen3 tokenizer directory not found (pass --tokenizer <dir>)", "tokenizer");
}

double empirical_mu(int image_seq_len, int num_steps) noexcept {
  constexpr double a1 = 8.73809524e-05;
  constexpr double b1 = 1.89833333;
  constexpr double a2 = 0.00016927;
  constexpr double b2 = 0.45666666;
  if (image_seq_len > 4300) return a2 * static_cast<double>(image_seq_len) + b2;
  const double m_200 = a2 * static_cast<double>(image_seq_len) + b2;
  const double m_10 = a1 * static_cast<double>(image_seq_len) + b1;
  const double a = (m_200 - m_10) / 190.0;
  const double b = m_200 - 200.0 * a;
  return a * static_cast<double>(num_steps) + b;
}

std::vector<float> flow_match_schedule(int height, int width, int steps) {
  TELA_CHECK(steps >= 1 && height > 0 && width > 0, "flux2::flow_match_schedule: invalid args");
  const int grid_h = height / k_spatial_multiple;
  const int grid_w = width / k_spatial_multiple;
  const int seq_len = std::max(1, grid_h * grid_w);
  const double mu = empirical_mu(seq_len, steps);
  const double exp_mu = std::exp(mu);

  std::vector<float> sigmas(static_cast<std::size_t>(steps) + 1u);
  for (int i = 0; i <= steps; ++i) {
    const double t = 1.0 - static_cast<double>(i) / static_cast<double>(steps);
    if (t <= 0.0) {
      sigmas[static_cast<std::size_t>(i)] = 0.0f;
    } else if (t >= 1.0) {
      sigmas[static_cast<std::size_t>(i)] = 1.0f;
    } else {
      sigmas[static_cast<std::size_t>(i)] = static_cast<float>(exp_mu / (exp_mu + (1.0 / t - 1.0)));
    }
  }
  return sigmas;
}

std::vector<__nv_bfloat16> build_sinusoidal_embeddings(std::span<const float> t_values, int embed_dim) {
  TELA_CHECK(embed_dim > 0 && (embed_dim % 2) == 0, "flux2::build_sinusoidal_embeddings: invalid embed_dim");
  const int half = embed_dim / 2;
  std::vector<__nv_bfloat16> out(t_values.size() * static_cast<std::size_t>(embed_dim));
  const double log_max = std::log(10000.0);
  for (std::size_t ti = 0; ti < t_values.size(); ++ti) {
    const double scaled_t = static_cast<double>(t_values[ti]) * 1000.0;
    __nv_bfloat16* row = out.data() + ti * static_cast<std::size_t>(embed_dim);
    for (int i = 0; i < half; ++i) {
      const double freq = std::exp(-log_max * static_cast<double>(i) / static_cast<double>(half));
      const double arg = scaled_t * freq;
      row[i] = __float2bfloat16_rn(static_cast<float>(std::cos(arg)));
      row[half + i] = __float2bfloat16_rn(static_cast<float>(std::sin(arg)));
    }
  }
  return out;
}

void check_image_size(std::string_view name, int width, int height) {
  if (width < k_min_image_side || height < k_min_image_side || width > k_max_image_side || height > k_max_image_side) {
    throw parse::ValidationError(
        std::format("flux2: {} size {}x{} out of bounds [{}..{}]", name, width, height, k_min_image_side, k_max_image_side),
        "size");
  }
  if ((width % k_spatial_multiple) != 0 || (height % k_spatial_multiple) != 0) {
    throw parse::ValidationError(
        std::format("flux2: {} size {}x{} must be divisible by {}", name, width, height, k_spatial_multiple), "size");
  }
  if (static_cast<std::int64_t>(width) * height > k_max_image_pixels) {
    throw parse::ValidationError(std::format("flux2: {} size {}x{} exceeds max pixel budget", name, width, height),
                                 "size");
  }
  const double ratio = static_cast<double>(std::max(width, height)) / static_cast<double>(std::min(width, height));
  if (ratio > k_max_aspect_ratio) {
    throw parse::ValidationError(std::format("flux2: {} aspect ratio {:.2f} exceeds {:.1f}", name, ratio, k_max_aspect_ratio),
                                 "size");
  }
}

std::pair<int, int> snap_reference_size(int width, int height) {
  TELA_CHECK(width > 0 && height > 0, "flux2::snap_reference_size: invalid dims");
  double w = static_cast<double>(width);
  double h = static_cast<double>(height);
  const double max_px = 1024.0 * 1024.0;
  if (w * h > max_px) {
    const double s = std::sqrt(max_px / (w * h));
    w *= s;
    h *= s;
  }
  return {snap_to_multiple(static_cast<int>(std::lround(w)), k_spatial_multiple),
          snap_to_multiple(static_cast<int>(std::lround(h)), k_spatial_multiple)};
}

std::string format_prompt(std::string_view prompt) {
  std::string out;
  out.reserve(prompt.size() + 80);
  out.append("<|im_start|>user\n");
  out.append(prompt);
  out.append("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
  return out;
}

std::vector<float> patchify_bn_2x2(std::span<const float> z_chw, const flux2_vae::BnStats& bn, int grid_h, int grid_w,
                                   int ae_ch) {
  const int lh = grid_h * k_patch_size;
  const int lw = grid_w * k_patch_size;
  const int token_dim = ae_ch * k_patch_size * k_patch_size;
  TELA_CHECK(z_chw.size() == static_cast<std::size_t>(ae_ch) * lh * lw, "flux2::patchify_bn_2x2: size mismatch");
  std::vector<float> out(static_cast<std::size_t>(grid_h) * grid_w * token_dim);
  for (int row = 0; row < grid_h; ++row) {
    for (int col = 0; col < grid_w; ++col) {
      float* dst = out.data() + (static_cast<std::size_t>(row) * grid_w + col) * token_dim;
      for (int c = 0; c < ae_ch; ++c) {
        for (int pi = 0; pi < k_patch_size; ++pi) {
          for (int pj = 0; pj < k_patch_size; ++pj) {
            const int feat = (c * k_patch_size + pi) * k_patch_size + pj;
            const std::size_t src_idx = (static_cast<std::size_t>(c) * lh + (row * k_patch_size + pi)) * lw +
                                        (col * k_patch_size + pj);
            float v = z_chw[src_idx];
            if (bn.valid && feat < 128) v = (v - bn.mean[static_cast<std::size_t>(feat)]) / bn.std[static_cast<std::size_t>(feat)];
            dst[feat] = v;
          }
        }
      }
    }
  }
  return out;
}

std::vector<float> unpatchify_bn_2x2(std::span<const float> tokens, const flux2_vae::BnStats& bn, int grid_h,
                                     int grid_w, int ae_ch) {
  const int lh = grid_h * k_patch_size;
  const int lw = grid_w * k_patch_size;
  const int token_dim = ae_ch * k_patch_size * k_patch_size;
  TELA_CHECK(tokens.size() == static_cast<std::size_t>(grid_h) * grid_w * token_dim,
             "flux2::unpatchify_bn_2x2: size mismatch");
  std::vector<float> out(static_cast<std::size_t>(ae_ch) * lh * lw);
  for (int row = 0; row < grid_h; ++row) {
    for (int col = 0; col < grid_w; ++col) {
      const float* src = tokens.data() + (static_cast<std::size_t>(row) * grid_w + col) * token_dim;
      for (int c = 0; c < ae_ch; ++c) {
        for (int pi = 0; pi < k_patch_size; ++pi) {
          for (int pj = 0; pj < k_patch_size; ++pj) {
            const int feat = (c * k_patch_size + pi) * k_patch_size + pj;
            float v = src[feat];
            if (bn.valid && feat < 128) v = v * bn.std[static_cast<std::size_t>(feat)] + bn.mean[static_cast<std::size_t>(feat)];
            const std::size_t dst_idx = (static_cast<std::size_t>(c) * lh + (row * k_patch_size + pi)) * lw +
                                        (col * k_patch_size + pj);
            out[dst_idx] = v;
          }
        }
      }
    }
  }
  return out;
}

}

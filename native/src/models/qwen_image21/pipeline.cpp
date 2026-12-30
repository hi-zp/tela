#include "models/qwen_image21/pipeline.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/qwen3vl/tokens.h"
#include "models/qwen_image21/config.h"
#include "models/qwen_image21/dit.h"
#include "models/qwen_image21/kernels/ops.h"
#include "models/qwen_image21/options.h"
#include "models/qwen_image21/vae.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace tela::models::qwen_image21 {
namespace {

namespace fs = std::filesystem;

std::vector<std::uint8_t> resize_rgb_bilinear(const std::uint8_t* src, int src_w, int src_h, int dst_w, int dst_h) {
  std::vector<std::uint8_t> out(static_cast<std::size_t>(dst_w) * static_cast<std::size_t>(dst_h) * 3u);
  const float sx = static_cast<float>(src_w) / static_cast<float>(dst_w);
  const float sy = static_cast<float>(src_h) / static_cast<float>(dst_h);
  for (int y = 0; y < dst_h; ++y) {
    const float fy = std::clamp((static_cast<float>(y) + 0.5f) * sy - 0.5f, 0.0f, static_cast<float>(src_h - 1));
    const int y0 = static_cast<int>(std::floor(fy));
    const int y1 = std::min(y0 + 1, src_h - 1);
    const float wy = fy - static_cast<float>(y0);
    for (int x = 0; x < dst_w; ++x) {
      const float fx = std::clamp((static_cast<float>(x) + 0.5f) * sx - 0.5f, 0.0f, static_cast<float>(src_w - 1));
      const int x0 = static_cast<int>(std::floor(fx));
      const int x1 = std::min(x0 + 1, src_w - 1);
      const float wx = fx - static_cast<float>(x0);
      const std::uint8_t* p00 = src + (static_cast<std::size_t>(y0) * src_w + x0) * 3u;
      const std::uint8_t* p01 = src + (static_cast<std::size_t>(y0) * src_w + x1) * 3u;
      const std::uint8_t* p10 = src + (static_cast<std::size_t>(y1) * src_w + x0) * 3u;
      const std::uint8_t* p11 = src + (static_cast<std::size_t>(y1) * src_w + x1) * 3u;
      std::uint8_t* dst = out.data() + (static_cast<std::size_t>(y) * dst_w + x) * 3u;
      for (int c = 0; c < 3; ++c) {
        const float top = static_cast<float>(p00[c]) * (1.0f - wx) + static_cast<float>(p01[c]) * wx;
        const float bot = static_cast<float>(p10[c]) * (1.0f - wx) + static_cast<float>(p11[c]) * wx;
        dst[c] = static_cast<std::uint8_t>(std::clamp(std::lround(top * (1.0f - wy) + bot * wy), 0L, 255L));
      }
    }
  }
  return out;
}

class QwenImage21Pipeline final : public engine::Pipeline {
 public:
  QwenImage21Pipeline() = default;
  ~QwenImage21Pipeline() noexcept override { release_vram_impl(); }

  engine::ModelSpec spec() const override { return probe_model_spec(arch_); }

  engine::RenderMeta meta() const override {
    engine::RenderMeta m;
    m.family = "qwen_image21";
    m.model = ckpt_path_.empty() ? "qwen_image21" : parse::utf8_from_path(ckpt_path_.filename());
    m.quant = (target_format_ == linear::Format::nvfp4)
                  ? "nvfp4"
                  : ((target_format_ == linear::Format::int8) ? "int8" : "bf16");
    return m;
  }

  void set_cancel_flag(const std::atomic<bool>* flag) noexcept override {
    cancel_flag_ = flag;
    dit_.set_cancel_flag(flag);
    vae_.set_cancel_flag(flag);
  }

  std::size_t vram_mapped_bytes() const noexcept override {
    return dit_.vram_mapped_bytes() + vae_.vram_bytes() + (text_enc_ ? text_encoder::vram_bytes(*text_enc_) : 0);
  }

  engine::ResidencyStatus residency_status() const noexcept override {
    engine::ResidencyStatus st{};
    st.has_aux_stages = true;
    st.aux_resident = (text_enc_ != nullptr);
    st.aux_tier = text_enc_ ? text_encoder::host_tier(*text_enc_) : os::HostTier::none;
    return st;
  }

  void configure(const engine::Options& base, const gpu::Profile& profile, cudaStream_t stream,
                 tela_progress_fn fn, void* ctx) override {
    (void)fn;
    (void)ctx;
    (void)profile;
    validate(base);
    const Options opts = parse(base);
    auto st = std::make_shared<const Safetensors>(base.checkpoint);
    const auto arch = probe_arch(*st);
    if (!arch) {
      throw parse::ValidationError(parse::utf8_from_path(base.checkpoint) + ": not a Qwen-Image-2.1 checkpoint",
                                   "checkpoint");
    }

    device_ = base.device;
    ckpt_path_ = base.checkpoint;
    vae_path_ = resolve_vae_path(base, opts);
    te_path_ = resolve_text_encoder_path(base, opts);
    tok_path_ = resolve_tokenizer_path(base);
    spill_dir_ = base.spill_dir;
    arch_ = *arch;
    opts_ = opts;
    target_format_ = resolve_weight_format(arch_, opts_);
    te_precision_ = opts.text_precision;
    vram_budget_bytes_ = base.vram_budget_bytes;

    const auto roots = parse::model_search_roots(base.has_explicit_models ? base.models : fs::path{});
    std::vector<lora::File> resolved_loras = base.loras;
    for (lora::File& lf : resolved_loras) {
      lf.path = parse::resolve_model(lf.path, "loras", roots, "lora", true, true);
    }

    dit_.set_device(device_);
    vae_.set_device(device_);
    dit_.load(std::move(st), arch_, target_format_, resolved_loras, vram_budget_bytes_, base.spill_dir, stream);
    configured_ = true;
  }

  engine::RenderResult render(const tela_inputs& in, cudaStream_t stream, tela_progress_fn fn, void* ctx) override {
    (void)fn;
    (void)ctx;
    TELA_CHECK(configured_, "qwen_image21: pipeline not configured");
    gpu::DeviceGuard dg(device_);

    using Clock = std::chrono::steady_clock;
    auto ms_since = [](Clock::time_point t0) {
      return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };

    const int width = in.width > 0 ? in.width : 1024;
    const int height = in.height > 0 ? in.height : 1024;
    check_image_size("output", width, height);
    const int grid_h = height / k_spatial_multiple;
    const int grid_w = width / k_spatial_multiple;
    const std::size_t latent_elems = static_cast<std::size_t>(k_latent_channels) * grid_h * grid_w;

    const auto t_enc0 = Clock::now();
    if (!text_enc_) {
      text_encoder::OpenOptions te_opts{};
      te_opts.precision = te_precision_;
      te_opts.load_vision = true;
      te_opts.vram_budget_bytes = vram_budget_bytes_;
      te_opts.spill_dir = spill_dir_;
      text_enc_ = text_encoder::open(te_path_, tok_path_, te_opts);
    }

    const int num_refs = (in.sheets && in.sheet_count > 0) ? std::min(in.sheet_count, k_max_refs) : 0;
    const auto& te_cfg = text_encoder::config(*text_enc_);
    const auto& tok = text_encoder::tokenizer(*text_enc_);
    const std::string_view prompt_sv = in.prompt ? std::string_view(in.prompt) : std::string_view{};

    std::vector<std::uint8_t> keep_mask;
    std::vector<std::pair<int, int>> vision_spans;
    std::vector<std::vector<std::uint8_t>> vis_resized;
    std::vector<text_encoder::Picture> vis_pics;
    std::vector<std::pair<int, int>> ref_grids;
    std::vector<std::vector<__nv_bfloat16>> ref_tokens;
    std::vector<int> image_slots;
    std::vector<__nv_bfloat16> full_hidden;
    std::vector<std::int32_t> token_ids;

    if (num_refs > 0 && te_cfg.has_vision()) {
      text_encoder::Tokens toks{};
      std::vector<std::pair<int, int>> spans;
      text_encoder::append_text(
          toks, tok, "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\n");
      int valid_idx = 0;
      const int vis_factor = te_cfg.patch_size * te_cfg.spatial_merge;
      constexpr double k_vis_max_px = 384.0 * 384.0;
      for (int i = 0; i < num_refs; ++i) {
        const tela_picture& p = in.sheets[i];
        if (!p.rgb || p.width <= 0 || p.height <= 0) continue;
        if (valid_idx > 0) text_encoder::append_text(toks, tok, " ");
        text_encoder::append_text(toks, tok, "<image" + std::to_string(valid_idx + 1) + ">");
        double vw = static_cast<double>(p.width);
        double vh = static_cast<double>(p.height);
        if (vw * vh > k_vis_max_px) {
          const double s = std::sqrt(k_vis_max_px / (vw * vh));
          vw *= s;
          vh *= s;
        }
        const int vis_w = std::max(vis_factor, static_cast<int>(std::lround(vw / vis_factor)) * vis_factor);
        const int vis_h = std::max(vis_factor, static_cast<int>(std::lround(vh / vis_factor)) * vis_factor);
        vis_resized.push_back(resize_rgb_bilinear(p.rgb, p.width, p.height, vis_w, vis_h));
        vis_pics.push_back(text_encoder::Picture{vis_resized.back().data(), vis_h, vis_w, {}, valid_idx + 1});
        text_encoder::append_vision(toks, tok, vis_h, vis_w, te_cfg.patch_size, te_cfg.spatial_merge, spans);
        ++valid_idx;
      }
      text_encoder::append_text(toks, tok, prompt_sv);
      text_encoder::append_text(toks, tok, "<|im_end|>\n<|im_start|>assistant\n");
      text_encoder::fill_positions(toks, spans, 0, 0.0f, te_cfg.spatial_merge);

      vision_spans.reserve(spans.size());
      for (const auto& [st_idx, cnt] : spans) vision_spans.emplace_back(st_idx, st_idx + cnt);

      text_encoder::TokenBatch tb{};
      tb.ids = toks.ids;
      tb.positions = toks.positions;
      tb.pictures = vis_pics;
      tb.grids = toks.grids;
      tb.vision_spans = vision_spans;
      tb.apply_final_norm = false;
      full_hidden = text_encoder::encode(*text_enc_, tb, stream);
      text_encoder::release_scratch(*text_enc_);
      token_ids = std::move(toks.ids);
    } else {
      const std::string formatted = format_prompt(prompt_sv, 0);
      token_ids = tok.encode(formatted);
      TELA_CHECK(!token_ids.empty(), "qwen_image21: empty prompt tokens");
      const int last_layer = te_cfg.layers - 1;
      const std::array<int, 1> tap = {last_layer};
      text_encoder::TapBatch tap_batch{};
      tap_batch.ids = token_ids;
      tap_batch.tap_layers = tap;
      tap_batch.apply_final_norm_on_last = false;
      full_hidden = text_encoder::encode_taps(*text_enc_, tap_batch, stream);
      text_encoder::release_scratch(*text_enc_);
    }

    int drop_prefix = 0;
    int im_starts = 0;
    for (int i = 0; i < static_cast<int>(token_ids.size()); ++i) {
      if (token_ids[static_cast<std::size_t>(i)] == 151644) {
        ++im_starts;
        if (im_starts == 2) {
          drop_prefix = i;
          break;
        }
      }
    }

    keep_mask.assign(token_ids.size(), 1);
    for (int i = 0; i < drop_prefix; ++i) keep_mask[static_cast<std::size_t>(i)] = 0;
    for (const auto& [begin, end] : vision_spans) {
      for (int i = begin; i < end; ++i) keep_mask[static_cast<std::size_t>(i)] = 0;
      int slot = 0;
      for (int i = 0; i < begin; ++i) slot += keep_mask[static_cast<std::size_t>(i)];
      image_slots.push_back(slot);
    }

    const int te_hidden = te_cfg.hidden;
    int l_text = 0;
    for (std::uint8_t k : keep_mask) l_text += k;
    TELA_CHECK(l_text > 0, "qwen_image21: empty kept text tokens");
    std::vector<__nv_bfloat16> text_features(static_cast<std::size_t>(l_text) * te_hidden);
    int dst_row = 0;
    for (int i = 0; i < static_cast<int>(token_ids.size()); ++i) {
      if (!keep_mask[static_cast<std::size_t>(i)]) continue;
      std::memcpy(text_features.data() + static_cast<std::size_t>(dst_row++) * te_hidden,
                  full_hidden.data() + static_cast<std::size_t>(i) * te_hidden,
                  static_cast<std::size_t>(te_hidden) * sizeof(__nv_bfloat16));
    }

    if (num_refs > 0) {
      const Safetensors vae_st(vae_path_);
      vae_.load_encoder(vae_st, stream);
      for (int i = 0; i < num_refs; ++i) {
        const tela_picture& p = in.sheets[i];
        if (!p.rgb || p.width <= 0 || p.height <= 0) continue;
        const auto [rw, rh] = snap_reference_size(p.width, p.height);
        std::vector<std::uint8_t> resized;
        const std::uint8_t* src_rgb = p.rgb;
        if (p.width != rw || p.height != rh) {
          resized = resize_rgb_bilinear(p.rgb, p.width, p.height, rw, rh);
          src_rgb = resized.data();
        }
        std::vector<float> z_ref = vae_.encode(src_rgb, rh, rw, stream);
        const int rgh = rh / k_spatial_multiple;
        const int rgw = rw / k_spatial_multiple;
        normalize_latent_chw(z_ref, rgh, rgw);
        const int hw = rgh * rgw;
        std::vector<__nv_bfloat16> toks(static_cast<std::size_t>(hw) * k_latent_channels);
        for (int pos = 0; pos < hw; ++pos) {
          for (int c = 0; c < k_latent_channels; ++c) {
            toks[static_cast<std::size_t>(pos) * k_latent_channels + c] =
                __float2bfloat16_rn(z_ref[static_cast<std::size_t>(c) * hw + pos]);
          }
        }
        ref_grids.emplace_back(rgh, rgw);
        ref_tokens.push_back(std::move(toks));
        if (vision_spans.empty()) image_slots.push_back(l_text);
      }
      vae_.release_encoder();
    }
    const double encode_ms = ms_since(t_enc0);

    CondSpec cond{};
    cond.text_features_host = text_features.data();
    cond.l_text = l_text;
    cond.image_slots = image_slots;
    cond.ref_tokens_host = ref_tokens;
    cond.ref_grids = ref_grids;
    cond.grid_h = grid_h;
    cond.grid_w = grid_w;
    dit_.prepare(cond, stream);

    const std::vector<float> sigmas = flow_match_schedule(height, width, opts_.steps);
    Arena z_buf;
    Arena v_buf;
    z_buf.resize(latent_elems * sizeof(float));
    v_buf.resize(latent_elems * sizeof(__nv_bfloat16));
    float* z_dev = reinterpret_cast<float*>(z_buf.at(0));
    __nv_bfloat16* v_dev = reinterpret_cast<__nv_bfloat16*>(v_buf.at(0));

    const auto t_samp0 = Clock::now();
    kernels::fill_normal_philox(z_dev, latent_elems, in.seed, stream);
    for (int step = 0; step < opts_.steps; ++step) {
      const float t_cur = sigmas[static_cast<std::size_t>(step)];
      const float t_next = sigmas[static_cast<std::size_t>(step) + 1u];
      dit_.evaluate(z_dev, t_cur, v_dev, stream);
      kernels::euler_step_f32(z_dev, v_dev, t_next - t_cur, latent_elems, stream);
    }

    std::vector<float> z_host(latent_elems);
    CUDA_CHECK(cudaMemcpyAsync(z_host.data(), z_dev, latent_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
    const double sample_ms = ms_since(t_samp0);

    const auto t_dec0 = Clock::now();
    denormalize_latent_chw(z_host, grid_h, grid_w);
    const Safetensors vae_st(vae_path_);
    vae_.load_decoder(vae_st, stream);
    engine::RenderResult res{};
    res.frames = vae_.decode(z_host.data(), grid_h, grid_w, stream);
    res.frame_count = 1;
    res.width = width;
    res.height = height;
    res.encode_ms = encode_ms;
    res.sample_ms = sample_ms;
    res.decode_ms = ms_since(t_dec0);
    return res;
  }

  void free_vram(cudaStream_t stream) override {
    dit_.free_vram(stream);
    vae_.release_vram();
    if (text_enc_) text_encoder::release_vram(*text_enc_);
  }

  void release_vram(cudaStream_t stream) noexcept override {
    (void)stream;
    release_vram_impl();
  }

 private:
  void release_vram_impl() noexcept {
    gpu::NothrowDeviceGuard dg(device_);
    dit_.release_vram();
    vae_.release_vram();
    text_enc_.reset();
  }

  int device_ = 0;
  const std::atomic<bool>* cancel_flag_ = nullptr;
  bool configured_ = false;
  fs::path ckpt_path_;
  fs::path vae_path_;
  fs::path te_path_;
  fs::path tok_path_;
  fs::path spill_dir_;
  ArchConfig arch_{};
  Options opts_{};
  linear::Format target_format_ = linear::Format::bf16;
  text_encoder::WeightPrecision te_precision_ = text_encoder::WeightPrecision::int8;
  std::size_t vram_budget_bytes_ = 0;

  QwenImage21Dit dit_;
  AutoEncoder vae_;
  std::unique_ptr<text_encoder::Encoder, text_encoder::Close> text_enc_;
};

std::unique_ptr<engine::Pipeline> create_pipeline() { return std::make_unique<QwenImage21Pipeline>(); }

}

engine::Family family() {
  engine::Family f{};
  f.name = "qwen_image21";
  f.probe = &probe_model_spec;
  f.options = &option_defs;
  f.validate = &validate;
  f.find_default_ckpt = nullptr;
  f.create = &create_pipeline;
  f.quantize = nullptr;
  f.resolve_alias = nullptr;
  return f;
}

}

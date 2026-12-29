#include "models/flux2/pipeline.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "models/flux2/config.h"
#include "models/flux2/dit.h"
#include "models/flux2/kernels/ops.h"
#include "models/flux2/options.h"
#include "models/flux2_vae/flux2_vae.h"
#include "models/qwen3vl/qwen3vl.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <format>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tela::models::flux2 {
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
        const float val = top * (1.0f - wy) + bot * wy;
        dst[c] = static_cast<std::uint8_t>(std::clamp(std::lround(val), 0L, 255L));
      }
    }
  }
  return out;
}

std::vector<__nv_bfloat16> concat_taps_layer_major(const std::vector<__nv_bfloat16>& stacked, int num_taps, int l_text,
                                                   int hidden) {
  std::vector<__nv_bfloat16> out(static_cast<std::size_t>(l_text) * static_cast<std::size_t>(num_taps) *
                                 static_cast<std::size_t>(hidden));
  const std::size_t tap_stride = static_cast<std::size_t>(l_text) * static_cast<std::size_t>(hidden);
  const std::size_t out_row = static_cast<std::size_t>(num_taps) * static_cast<std::size_t>(hidden);
  for (int t = 0; t < num_taps; ++t) {
    const __nv_bfloat16* tap_src = stacked.data() + static_cast<std::size_t>(t) * tap_stride;
    for (int l = 0; l < l_text; ++l) {
      std::memcpy(out.data() + static_cast<std::size_t>(l) * out_row + static_cast<std::size_t>(t) * hidden,
                  tap_src + static_cast<std::size_t>(l) * hidden, static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16));
    }
  }
  return out;
}

class Flux2Pipeline final : public engine::Pipeline {
 public:
  Flux2Pipeline() = default;
  ~Flux2Pipeline() noexcept override { release_vram_impl(); }

  engine::ModelSpec spec() const override { return probe_model_spec(arch_); }

  engine::RenderMeta meta() const override {
    engine::RenderMeta m;
    m.family = "flux2";
    m.model = ckpt_path_.empty() ? "flux2" : parse::utf8_from_path(ckpt_path_.filename());
    m.quant = (target_format_ == linear::Format::int8) ? "int8" : "bf16";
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
      throw parse::ValidationError(parse::utf8_from_path(base.checkpoint) + ": not a FLUX.2 Klein checkpoint",
                                   "checkpoint");
    }

    device_ = base.device;
    gpu_name_ = gpu::device_name(device_);
    ckpt_path_ = base.checkpoint;
    vae_path_ = resolve_vae_path(base, opts);
    te_path_ = resolve_text_encoder_path(base, opts, *arch);
    tok_path_ = resolve_tokenizer_path(base);
    spill_dir_ = base.spill_dir;
    arch_ = *arch;
    opts_ = opts;
    target_format_ = resolve_weight_format(arch_, opts_);
    te_precision_ = opts.text_precision;
    vram_budget_bytes_ = base.vram_budget_bytes;

    const Safetensors vae_st(vae_path_);
    bn_ = flux2_vae::load_bn_stats(vae_st, k_bn_eps);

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
    TELA_CHECK(configured_, "flux2: pipeline not configured");
    gpu::DeviceGuard dg(device_);

    const int width = in.width > 0 ? in.width : 1024;
    const int height = in.height > 0 ? in.height : 1024;
    check_image_size("output", width, height);
    const int grid_h = height / k_spatial_multiple;
    const int grid_w = width / k_spatial_multiple;
    const int ae_ch = arch_.ae_channels();
    const std::size_t latent_elems = static_cast<std::size_t>(grid_h) * grid_w * arch_.in_channels;

    using Clock = std::chrono::steady_clock;
    auto ms_since = [](Clock::time_point t0) {
      return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };
    const auto t_enc0 = Clock::now();
    if (!text_enc_) {
      text_encoder::OpenOptions te_opts{};
      te_opts.precision = te_precision_;
      te_opts.load_vision = false;
      te_opts.vram_budget_bytes = vram_budget_bytes_;
      te_opts.spill_dir = spill_dir_;
      te_opts.rope_theta_override = 1e6f;
      text_enc_ = text_encoder::open(te_path_, tok_path_, te_opts);
    }
    const std::string formatted = format_prompt(in.prompt ? in.prompt : "");
    std::vector<std::int32_t> token_ids = text_encoder::tokenizer(*text_enc_).encode(formatted);
    if (token_ids.empty() || static_cast<int>(token_ids.size()) > k_max_text_tokens) {
      throw parse::ValidationError(
          std::format("flux2: prompt token count {} outside [1..{}]", token_ids.size(), k_max_text_tokens), "prompt");
    }
    if (static_cast<int>(token_ids.size()) < k_max_text_tokens) {
      token_ids.resize(static_cast<std::size_t>(k_max_text_tokens), k_qwen3_pad_token_id);
    }
    const int l_text = static_cast<int>(token_ids.size());
    text_encoder::TapBatch tap_batch{};
    tap_batch.ids = token_ids;
    tap_batch.tap_layers = k_qwen3_tap_layers;
    tap_batch.apply_final_norm_on_last = false;
    const std::vector<__nv_bfloat16> stacked = text_encoder::encode_taps(*text_enc_, tap_batch, stream);
    text_encoder::release_scratch(*text_enc_);
    const int te_hidden = text_encoder::config(*text_enc_).hidden;
    const std::vector<__nv_bfloat16> text_features =
        concat_taps_layer_major(stacked, static_cast<int>(k_qwen3_tap_layers.size()), l_text, te_hidden);
    const double encode_ms = ms_since(t_enc0);

    const std::vector<float> sigmas = flow_match_schedule(height, width, opts_.steps);
    std::vector<std::pair<int, int>> ref_grids;
    std::vector<__nv_bfloat16> ref_tokens_host;
    if (in.sheets && in.sheet_count > 0) {
      const Safetensors vae_st(vae_path_);
      vae_.load_encoder(vae_st, stream);
      for (int i = 0; i < in.sheet_count && i < k_max_refs; ++i) {
        const tela_picture& p = in.sheets[i];
        if (!p.rgb || p.width <= 0 || p.height <= 0) continue;
        const auto [rw, rh] = snap_reference_size(p.width, p.height);
        std::vector<std::uint8_t> resized;
        const std::uint8_t* src_rgb = p.rgb;
        if (p.width != rw || p.height != rh) {
          resized = resize_rgb_bilinear(p.rgb, p.width, p.height, rw, rh);
          src_rgb = resized.data();
        }
        const std::vector<float> z_ref = vae_.encode(src_rgb, rh, rw, vram_budget_bytes_, stream);
        const int rgh = rh / k_spatial_multiple;
        const int rgw = rw / k_spatial_multiple;
        const std::vector<float> packed = patchify_bn_2x2(z_ref, bn_, rgh, rgw, ae_ch);
        ref_grids.emplace_back(rgh, rgw);
        const std::size_t old_sz = ref_tokens_host.size();
        ref_tokens_host.resize(old_sz + packed.size());
        for (std::size_t j = 0; j < packed.size(); ++j) {
          ref_tokens_host[old_sz + j] = __float2bfloat16_rn(packed[j]);
        }
      }
      vae_.release_encoder();
    }

    CondSpec cond{};
    cond.text_features_host = text_features.data();
    cond.l_text = l_text;
    cond.ref_tokens_host = ref_tokens_host.empty() ? nullptr : ref_tokens_host.data();
    cond.l_ref = static_cast<int>(ref_tokens_host.size() / static_cast<std::size_t>(arch_.in_channels));
    cond.ref_grids = ref_grids;
    cond.grid_h = grid_h;
    cond.grid_w = grid_w;
    dit_.prepare(cond, stream);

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
    const std::vector<float> z_chw = unpatchify_bn_2x2(z_host, bn_, grid_h, grid_w, ae_ch);

    const Safetensors vae_st(vae_path_);
    vae_.load_decoder(vae_st, stream);
    engine::RenderResult res{};
    res.frames = vae_.decode(z_chw.data(), grid_h * k_patch_size, grid_w * k_patch_size, vram_budget_bytes_, stream);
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
  std::string gpu_name_;
  ArchConfig arch_{};
  Options opts_{};
  flux2_vae::BnStats bn_{};
  linear::Format target_format_ = linear::Format::bf16;
  text_encoder::WeightPrecision te_precision_ = text_encoder::WeightPrecision::int8;
  std::size_t vram_budget_bytes_ = 0;

  Flux2Dit dit_;
  flux2_vae::AutoEncoder vae_;
  std::unique_ptr<text_encoder::Encoder, text_encoder::Close> text_enc_;
};

std::unique_ptr<engine::Pipeline> create_pipeline() { return std::make_unique<Flux2Pipeline>(); }

}

engine::Family family() {
  engine::Family f{};
  f.name = "flux2";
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

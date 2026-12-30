#include "models/qwen_image21/vae.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/pinned_uploader.h"
#include "kernels/conv/conv3d_bf16.h"
#include "kernels/linear/linear.h"
#include "models/flux2_vae/kernels/ops.h"
#include "models/qwen_image21/config.h"
#include "models/qwen_image21/kernels/ops.h"
#include "nn/ctx.h"
#include "nn/linear.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <string>
#include <vector>

namespace tela::models::qwen_image21 {
namespace {

constexpr std::array<int, 5> k_dim_mult = {1, 2, 4, 8, 8};
constexpr std::array<int, 4> k_temporal_down = {1, 2, 2, 2};
constexpr std::array<int, 4> k_temporal_up = {2, 2, 2, 1};

struct ConvPackJob {
  const TensorView* tv = nullptr;
  __nv_bfloat16* dst_dev = nullptr;
  int c_out = 0;
  int c_in = 0;
  int k = 1;
};

struct SmallCopyJob {
  void* dst_dev = nullptr;
  std::size_t host_off = 0;
  std::size_t bytes = 0;
};

struct VaePacker {
  const Safetensors* st = nullptr;
  Bump bump{};
  bool record = false;
  std::vector<std::byte> small_host;
  std::vector<SmallCopyJob> small_jobs;
  std::vector<ConvPackJob> conv_jobs;

  void append_small(const void* dst_dev, const void* src_data, std::size_t bytes) {
    const std::size_t off = small_host.size();
    small_host.resize(off + bytes);
    std::memcpy(small_host.data() + off, src_data, bytes);
    small_jobs.push_back({const_cast<void*>(dst_dev), off, bytes});
  }

  const float* gamma(const std::string& key, int c) {
    float* dst = bump.alloc<float>(static_cast<std::size_t>(c));
    if (!record) return dst;
    std::vector<float> buf(static_cast<std::size_t>(c));
    read_into(*st, key, buf.data(), buf.size());
    append_small(dst, buf.data(), buf.size() * sizeof(float));
    return dst;
  }

  void conv(const std::string& stem, int c_out, int c_in, int k, VaeConvW& out) {
    out.c_out = c_out;
    out.c_in = c_in;
    out.k = k;
    const std::size_t w_elems = std::size_t(c_out) * c_in * k * k;
    out.w = bump.alloc<__nv_bfloat16>(w_elems);
    out.b = bump.alloc<float>(static_cast<std::size_t>(c_out));
    const bool need_bf16_b = (k == 1) || (c_in == 4) || (c_out == 4);
    out.b_bf16 = need_bf16_b ? bump.alloc<__nv_bfloat16>(static_cast<std::size_t>(c_out)) : nullptr;
    if (!record) return;

    const TensorView& tv = st->at(stem + ".weight");
    TELA_CHECK(tv.dtype == Dtype::f32 || tv.dtype == Dtype::f16 || tv.dtype == Dtype::bf16,
               "qwen_image21_vae: unsupported conv weight dtype");
    conv_jobs.push_back({&tv, const_cast<__nv_bfloat16*>(out.w), c_out, c_in, k});

    std::vector<float> b_buf(static_cast<std::size_t>(c_out), 0.0f);
    if (st->has(stem + ".bias")) read_into(*st, stem + ".bias", b_buf.data(), b_buf.size());
    append_small(out.b, b_buf.data(), b_buf.size() * sizeof(float));
    if (need_bf16_b) {
      std::vector<__nv_bfloat16> b16(static_cast<std::size_t>(c_out));
      for (int i = 0; i < c_out; ++i) b16[static_cast<std::size_t>(i)] = __float2bfloat16_rn(b_buf[static_cast<std::size_t>(i)]);
      append_small(out.b_bf16, b16.data(), b16.size() * sizeof(__nv_bfloat16));
    }
  }

  void resblock(const std::string& p, int c_in, int c_out, VaeResBlockW& out) {
    out.gamma1 = gamma(p + ".residual.0.gamma", c_in);
    conv(p + ".residual.2", c_out, c_in, 3, out.conv1);
    out.gamma2 = gamma(p + ".residual.3.gamma", c_out);
    conv(p + ".residual.6", c_out, c_out, 3, out.conv2);
    out.has_shortcut = (c_in != c_out);
    if (out.has_shortcut) conv(p + ".shortcut", c_out, c_in, 1, out.shortcut);
  }

  void mid_attn(const std::string& p, int c, VaeMidAttnW& out) {
    out.gamma = gamma(p + ".norm.gamma", c);
    conv(p + ".to_qkv", 3 * c, c, 1, out.to_qkv);
    conv(p + ".proj", c, c, 1, out.proj);
  }

  void pack_decoder(int dec_dim, VaeDecoderW& dec) {
    std::array<int, 6> dims = {dec_dim * k_dim_mult[4], dec_dim * k_dim_mult[4], dec_dim * k_dim_mult[3],
                               dec_dim * k_dim_mult[2], dec_dim * k_dim_mult[1], dec_dim * k_dim_mult[0]};
    conv("conv2", k_latent_channels, k_latent_channels, 1, dec.conv2);
    conv("decoder.conv1", dims[0], k_latent_channels, 3, dec.conv1);
    resblock("decoder.middle.0", dims[0], dims[0], dec.mid_block1);
    mid_attn("decoder.middle.1", dims[0], dec.mid_attn);
    resblock("decoder.middle.2", dims[0], dims[0], dec.mid_block2);
    for (int i = 0; i < 5; ++i) {
      VaeUpStageW& stg = dec.up[static_cast<std::size_t>(i)];
      stg.in_c = dims[static_cast<std::size_t>(i)];
      stg.out_c = dims[static_cast<std::size_t>(i + 1)];
      stg.has_upsample = (i < 4);
      stg.factor_t = (i < 4) ? k_temporal_up[static_cast<std::size_t>(i)] : 1;
      const std::string p = "decoder.upsamples." + std::to_string(i) + ".upsamples.";
      int cur = stg.in_c;
      for (int bi = 0; bi < 3; ++bi) {
        resblock(p + std::to_string(bi), cur, stg.out_c, stg.blocks[static_cast<std::size_t>(bi)]);
        cur = stg.out_c;
      }
      if (stg.has_upsample) conv(p + "3.resample.1", stg.out_c, stg.out_c, 3, stg.upsample);
    }
    dec.head_gamma = gamma("decoder.head.0.gamma", dims[5]);
    conv("decoder.head.2", 4, dims[5], 3, dec.head_conv);
  }

  void pack_encoder(int enc_dim, VaeEncoderW& enc) {
    std::array<int, 6> dims = {enc_dim * k_dim_mult[0], enc_dim * k_dim_mult[0], enc_dim * k_dim_mult[1],
                               enc_dim * k_dim_mult[2], enc_dim * k_dim_mult[3], enc_dim * k_dim_mult[4]};
    conv("encoder.conv1", dims[0], 4, 3, enc.conv1);
    for (int i = 0; i < 5; ++i) {
      VaeDownStageW& stg = enc.down[static_cast<std::size_t>(i)];
      stg.in_c = dims[static_cast<std::size_t>(i)];
      stg.out_c = dims[static_cast<std::size_t>(i + 1)];
      stg.has_downsample = (i < 4);
      stg.factor_t = (i < 4) ? k_temporal_down[static_cast<std::size_t>(i)] : 1;
      const std::string p = "encoder.downsamples." + std::to_string(i) + ".downsamples.";
      int cur = stg.in_c;
      for (int bi = 0; bi < 2; ++bi) {
        resblock(p + std::to_string(bi), cur, stg.out_c, stg.blocks[static_cast<std::size_t>(bi)]);
        cur = stg.out_c;
      }
      if (stg.has_downsample) conv(p + "2.resample.1", stg.out_c, stg.out_c, 3, stg.downsample);
    }
    resblock("encoder.middle.0", dims[5], dims[5], enc.mid_block1);
    mid_attn("encoder.middle.1", dims[5], enc.mid_attn);
    resblock("encoder.middle.2", dims[5], dims[5], enc.mid_block2);
    enc.head_gamma = gamma("encoder.head.0.gamma", dims[5]);
    conv("encoder.head.2", 2 * k_latent_channels, dims[5], 3, enc.head_conv);
    conv("conv1", 2 * k_latent_channels, 2 * k_latent_channels, 1, enc.quant_conv);
  }

  void load_flush(const char* tag, cudaStream_t stream) const {
    PinnedUploader up(tag);
    PinnedUploader::DrainGuard drain(up);
    if (!small_jobs.empty()) {
      std::vector<DevCopy> copies;
      copies.reserve(small_jobs.size());
      for (const SmallCopyJob& sj : small_jobs) {
        copies.push_back({sj.dst_dev, ByteSource{small_host.data() + sj.host_off, sj.bytes, nullptr, 0}});
      }
      up.upload_batch(copies, stream);
    }
    std::size_t max_job = 0;
    std::size_t sum_job = 0;
    for (const ConvPackJob& cj : conv_jobs) {
      const std::size_t b = round_up(cj.tv->bytes, std::size_t(256));
      max_job = std::max(max_job, b);
      sum_job += b;
    }
    if (sum_job == 0) return;
    Arena stage;
    const std::size_t stage_bytes = std::min(sum_job, std::max(max_job, std::size_t(64) << 20));
    stage.resize(stage_bytes);
    std::size_t i = 0;
    std::vector<DevCopy> batch_copies;
    std::vector<std::pair<std::size_t, std::size_t>> batch_jobs;
    while (i < conv_jobs.size()) {
      batch_copies.clear();
      batch_jobs.clear();
      std::size_t off = 0;
      while (i < conv_jobs.size()) {
        const std::size_t b = round_up(conv_jobs[i].tv->bytes, std::size_t(256));
        if (!batch_jobs.empty() && off + b > stage_bytes) break;
        batch_copies.push_back({stage.at(off), st->slice(*conv_jobs[i].tv)});
        batch_jobs.push_back({i, off});
        off += b;
        ++i;
      }
      up.upload_batch(batch_copies, stream);
      for (const auto& [jidx, soff] : batch_jobs) {
        const ConvPackJob& cj = conv_jobs[jidx];
        const int dt = (cj.tv->dtype == Dtype::f32) ? 0 : ((cj.tv->dtype == Dtype::f16) ? 1 : 2);
        tela::flux2_vae::kernels::pack_conv_oihw_to_ohwi_bf16(stage.at(soff), dt, cj.dst_dev, cj.c_out, cj.c_in, cj.k,
                                                              stream);
      }
    }
    gpu::sync_setup(stream);
  }
};

void run_1x1(nn::Ctx& c, const VaeConvW& w, const __nv_bfloat16* x, int rows, __nv_bfloat16* out) {
  nn::Linear l{};
  l.format = linear::Format::bf16;
  l.w.codes = const_cast<__nv_bfloat16*>(w.w);
  l.w.bias = w.b_bf16;
  l.w.rows = w.c_out;
  l.w.cols = w.c_in;
  l.forward(c, nn::Tensor<const __nv_bfloat16>{x, rows, w.c_in}, nn::Tensor<__nv_bfloat16>{out, rows, w.c_out});
}

void prepare_vae_scratch(Arena& arena, std::size_t bytes) {
  if (bytes > arena.capacity()) arena.resize(bytes);
}

void run_3x3(nn::Ctx& c, const VaeConvW& w, const __nv_bfloat16* x, int h_in, int w_in, int stride, int pad,
             bool nearest_up_2x, __nv_bfloat16* out, const __nv_bfloat16* residual = nullptr) {
  const int h_out = nearest_up_2x ? (h_in * 2) : ((stride == 2) ? ((h_in + 2 * pad - 3) / 2 + 1) : h_in);
  const int w_out = nearest_up_2x ? (w_in * 2) : ((stride == 2) ? ((w_in + 2 * pad - 3) / 2 + 1) : w_in);
  if (w.c_in == 4 || w.c_out == 4) {
    auto sc = c.scope();
    const int rows = h_out * w_out;
    auto col = c.alloc<__nv_bfloat16>(rows, 9 * w.c_in);
    if (!c.is_measuring()) {
      conv::im2col_2d(x, col.data, h_in, w_in, w.c_in, stride, pad, pad, h_out, w_out, c.stream);
    }
    VaeConvW lin = w;
    lin.c_in = 9 * w.c_in;
    run_1x1(c, lin, col.data, rows, out);
    if (!c.is_measuring() && residual) {
      kernels::vae_add_inplace_bf16(out, residual, std::size_t(rows) * w.c_out, c.stream);
    }
    return;
  }
  if (c.is_measuring()) return;
  conv::Conv3dParams cp{};
  cp.x = x;
  cp.weight = w.w;
  cp.bias = w.b;
  cp.residual = residual;
  cp.out = out;
  cp.frames = 1;
  cp.frames_in = 1;
  cp.h_in = h_in;
  cp.w_in = w_in;
  cp.h_out = h_out;
  cp.w_out = w_out;
  cp.c_in = w.c_in;
  cp.c_out = w.c_out;
  cp.kt = 1;
  cp.stride = stride;
  cp.pad_top = pad;
  cp.pad_left = pad;
  cp.nearest_up_2x = nearest_up_2x;
  cp.pad_t = 0;
  conv::conv3d_bf16(cp, c.stream);
}

void run_resblock(nn::Ctx& c, const VaeResBlockW& blk, const __nv_bfloat16* x, int h, int w, __nv_bfloat16* out) {
  auto sc = c.scope();
  const int pix = h * w;
  auto tmp1 = c.alloc<__nv_bfloat16>(pix, blk.conv1.c_in);
  auto tmp2 = c.alloc<__nv_bfloat16>(pix, blk.conv1.c_out);
  const __nv_bfloat16* skip = x;
  nn::Tensor<__nv_bfloat16> sc_buf{};
  if (blk.has_shortcut) {
    sc_buf = c.alloc<__nv_bfloat16>(pix, blk.conv1.c_out);
    run_1x1(c, blk.shortcut, x, pix, sc_buf.data);
    skip = sc_buf.data;
  }
  if (!c.is_measuring()) {
    kernels::vae_rms_norm_nhwc_bf16(x, blk.gamma1, tmp1.data, pix, blk.conv1.c_in, true, c.stream);
  }
  run_3x3(c, blk.conv1, tmp1.data, h, w, 1, 1, false, tmp2.data);
  if (!c.is_measuring()) {
    kernels::vae_rms_norm_nhwc_bf16(tmp2.data, blk.gamma2, tmp2.data, pix, blk.conv2.c_in, true, c.stream);
  }
  run_3x3(c, blk.conv2, tmp2.data, h, w, 1, 1, false, out, skip);
}

void run_mid_attn(nn::Ctx& c, const VaeMidAttnW& attn, const __nv_bfloat16* x, int h, int w, __nv_bfloat16* out) {
  auto sc = c.scope();
  const int pix = h * w;
  const int ch = attn.proj.c_out;
  auto normed = c.alloc<__nv_bfloat16>(pix, ch);
  auto qkv = c.alloc<__nv_bfloat16>(pix, 3 * ch);
  auto a_out = c.alloc<__nv_bfloat16>(pix, ch);
  if (!c.is_measuring()) kernels::vae_rms_norm_nhwc_bf16(x, attn.gamma, normed.data, pix, ch, false, c.stream);
  run_1x1(c, attn.to_qkv, normed.data, pix, qkv.data);
  if (!c.is_measuring()) kernels::vae_attn_nhwc_bf16(qkv.data, a_out.data, pix, ch, c.stream);
  run_1x1(c, attn.proj, a_out.data, pix, out);
  if (!c.is_measuring()) kernels::vae_add_inplace_bf16(out, x, std::size_t(pix) * ch, c.stream);
}

}

void AutoEncoder::load_decoder(const Safetensors& st, cudaStream_t stream) {
  gpu::DeviceGuard dg(device_);
  if (dec_loaded_) return;
  dec_dim_ = static_cast<int>(st.at("decoder.head.0.gamma").shape[0]);
  VaePacker measure{&st, {}, false, {}, {}, {}};
  VaeDecoderW dummy{};
  measure.pack_decoder(dec_dim_, dummy);
  dec_arena_.resize(measure.bump.bytes());
  VaePacker pack{&st, Bump::over(dec_arena_.at(0), dec_arena_.capacity()), true, {}, {}, {}};
  pack.pack_decoder(dec_dim_, dec_);
  pack.load_flush("qwen_image21_vae_dec", stream);
  dec_loaded_ = true;
}

void AutoEncoder::load_encoder(const Safetensors& st, cudaStream_t stream) {
  gpu::DeviceGuard dg(device_);
  if (enc_loaded_) return;
  enc_dim_ = static_cast<int>(st.at("encoder.conv1.weight").shape[0]);
  VaePacker measure{&st, {}, false, {}, {}, {}};
  VaeEncoderW dummy{};
  measure.pack_encoder(enc_dim_, dummy);
  enc_arena_.resize(measure.bump.bytes());
  VaePacker pack{&st, Bump::over(enc_arena_.at(0), enc_arena_.capacity()), true, {}, {}, {}};
  pack.pack_encoder(enc_dim_, enc_);
  pack.load_flush("qwen_image21_vae_enc", stream);
  enc_loaded_ = true;
}

void AutoEncoder::release_decoder() noexcept {
  gpu::NothrowDeviceGuard dg(device_);
  dec_arena_.release();
  dec_ = {};
  dec_loaded_ = false;
}

void AutoEncoder::release_encoder() noexcept {
  gpu::NothrowDeviceGuard dg(device_);
  enc_arena_.release();
  enc_ = {};
  enc_loaded_ = false;
}

void AutoEncoder::release_vram() noexcept {
  gpu::NothrowDeviceGuard dg(device_);
  release_decoder();
  release_encoder();
  scratch_.release();
}

std::vector<std::uint8_t> AutoEncoder::decode(const float* z_chw, int lat_h, int lat_w, cudaStream_t stream) {
  TELA_CHECK(dec_loaded_ && z_chw && lat_h > 0 && lat_w > 0, "qwen_image21::AutoEncoder::decode: invalid state");
  gpu::DeviceGuard dg(device_);
  const int out_h = lat_h * k_spatial_multiple;
  const int out_w = lat_w * k_spatial_multiple;

  auto run = [&](nn::Ctx& c, const float* z_dev, std::uint8_t* rgb_dev) {
    int h = lat_h;
    int w = lat_w;
    auto z_nhwc = c.alloc<__nv_bfloat16>(h * w, k_latent_channels);
    auto z_post = c.alloc<__nv_bfloat16>(h * w, k_latent_channels);
    if (!c.is_measuring()) kernels::vae_chw_f32_to_nhwc_bf16(z_dev, z_nhwc.data, k_latent_channels, h, w, c.stream);
    run_1x1(c, dec_.conv2, z_nhwc.data, h * w, z_post.data);

    auto cur = c.alloc<__nv_bfloat16>(h * w, dec_.conv1.c_out);
    run_3x3(c, dec_.conv1, z_post.data, h, w, 1, 1, false, cur.data);

    auto mid1 = c.alloc<__nv_bfloat16>(h * w, dec_.conv1.c_out);
    run_resblock(c, dec_.mid_block1, cur.data, h, w, mid1.data);
    auto mid_a = c.alloc<__nv_bfloat16>(h * w, dec_.conv1.c_out);
    run_mid_attn(c, dec_.mid_attn, mid1.data, h, w, mid_a.data);
    run_resblock(c, dec_.mid_block2, mid_a.data, h, w, cur.data);

    for (int i = 0; i < 5; ++i) {
      const VaeUpStageW& stg = dec_.up[static_cast<std::size_t>(i)];
      auto stage_in = cur;
      auto b_cur = c.alloc<__nv_bfloat16>(h * w, stg.out_c);
      run_resblock(c, stg.blocks[0], stage_in.data, h, w, b_cur.data);
      auto b_tmp = c.alloc<__nv_bfloat16>(h * w, stg.out_c);
      run_resblock(c, stg.blocks[1], b_cur.data, h, w, b_tmp.data);
      run_resblock(c, stg.blocks[2], b_tmp.data, h, w, b_cur.data);
      if (stg.has_upsample) {
        auto up_out = c.alloc<__nv_bfloat16>((h * 2) * (w * 2), stg.out_c);
        run_3x3(c, stg.upsample, b_cur.data, h, w, 1, 1, true, up_out.data);
        if (!c.is_measuring()) {
          kernels::vae_dup_up_add_nhwc_bf16(stage_in.data, up_out.data, h, w, stg.in_c, stg.out_c, stg.factor_t,
                                            c.stream);
        }
        h *= 2;
        w *= 2;
        cur = up_out;
      } else {
        cur = b_cur;
      }
    }

    auto head_in = c.alloc<__nv_bfloat16>(h * w, dec_.head_conv.c_in);
    if (!c.is_measuring()) {
      kernels::vae_rms_norm_nhwc_bf16(cur.data, dec_.head_gamma, head_in.data, h * w, dec_.head_conv.c_in, true,
                                      c.stream);
    }
    auto rgba = c.alloc<__nv_bfloat16>(h * w, 4);
    run_3x3(c, dec_.head_conv, head_in.data, h, w, 1, 1, false, rgba.data);
    if (!c.is_measuring()) kernels::vae_rgba_nhwc_bf16_to_rgb_u8(rgba.data, rgb_dev, h * w, c.stream);
  };

  nn::Ctx mc = nn::Ctx::measure();
  const std::size_t z_elems = std::size_t(k_latent_channels) * lat_h * lat_w;
  const std::size_t rgb_bytes = std::size_t(out_h) * out_w * 3u;
  (void)mc.alloc<float>(1, static_cast<int>(z_elems));
  (void)mc.alloc<std::uint8_t>(1, static_cast<int>(rgb_bytes));
  run(mc, nullptr, nullptr);
  prepare_vae_scratch(scratch_, mc.peak_bytes);

  nn::Ctx ec = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream);
  auto z_dev = ec.alloc<float>(1, static_cast<int>(z_elems));
  auto rgb_dev = ec.alloc<std::uint8_t>(1, static_cast<int>(rgb_bytes));
  CUDA_CHECK(cudaMemcpyAsync(z_dev.data, z_chw, z_elems * sizeof(float), cudaMemcpyHostToDevice, stream));
  run(ec, z_dev.data, rgb_dev.data);

  std::vector<std::uint8_t> rgb_host(rgb_bytes);
  CUDA_CHECK(cudaMemcpyAsync(rgb_host.data(), rgb_dev.data, rgb_bytes, cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  return rgb_host;
}

std::vector<float> AutoEncoder::encode(const std::uint8_t* rgb, int height, int width, cudaStream_t stream) {
  TELA_CHECK(enc_loaded_ && rgb && height > 0 && width > 0 && (height % k_spatial_multiple) == 0 &&
                 (width % k_spatial_multiple) == 0,
             "qwen_image21::AutoEncoder::encode: invalid args");
  gpu::DeviceGuard dg(device_);
  const int lat_h = height / k_spatial_multiple;
  const int lat_w = width / k_spatial_multiple;

  auto run = [&](nn::Ctx& c, const std::uint8_t* rgb_dev, float* z_out_dev) {
    int h = height;
    int w = width;
    auto rgba = c.alloc<__nv_bfloat16>(h * w, 4);
    if (!c.is_measuring()) kernels::vae_rgb_u8_to_rgba_nhwc_bf16(rgb_dev, rgba.data, h * w, c.stream);
    auto cur = c.alloc<__nv_bfloat16>(h * w, enc_.conv1.c_out);
    run_3x3(c, enc_.conv1, rgba.data, h, w, 1, 1, false, cur.data);

    for (int i = 0; i < 5; ++i) {
      const VaeDownStageW& stg = enc_.down[static_cast<std::size_t>(i)];
      auto stage_in = cur;
      auto b_cur = c.alloc<__nv_bfloat16>(h * w, stg.out_c);
      run_resblock(c, stg.blocks[0], stage_in.data, h, w, b_cur.data);
      auto b_tmp = c.alloc<__nv_bfloat16>(h * w, stg.out_c);
      run_resblock(c, stg.blocks[1], b_cur.data, h, w, b_tmp.data);
      if (stg.has_downsample) {
        auto padded = c.alloc<__nv_bfloat16>((h + 1) * (w + 1), stg.out_c);
        if (!c.is_measuring()) kernels::vae_zero_pad_br_nhwc_bf16(b_tmp.data, padded.data, h, w, stg.out_c, c.stream);
        auto dn_out = c.alloc<__nv_bfloat16>((h / 2) * (w / 2), stg.out_c);
        run_3x3(c, stg.downsample, padded.data, h + 1, w + 1, 2, 0, false, dn_out.data);
        if (!c.is_measuring()) {
          kernels::vae_avg_down_add_nhwc_bf16(stage_in.data, dn_out.data, h, w, stg.in_c, stg.out_c, stg.factor_t, 2,
                                              c.stream);
        }
        h /= 2;
        w /= 2;
        cur = dn_out;
      } else {
        if (!c.is_measuring()) {
          kernels::vae_avg_down_add_nhwc_bf16(stage_in.data, b_tmp.data, h, w, stg.in_c, stg.out_c, 1, 1, c.stream);
        }
        cur = b_tmp;
      }
    }

    auto mid1 = c.alloc<__nv_bfloat16>(h * w, enc_.mid_block1.conv2.c_out);
    run_resblock(c, enc_.mid_block1, cur.data, h, w, mid1.data);
    auto mid_a = c.alloc<__nv_bfloat16>(h * w, enc_.mid_block1.conv2.c_out);
    run_mid_attn(c, enc_.mid_attn, mid1.data, h, w, mid_a.data);
    run_resblock(c, enc_.mid_block2, mid_a.data, h, w, cur.data);

    auto head_in = c.alloc<__nv_bfloat16>(h * w, enc_.head_conv.c_in);
    if (!c.is_measuring()) {
      kernels::vae_rms_norm_nhwc_bf16(cur.data, enc_.head_gamma, head_in.data, h * w, enc_.head_conv.c_in, true,
                                      c.stream);
    }
    auto moments = c.alloc<__nv_bfloat16>(h * w, 2 * k_latent_channels);
    run_3x3(c, enc_.head_conv, head_in.data, h, w, 1, 1, false, moments.data);
    auto q_out = c.alloc<__nv_bfloat16>(h * w, 2 * k_latent_channels);
    run_1x1(c, enc_.quant_conv, moments.data, h * w, q_out.data);
    if (!c.is_measuring()) {
      kernels::vae_nhwc_bf16_to_chw_f32(q_out.data, z_out_dev, 2 * k_latent_channels, h, w, c.stream);
    }
  };

  nn::Ctx mc = nn::Ctx::measure();
  const std::size_t rgb_bytes = std::size_t(height) * width * 3u;
  const std::size_t z_full_elems = std::size_t(2 * k_latent_channels) * lat_h * lat_w;
  (void)mc.alloc<std::uint8_t>(1, static_cast<int>(rgb_bytes));
  (void)mc.alloc<float>(1, static_cast<int>(z_full_elems));
  run(mc, nullptr, nullptr);
  prepare_vae_scratch(scratch_, mc.peak_bytes);

  nn::Ctx ec = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream);
  auto rgb_dev = ec.alloc<std::uint8_t>(1, static_cast<int>(rgb_bytes));
  auto z_dev = ec.alloc<float>(1, static_cast<int>(z_full_elems));
  CUDA_CHECK(cudaMemcpyAsync(rgb_dev.data, rgb, rgb_bytes, cudaMemcpyHostToDevice, stream));
  run(ec, rgb_dev.data, z_dev.data);

  const std::size_t mu_elems = std::size_t(k_latent_channels) * lat_h * lat_w;
  std::vector<float> mu_host(mu_elems);
  CUDA_CHECK(cudaMemcpyAsync(mu_host.data(), z_dev.data, mu_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  return mu_host;
}

}

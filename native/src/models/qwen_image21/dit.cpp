#include "models/qwen_image21/dit.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "models/qwen_image21/kernels/ops.h"
#include "nn/ctx.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace tela::models::qwen_image21 {
namespace {

void fill_token_rope_3d(float* cos_row, float* sin_row, const std::array<double, 3>& pos) noexcept {
  int out_off = 0;
  for (int axis = 0; axis < 3; ++axis) {
    const int dim = k_axes_dims_rope[static_cast<std::size_t>(axis)];
    const int half = dim / 2;
    const double p = pos[static_cast<std::size_t>(axis)];
    for (int i = 0; i < half; ++i) {
      const double freq = 1.0 / std::pow(k_rope_theta, static_cast<double>(2 * i) / static_cast<double>(dim));
      const double theta = p * freq;
      cos_row[out_off + i] = static_cast<float>(std::cos(theta));
      sin_row[out_off + i] = static_cast<float>(std::sin(theta));
    }
    out_off += half;
  }
}

}

Rope3DTable build_3d_rope_table(int l_text, std::span<const int> image_slots,
                                std::span<const std::pair<int, int>> ref_grids, int grid_h, int grid_w) {
  TELA_CHECK(l_text >= 0 && grid_h > 0 && grid_w > 0, "qwen_image21::build_3d_rope_table: invalid dims");
  const int n_refs = static_cast<int>(ref_grids.size());
  std::vector<int> bounds;
  bounds.reserve(static_cast<std::size_t>(n_refs) + 2u);
  bounds.push_back(0);
  for (int i = 0; i < n_refs; ++i) {
    const int slot = (i < static_cast<int>(image_slots.size())) ? std::clamp(image_slots[static_cast<std::size_t>(i)], 0, l_text)
                                                                : l_text;
    bounds.push_back(slot);
  }
  bounds.push_back(l_text);

  std::vector<std::pair<int, int>> imgs;
  imgs.reserve(static_cast<std::size_t>(n_refs) + 1u);
  for (const auto& rg : ref_grids) imgs.push_back(rg);
  imgs.emplace_back(grid_h, grid_w);

  int total_tokens = l_text + grid_h * grid_w;
  for (const auto& [rh, rw] : ref_grids) total_tokens += rh * rw;

  const int half = k_head_dim / 2;
  Rope3DTable tbl{};
  tbl.total_tokens = total_tokens;
  tbl.prefix_tokens = total_tokens - grid_h * grid_w;
  tbl.half_dim = half;
  tbl.cos.resize(static_cast<std::size_t>(total_tokens) * half);
  tbl.sin.resize(static_cast<std::size_t>(total_tokens) * half);

  int pos = 0;
  int cursor = 0;
  for (std::size_t idx = 0; idx < imgs.size(); ++idx) {
    const int s = bounds[idx];
    const int e = bounds[idx + 1u];
    const int n = std::max(0, e - s);
    if (n > 0) {
      tbl.segments.push_back(Segment{cursor, n, true});
      for (int i = 0; i < n; ++i) {
        const double p = static_cast<double>(pos + i);
        const std::size_t off = static_cast<std::size_t>(cursor++) * half;
        fill_token_rope_3d(tbl.cos.data() + off, tbl.sin.data() + off, {p, p, p});
      }
      pos += n;
    }
    const auto [ih, iw] = imgs[idx];
    tbl.segments.push_back(Segment{cursor, ih * iw, false});
    const double h_off = -static_cast<double>(ih - ih / 2) + 0.5 * static_cast<double>((ih % 2) - (grid_h % 2));
    const double w_off = -static_cast<double>(iw - iw / 2) + 0.5 * static_cast<double>((iw % 2) - (grid_w % 2));
    for (int y = 0; y < ih; ++y) {
      for (int x = 0; x < iw; ++x) {
        const std::size_t off = static_cast<std::size_t>(cursor++) * half;
        fill_token_rope_3d(tbl.cos.data() + off, tbl.sin.data() + off,
                           {static_cast<double>(pos), static_cast<double>(y) + h_off, static_cast<double>(x) + w_off});
      }
    }
    pos += std::max(ih, iw);
  }
  return tbl;
}

void QwenImage21Dit::release_scratch() noexcept {
  gpu::NothrowDeviceGuard dg(device_);
  cond_arena_.release();
  scratch_.release();
  prefix_k_dev_ = nullptr;
  prefix_v_dev_ = nullptr;
  rope_cos_dev_ = nullptr;
  rope_sin_dev_ = nullptr;
  prepared_prefix_ = 0;
  prepared_grid_h_ = 0;
  prepared_grid_w_ = 0;
}

bool QwenImage21Dit::free_vram(cudaStream_t stream) {
  (void)stream;
  release_scratch();
  return loaded_;
}

void QwenImage21Dit::release_vram() noexcept {
  gpu::NothrowDeviceGuard dg(device_);
  release_scratch();
  weights_arena_.release();
  branch_arena_.release();
  branch_tables_.clear();
  blocks_.clear();
  fixed_ = {};
  st_owner_.reset();
  loaded_ = false;
}

void QwenImage21Dit::prepare(const CondSpec& cond, cudaStream_t stream) {
  TELA_CHECK(loaded_ && cond.l_text > 0 && cond.text_features_host != nullptr,
             "qwen_image21::QwenImage21Dit::prepare: invalid state");
  gpu::DeviceGuard dg(device_);

  const Rope3DTable rope =
      build_3d_rope_table(cond.l_text, cond.image_slots, cond.ref_grids, cond.grid_h, cond.grid_w);
  const int p_len = rope.prefix_tokens;
  const int h = arch_.hidden;
  const int m = arch_.mlp_dim;
  const int heads = arch_.num_heads;
  const std::size_t kv_layer_elems = static_cast<std::size_t>(p_len) * static_cast<std::size_t>(h);
  const std::size_t kv_all_elems = static_cast<std::size_t>(arch_.num_layers) * kv_layer_elems;

  Bump cm{};
  if (p_len > 0) {
    (void)cm.alloc<__nv_bfloat16>(kv_all_elems);
    (void)cm.alloc<__nv_bfloat16>(kv_all_elems);
  }
  (void)cm.alloc<float>(rope.cos.size());
  (void)cm.alloc<float>(rope.sin.size());
  cond_arena_.resize(cm.bytes());

  Bump cb = Bump::over(cond_arena_.at(0), cond_arena_.capacity());
  __nv_bfloat16* pk_dev = (p_len > 0) ? cb.alloc<__nv_bfloat16>(kv_all_elems) : nullptr;
  __nv_bfloat16* pv_dev = (p_len > 0) ? cb.alloc<__nv_bfloat16>(kv_all_elems) : nullptr;
  float* cos_dev = cb.alloc<float>(rope.cos.size());
  float* sin_dev = cb.alloc<float>(rope.sin.size());
  CUDA_CHECK(cudaMemcpyAsync(cos_dev, rope.cos.data(), rope.cos.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(sin_dev, rope.sin.data(), rope.sin.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

  if (p_len > 0) {
    auto run_prefix = [&](nn::Ctx& c, const __nv_bfloat16* raw_txt_dev, const std::vector<__nv_bfloat16*>& raw_refs) {
      auto t0_emb = c.alloc<__nv_bfloat16>(1, k_time_embed_dim);
      if (!c.is_measuring()) kernels::sinusoidal_timestep_bf16(0.0f, t0_emb.data, k_time_embed_dim, c.stream);
      auto t1 = fixed_.time_1(c, t0_emb);
      if (!c.is_measuring()) kernels::silu_bf16(t1.data, t1.data, static_cast<std::size_t>(h), c.stream);
      auto temb = fixed_.time_2(c, t1);
      if (!c.is_measuring()) kernels::silu_bf16(temb.data, temb.data, static_cast<std::size_t>(h), c.stream);
      auto mod0 = fixed_.modulation(c, temb);

      auto txt_norm = c.alloc<__nv_bfloat16>(cond.l_text, arch_.context_in_dim);
      if (!c.is_measuring()) {
        kernels::zero_centered_rmsnorm_bf16(raw_txt_dev, fixed_.txt_norm_w, txt_norm.data, cond.l_text,
                                            arch_.context_in_dim, k_norm_eps, c.stream);
      }
      auto txt_mid = fixed_.txt_in_1(c, txt_norm);
      if (!c.is_measuring()) {
        kernels::gelu_tanh_bf16(txt_mid.data, txt_mid.data, static_cast<std::size_t>(cond.l_text) * h, c.stream);
      }
      auto txt_proj = fixed_.txt_in_2(c, txt_mid);

      auto prefix_h = c.alloc<__nv_bfloat16>(p_len, h);
      const int n_refs = static_cast<int>(cond.ref_grids.size());
      std::vector<int> bounds;
      bounds.push_back(0);
      for (int i = 0; i < n_refs; ++i) {
        const int slot = (i < static_cast<int>(cond.image_slots.size()))
                             ? std::clamp(cond.image_slots[static_cast<std::size_t>(i)], 0, cond.l_text)
                             : cond.l_text;
        bounds.push_back(slot);
      }
      bounds.push_back(cond.l_text);

      int cur = 0;
      for (int r = 0; r <= n_refs; ++r) {
        const int s = bounds[static_cast<std::size_t>(r)];
        const int e = bounds[static_cast<std::size_t>(r + 1)];
        const int n = std::max(0, e - s);
        if (n > 0) {
          if (!c.is_measuring()) {
            CUDA_CHECK(cudaMemcpyAsync(prefix_h.data + std::size_t(cur) * h, txt_proj.data + std::size_t(s) * h,
                                       std::size_t(n) * h * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, c.stream));
          }
          cur += n;
        }
        if (r < n_refs) {
          const int rl = cond.ref_grids[static_cast<std::size_t>(r)].first *
                         cond.ref_grids[static_cast<std::size_t>(r)].second;
          fixed_.img_in.forward(c, nn::Tensor<const __nv_bfloat16>{raw_refs[static_cast<std::size_t>(r)], rl, arch_.in_channels},
                                nn::Tensor<__nv_bfloat16>{prefix_h.data + std::size_t(cur) * h, rl, h});
          cur += rl;
        }
      }

      const std::size_t aws_bytes = attn::workspace_bytes(attn_path_, p_len, heads, p_len);
      auto aws = c.alloc_ws(aws_bytes);
      auto q_buf = c.alloc<__nv_bfloat16>(p_len, h);
      auto k_buf = c.alloc<__nv_bfloat16>(p_len, h);
      auto v_buf = c.alloc<__nv_bfloat16>(p_len, h);
      auto a_out = c.alloc<__nv_bfloat16>(p_len, h);

      for (int li = 0; li < arch_.num_layers; ++li) {
        const BlockW& blk = blocks_[static_cast<std::size_t>(li)];
        {
          auto sc = c.scope();
          auto normed = c.alloc<__nv_bfloat16>(p_len, h);
          if (!c.is_measuring()) {
            kernels::layer_norm_scale_split_bf16(prefix_h.data, mod0.data, mod0.data, normed.data, p_len, p_len, h,
                                                 k_norm_eps, c.stream);
          }
          auto qkv = blk.qkv(c, normed);
          if (!c.is_measuring()) {
            kernels::qk_rmsnorm_rope_3d_bf16(qkv.data, blk.norm_q, blk.norm_k, cos_dev, sin_dev, q_buf.data, k_buf.data,
                                             v_buf.data, p_len, 0, heads, k_head_dim, k_norm_eps, c.stream);
            CUDA_CHECK(cudaMemcpyAsync(pk_dev + std::size_t(li) * kv_layer_elems, k_buf.data,
                                       kv_layer_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, c.stream));
            CUDA_CHECK(cudaMemcpyAsync(pv_dev + std::size_t(li) * kv_layer_elems, v_buf.data,
                                       kv_layer_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, c.stream));
            for (std::size_t si = 0; si + 1u < rope.segments.size(); ++si) {
              const Segment& seg = rope.segments[si];
              if (seg.causal) {
                kernels::causal_attn_segment_bf16(q_buf.data, k_buf.data, v_buf.data,
                                                  a_out.data + std::size_t(seg.start) * h, seg.start, seg.len, heads,
                                                  k_head_dim, c.stream);
              } else {
                attn::Args a{};
                a.q = q_buf.data + std::size_t(seg.start) * h;
                a.k = k_buf.data;
                a.v = v_buf.data;
                a.rows = seg.len;
                a.kv_rows = seg.start + seg.len;
                a.heads = heads;
                a.device = attn_dev_;
                a.path = attn_path_;
                a.workspace = aws.data;
                a.workspace_bytes = aws_bytes;
                a.out = a_out.data + std::size_t(seg.start) * h;
                attn::Plan pl{};
                pl.rows.active_rows = seg.len;
                attn::attend(a, pl, c.stream);
              }
            }
          }
          auto proj = blk.to_out(c, a_out);
          if (!c.is_measuring()) {
            kernels::tanh_gate_residual_split_bf16(prefix_h.data, proj.data, mod0.data + h, mod0.data + h, p_len, p_len,
                                                   h, c.stream);
          }
        }
        {
          auto sc = c.scope();
          auto normed = c.alloc<__nv_bfloat16>(p_len, h);
          if (!c.is_measuring()) {
            kernels::layer_norm_scale_split_bf16(prefix_h.data, mod0.data + 2 * h, mod0.data + 2 * h, normed.data, p_len,
                                                 p_len, h, k_norm_eps, c.stream);
          }
          auto gu = blk.mlp_gate_up(c, normed);
          auto act = c.alloc<__nv_bfloat16>(p_len, m);
          if (!c.is_measuring()) kernels::swiglu_bf16(gu.data, act.data, p_len, m, c.stream);
          auto dn = blk.mlp_out(c, act);
          if (!c.is_measuring()) {
            kernels::tanh_gate_residual_split_bf16(prefix_h.data, dn.data, mod0.data + 3 * h, mod0.data + 3 * h, p_len,
                                                   p_len, h, c.stream);
          }
        }
      }
    };

    Arena io_arena;
    Bump iom{};
    const std::size_t txt_elems = std::size_t(cond.l_text) * arch_.context_in_dim;
    (void)iom.alloc<__nv_bfloat16>(txt_elems);
    for (const auto& rv : cond.ref_tokens_host) (void)iom.alloc<__nv_bfloat16>(rv.size());
    io_arena.resize(iom.bytes());
    Bump iob = Bump::over(io_arena.at(0), io_arena.capacity());
    auto* raw_txt_dev = iob.alloc<__nv_bfloat16>(txt_elems);
    CUDA_CHECK(cudaMemcpyAsync(raw_txt_dev, cond.text_features_host, txt_elems * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice, stream));
    std::vector<__nv_bfloat16*> raw_refs;
    raw_refs.reserve(cond.ref_tokens_host.size());
    for (const auto& rv : cond.ref_tokens_host) {
      auto* rp = iob.alloc<__nv_bfloat16>(rv.size());
      CUDA_CHECK(cudaMemcpyAsync(rp, rv.data(), rv.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
      raw_refs.push_back(rp);
    }

    nn::Ctx pmc = nn::Ctx::measure();
    run_prefix(pmc, nullptr, raw_refs);
    Arena p_ws;
    p_ws.resize(std::max<std::size_t>(pmc.peak_bytes, 256));
    nn::Ctx pec = nn::Ctx::over(p_ws.at(0), p_ws.capacity(), stream);
    run_prefix(pec, raw_txt_dev, raw_refs);
    gpu::sync_setup(stream);
  }

  prefix_k_dev_ = pk_dev;
  prefix_v_dev_ = pv_dev;
  rope_cos_dev_ = cos_dev;
  rope_sin_dev_ = sin_dev;
  prepared_prefix_ = p_len;
  prepared_grid_h_ = cond.grid_h;
  prepared_grid_w_ = cond.grid_w;

  nn::Ctx mc = nn::Ctx::measure();
  run_target_forward(mc, nullptr, 1.0f, nullptr);
  if (mc.peak_bytes > scratch_.capacity()) scratch_.resize(mc.peak_bytes);
}

void QwenImage21Dit::run_target_forward(nn::Ctx& c, const float* z_chw_dev, float timestep,
                                        __nv_bfloat16* v_chw_out_dev) {
  const int h = arch_.hidden;
  const int m = arch_.mlp_dim;
  const int heads = arch_.num_heads;
  const int l_img = prepared_grid_h_ * prepared_grid_w_;
  const int p_len = prepared_prefix_;
  const int kv_tot = p_len + l_img;
  const std::size_t kv_layer_elems = static_cast<std::size_t>(p_len) * static_cast<std::size_t>(h);

  const float t_round = __bfloat162float(__float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(timestep * 1000.0f)) / 1000.0f));
  auto t_in = c.alloc<__nv_bfloat16>(1, k_time_embed_dim);
  if (!c.is_measuring()) kernels::sinusoidal_timestep_bf16(t_round, t_in.data, k_time_embed_dim, c.stream);
  auto t1 = fixed_.time_1(c, t_in);
  if (!c.is_measuring()) kernels::silu_bf16(t1.data, t1.data, static_cast<std::size_t>(h), c.stream);
  auto temb = fixed_.time_2(c, t1);
  auto temb_act = c.alloc<__nv_bfloat16>(1, h);
  if (!c.is_measuring()) kernels::silu_bf16(temb.data, temb_act.data, static_cast<std::size_t>(h), c.stream);
  auto mod_t = fixed_.modulation(c, temb_act);
  auto fin_scale = fixed_.norm_out_lin(c, temb_act);

  auto img_h = c.alloc<__nv_bfloat16>(l_img, h);
  {
    auto sc = c.scope();
    auto z_nhwc = c.alloc<__nv_bfloat16>(l_img, arch_.in_channels);
    if (!c.is_measuring()) {
      kernels::vae_chw_f32_to_nhwc_bf16(z_chw_dev, z_nhwc.data, arch_.in_channels, prepared_grid_h_, prepared_grid_w_,
                                        c.stream);
    }
    fixed_.img_in.forward(c, z_nhwc, img_h);
  }

  const std::size_t aws_bytes = attn::workspace_bytes(attn_path_, l_img, heads, kv_tot);
  auto aws = c.alloc_ws(aws_bytes);
  auto q_buf = c.alloc<__nv_bfloat16>(l_img, h);
  auto k_full = c.alloc<__nv_bfloat16>(kv_tot, h);
  auto v_full = c.alloc<__nv_bfloat16>(kv_tot, h);
  auto a_out = c.alloc<__nv_bfloat16>(l_img, h);

  for (int li = 0; li < arch_.num_layers; ++li) {
    const BlockW& blk = blocks_[static_cast<std::size_t>(li)];
    {
      auto sc = c.scope();
      auto normed = c.alloc<__nv_bfloat16>(l_img, h);
      if (!c.is_measuring()) {
        kernels::layer_norm_scale_split_bf16(img_h.data, mod_t.data, mod_t.data, normed.data, l_img, 0, h, k_norm_eps,
                                             c.stream);
      }
      auto qkv = blk.qkv(c, normed);
      if (!c.is_measuring()) {
        if (p_len > 0) {
          CUDA_CHECK(cudaMemcpyAsync(k_full.data, prefix_k_dev_ + std::size_t(li) * kv_layer_elems,
                                     kv_layer_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, c.stream));
          CUDA_CHECK(cudaMemcpyAsync(v_full.data, prefix_v_dev_ + std::size_t(li) * kv_layer_elems,
                                     kv_layer_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, c.stream));
        }
        kernels::qk_rmsnorm_rope_3d_bf16(qkv.data, blk.norm_q, blk.norm_k, rope_cos_dev_, rope_sin_dev_, q_buf.data,
                                         k_full.data + std::size_t(p_len) * h, v_full.data + std::size_t(p_len) * h,
                                         l_img, p_len, heads, k_head_dim, k_norm_eps, c.stream);
        attn::Args a{};
        a.q = q_buf.data;
        a.k = k_full.data;
        a.v = v_full.data;
        a.rows = l_img;
        a.kv_rows = kv_tot;
        a.heads = heads;
        a.device = attn_dev_;
        a.path = attn_path_;
        a.workspace = aws.data;
        a.workspace_bytes = aws_bytes;
        a.out = a_out.data;
        attn::Plan pl{};
        pl.rows.active_rows = l_img;
        attn::attend(a, pl, c.stream);
      }
      auto proj = blk.to_out(c, a_out);
      if (!c.is_measuring()) {
        kernels::tanh_gate_residual_split_bf16(img_h.data, proj.data, mod_t.data + h, mod_t.data + h, l_img, 0, h,
                                               c.stream);
      }
    }
    {
      auto sc = c.scope();
      auto normed = c.alloc<__nv_bfloat16>(l_img, h);
      if (!c.is_measuring()) {
        kernels::layer_norm_scale_split_bf16(img_h.data, mod_t.data + 2 * h, mod_t.data + 2 * h, normed.data, l_img, 0,
                                             h, k_norm_eps, c.stream);
      }
      auto gu = blk.mlp_gate_up(c, normed);
      auto act = c.alloc<__nv_bfloat16>(l_img, m);
      if (!c.is_measuring()) kernels::swiglu_bf16(gu.data, act.data, l_img, m, c.stream);
      auto dn = blk.mlp_out(c, act);
      if (!c.is_measuring()) {
        kernels::tanh_gate_residual_split_bf16(img_h.data, dn.data, mod_t.data + 3 * h, mod_t.data + 3 * h, l_img, 0, h,
                                               c.stream);
      }
    }
  }

  auto fin_norm = c.alloc<__nv_bfloat16>(l_img, h);
  if (!c.is_measuring()) {
    kernels::layer_norm_scale_split_bf16(img_h.data, fin_scale.data, fin_scale.data, fin_norm.data, l_img, 0, h,
                                         k_norm_eps, c.stream);
  }
  auto v_nhwc = c.alloc<__nv_bfloat16>(l_img, arch_.out_channels);
  fixed_.proj_out.forward(c, fin_norm, v_nhwc);
  if (!c.is_measuring()) {
    auto v_chw_f32 = c.alloc<float>(arch_.out_channels, l_img);
    kernels::vae_nhwc_bf16_to_chw_f32(v_nhwc.data, v_chw_f32.data, arch_.out_channels, prepared_grid_h_,
                                      prepared_grid_w_, c.stream);
    kernels::f32_to_bf16(v_chw_f32.data, v_chw_out_dev, std::size_t(arch_.out_channels) * l_img, c.stream);
  }
}

void QwenImage21Dit::evaluate(const float* z_chw_dev, float timestep, __nv_bfloat16* v_chw_out_dev,
                              cudaStream_t stream) {
  TELA_CHECK(loaded_ && prepared_grid_h_ > 0 && prepared_grid_w_ > 0,
             "qwen_image21::QwenImage21Dit::evaluate: not prepared");
  TELA_CHECK(z_chw_dev && v_chw_out_dev, "qwen_image21::QwenImage21Dit::evaluate: null io pointer");
  gpu::DeviceGuard dg(device_);
  nn::Ctx ec = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream);
  run_target_forward(ec, z_chw_dev, timestep, v_chw_out_dev);
}

}

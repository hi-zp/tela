#include "models/flux2/dit.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "models/flux2/kernels/ops.h"
#include "models/flux2/options.h"
#include "nn/ctx.h"

#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace tela::models::flux2 {
namespace {

void fill_token_rope(float* cos_row, float* sin_row, const std::array<int, 4>& pos) noexcept {
  int out_off = 0;
  for (int axis = 0; axis < 4; ++axis) {
    const int dim = k_axes_dims_rope[static_cast<std::size_t>(axis)];
    const int half = dim / 2;
    const double p = static_cast<double>(pos[static_cast<std::size_t>(axis)]);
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

RopeTable build_4d_rope_table(int l_text, int grid_h, int grid_w,
                              std::span<const std::pair<int, int>> ref_grids) {
  TELA_CHECK(l_text >= 0 && grid_h > 0 && grid_w > 0, "flux2::build_4d_rope_table: invalid dims");
  int l_ref = 0;
  for (const auto& [rh, rw] : ref_grids) {
    TELA_CHECK(rh > 0 && rw > 0, "flux2::build_4d_rope_table: invalid ref grid");
    l_ref += rh * rw;
  }
  const int l_img = grid_h * grid_w;
  const int total = l_text + l_img + l_ref;
  const int half = k_head_dim / 2;

  RopeTable tbl{};
  tbl.total_tokens = total;
  tbl.half_dim = half;
  tbl.cos.resize(static_cast<std::size_t>(total) * half);
  tbl.sin.resize(static_cast<std::size_t>(total) * half);

  int cursor = 0;
  for (int l = 0; l < l_text; ++l) {
    const std::size_t off = static_cast<std::size_t>(cursor++) * half;
    fill_token_rope(tbl.cos.data() + off, tbl.sin.data() + off, {0, 0, 0, l});
  }
  for (int y = 0; y < grid_h; ++y) {
    for (int x = 0; x < grid_w; ++x) {
      const std::size_t off = static_cast<std::size_t>(cursor++) * half;
      fill_token_rope(tbl.cos.data() + off, tbl.sin.data() + off, {0, y, x, 0});
    }
  }
  for (std::size_t r = 0; r < ref_grids.size(); ++r) {
    const int t_coord = k_ref_time_step * static_cast<int>(r + 1u);
    const auto [rh, rw] = ref_grids[r];
    for (int y = 0; y < rh; ++y) {
      for (int x = 0; x < rw; ++x) {
        const std::size_t off = static_cast<std::size_t>(cursor++) * half;
        fill_token_rope(tbl.cos.data() + off, tbl.sin.data() + off, {t_coord, y, x, 0});
      }
    }
  }
  return tbl;
}

Flux2Dit::~Flux2Dit() noexcept { release_vram(); }

void Flux2Dit::release_scratch() noexcept {
  gpu::NothrowDeviceGuard dg(device_);
  cond_arena_.release();
  scratch_.release();
  txt_cond_dev_ = nullptr;
  ref_cond_dev_ = nullptr;
  rope_cos_dev_ = nullptr;
  rope_sin_dev_ = nullptr;
  prepared_l_text_ = 0;
  prepared_l_img_ = 0;
  prepared_l_ref_ = 0;
}

bool Flux2Dit::free_vram(cudaStream_t stream) {
  (void)stream;
  release_scratch();
  return loaded_;
}

void Flux2Dit::release_vram() noexcept {
  gpu::NothrowDeviceGuard dg(device_);
  release_scratch();
  weights_arena_.release();
  branch_arena_.release();
  branch_tables_.clear();
  double_blocks_.clear();
  single_blocks_.clear();
  fixed_ = {};
  st_owner_.reset();
  loaded_ = false;
}

void Flux2Dit::prepare(const CondSpec& cond, cudaStream_t stream) {
  TELA_CHECK(loaded_, "flux2::Flux2Dit::prepare: weights not loaded");
  TELA_CHECK(cond.l_text > 0 && cond.text_features_host != nullptr, "flux2::Flux2Dit::prepare: missing text features");
  TELA_CHECK(cond.l_ref == 0 || cond.ref_tokens_host != nullptr, "flux2::Flux2Dit::prepare: null ref tokens");
  gpu::DeviceGuard dg(device_);

  const RopeTable rope = build_4d_rope_table(cond.l_text, cond.grid_h, cond.grid_w, cond.ref_grids);
  const std::size_t txt_in_elems = static_cast<std::size_t>(cond.l_text) * arch_.joint_attention_dim;
  const std::size_t txt_h_elems = static_cast<std::size_t>(cond.l_text) * arch_.hidden;
  const std::size_t ref_in_elems = static_cast<std::size_t>(cond.l_ref) * arch_.in_channels;
  const std::size_t ref_h_elems = static_cast<std::size_t>(cond.l_ref) * arch_.hidden;

  Bump m{};
  (void)m.alloc<__nv_bfloat16>(txt_h_elems);
  if (cond.l_ref > 0) (void)m.alloc<__nv_bfloat16>(ref_h_elems);
  (void)m.alloc<float>(rope.cos.size());
  (void)m.alloc<float>(rope.sin.size());
  cond_arena_.resize(m.bytes());

  Bump b = Bump::over(cond_arena_.at(0), cond_arena_.capacity());
  __nv_bfloat16* txt_h_dev = b.alloc<__nv_bfloat16>(txt_h_elems);
  __nv_bfloat16* ref_h_dev = (cond.l_ref > 0) ? b.alloc<__nv_bfloat16>(ref_h_elems) : nullptr;
  float* cos_dev = b.alloc<float>(rope.cos.size());
  float* sin_dev = b.alloc<float>(rope.sin.size());

  CUDA_CHECK(cudaMemcpyAsync(cos_dev, rope.cos.data(), rope.cos.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(sin_dev, rope.sin.data(), rope.sin.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

  {
    Arena tmp;
    const std::size_t tmp_bytes = std::max(txt_in_elems, ref_in_elems) * sizeof(__nv_bfloat16);
    tmp.resize(tmp_bytes);
    auto* raw_dev = reinterpret_cast<__nv_bfloat16*>(tmp.at(0));

    CUDA_CHECK(cudaMemcpyAsync(raw_dev, cond.text_features_host, txt_in_elems * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice, stream));
    nn::Ctx mc = nn::Ctx::measure();
    fixed_.txt_in.forward(mc, nn::Tensor<const __nv_bfloat16>{raw_dev, cond.l_text, arch_.joint_attention_dim},
                          nn::Tensor<__nv_bfloat16>{txt_h_dev, cond.l_text, arch_.hidden});
    Arena lin_ws;
    lin_ws.resize(std::max<std::size_t>(mc.peak_bytes, 256));
    nn::Ctx ec = nn::Ctx::over(lin_ws.at(0), lin_ws.capacity(), stream);
    fixed_.txt_in.forward(ec, nn::Tensor<const __nv_bfloat16>{raw_dev, cond.l_text, arch_.joint_attention_dim},
                          nn::Tensor<__nv_bfloat16>{txt_h_dev, cond.l_text, arch_.hidden});

    if (cond.l_ref > 0) {
      CUDA_CHECK(cudaMemcpyAsync(raw_dev, cond.ref_tokens_host, ref_in_elems * sizeof(__nv_bfloat16),
                                 cudaMemcpyHostToDevice, stream));
      nn::Ctx rmc = nn::Ctx::measure();
      fixed_.img_in.forward(rmc, nn::Tensor<const __nv_bfloat16>{raw_dev, cond.l_ref, arch_.in_channels},
                            nn::Tensor<__nv_bfloat16>{ref_h_dev, cond.l_ref, arch_.hidden});
      if (rmc.peak_bytes > lin_ws.capacity()) lin_ws.resize(rmc.peak_bytes);
      nn::Ctx rec = nn::Ctx::over(lin_ws.at(0), lin_ws.capacity(), stream);
      fixed_.img_in.forward(rec, nn::Tensor<const __nv_bfloat16>{raw_dev, cond.l_ref, arch_.in_channels},
                            nn::Tensor<__nv_bfloat16>{ref_h_dev, cond.l_ref, arch_.hidden});
    }
    gpu::sync_setup(stream);
  }

  txt_cond_dev_ = txt_h_dev;
  ref_cond_dev_ = ref_h_dev;
  rope_cos_dev_ = cos_dev;
  rope_sin_dev_ = sin_dev;
  prepared_l_text_ = cond.l_text;
  prepared_l_img_ = cond.grid_h * cond.grid_w;
  prepared_l_ref_ = cond.l_ref;

  nn::Ctx mc = nn::Ctx::measure();
  (void)mc.alloc<__nv_bfloat16>(1, k_time_embed_dim);
  run_forward(mc, nullptr, nullptr, nullptr);
  if (mc.peak_bytes > scratch_.capacity()) scratch_.resize(mc.peak_bytes);
}

void Flux2Dit::run_forward(nn::Ctx& c, const float* z_dev, const __nv_bfloat16* t_emb_dev, __nv_bfloat16* v_out_dev) {
  const int h = arch_.hidden;
  const int m = arch_.mlp_dim;
  const int heads = arch_.num_heads;
  const int l_txt = prepared_l_text_;
  const int l_img = prepared_l_img_;
  const int l_img_all = l_img + prepared_l_ref_;
  const int l_tot = l_txt + l_img_all;

  auto temb_1 = fixed_.time_in_1(c, nn::Tensor<const __nv_bfloat16>{t_emb_dev, 1, k_time_embed_dim});
  if (!c.is_measuring()) kernels::silu_bf16(temb_1.data, temb_1.data, static_cast<std::size_t>(h), c.stream);
  auto temb = fixed_.time_in_2(c, temb_1);
  if (!c.is_measuring()) kernels::silu_bf16(temb.data, temb.data, static_cast<std::size_t>(h), c.stream);

  auto mod_d_img = fixed_.mod_double_img(c, temb);
  auto mod_d_txt = fixed_.mod_double_txt(c, temb);
  auto mod_s = fixed_.mod_single(c, temb);
  auto mod_fin = fixed_.final_mod(c, temb);

  auto x_all = c.alloc<__nv_bfloat16>(l_tot, h);
  __nv_bfloat16* txt_h = x_all.data;
  __nv_bfloat16* img_h = x_all.data + std::size_t(l_txt) * h;

  {
    auto sc = c.scope();
    auto z_bf16 = c.alloc<__nv_bfloat16>(l_img, arch_.in_channels);
    if (!c.is_measuring()) {
      kernels::f32_to_bf16(z_dev, z_bf16.data, static_cast<std::size_t>(l_img) * arch_.in_channels, c.stream);
      CUDA_CHECK(cudaMemcpyAsync(txt_h, txt_cond_dev_, static_cast<std::size_t>(l_txt) * h * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, c.stream));
    }
    fixed_.img_in.forward(c, z_bf16, nn::Tensor<__nv_bfloat16>{img_h, l_img, h});
    if (!c.is_measuring() && prepared_l_ref_ > 0) {
      CUDA_CHECK(cudaMemcpyAsync(img_h + std::size_t(l_img) * h, ref_cond_dev_,
                                 static_cast<std::size_t>(prepared_l_ref_) * h * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, c.stream));
    }
  }

  const std::size_t attn_ws_bytes = attn::workspace_bytes(attn_path_, l_tot, heads);
  auto attn_ws = c.alloc_ws(attn_ws_bytes);
  auto q_buf = c.alloc<__nv_bfloat16>(l_tot, h);
  auto k_buf = c.alloc<__nv_bfloat16>(l_tot, h);
  auto v_buf = c.alloc<__nv_bfloat16>(l_tot, h);
  auto attn_out = c.alloc<__nv_bfloat16>(l_tot, h);

  auto run_attn = [&] {
    if (c.is_measuring()) return;
    attn::Args a{};
    a.q = q_buf.data;
    a.k = k_buf.data;
    a.v = v_buf.data;
    a.rows = l_tot;
    a.heads = heads;
    a.device = attn_dev_;
    a.path = attn_path_;
    a.workspace = attn_ws.data;
    a.workspace_bytes = attn_ws_bytes;
    a.out = attn_out.data;
    attn::Plan p{};
    p.rows.active_rows = l_tot;
    attn::attend(a, p, c.stream);
  };

  for (int i = 0; i < arch_.num_layers; ++i) {
    const DoubleBlockW& blk = double_blocks_[static_cast<std::size_t>(i)];
    {
      auto sc = c.scope();
      auto txt_norm = c.alloc<__nv_bfloat16>(l_txt, h);
      auto img_norm = c.alloc<__nv_bfloat16>(l_img_all, h);
      if (!c.is_measuring()) {
        kernels::layer_norm_modulate_bf16(txt_h, mod_d_txt.data, mod_d_txt.data + h, txt_norm.data, l_txt, h,
                                          k_norm_eps, c.stream);
        kernels::layer_norm_modulate_bf16(img_h, mod_d_img.data, mod_d_img.data + h, img_norm.data, l_img_all, h,
                                          k_norm_eps, c.stream);
      }
      auto txt_qkv = blk.txt_qkv(c, txt_norm);
      auto img_qkv = blk.img_qkv(c, img_norm);
      if (!c.is_measuring()) {
        kernels::qk_rmsnorm_rope_4d_bf16(txt_qkv.data, 3 * h, blk.txt_q_norm, blk.txt_k_norm, rope_cos_dev_,
                                         rope_sin_dev_, q_buf.data, k_buf.data, v_buf.data, l_txt, 0, heads,
                                         k_head_dim, k_norm_eps, c.stream);
        kernels::qk_rmsnorm_rope_4d_bf16(img_qkv.data, 3 * h, blk.img_q_norm, blk.img_k_norm, rope_cos_dev_,
                                         rope_sin_dev_, q_buf.data + std::size_t(l_txt) * h,
                                         k_buf.data + std::size_t(l_txt) * h, v_buf.data + std::size_t(l_txt) * h,
                                         l_img_all, l_txt, heads, k_head_dim, k_norm_eps, c.stream);
      }
      run_attn();
      auto txt_proj = blk.txt_proj(c, nn::Tensor<const __nv_bfloat16>{attn_out.data, l_txt, h});
      auto img_proj = blk.img_proj(c, nn::Tensor<const __nv_bfloat16>{attn_out.data + std::size_t(l_txt) * h, l_img_all, h});
      if (!c.is_measuring()) {
        kernels::gate_residual_add_bf16(txt_h, txt_proj.data, mod_d_txt.data + 2 * h, l_txt, h, c.stream);
        kernels::gate_residual_add_bf16(img_h, img_proj.data, mod_d_img.data + 2 * h, l_img_all, h, c.stream);
      }
    }
    {
      auto sc = c.scope();
      auto txt_norm = c.alloc<__nv_bfloat16>(l_txt, h);
      auto img_norm = c.alloc<__nv_bfloat16>(l_img_all, h);
      if (!c.is_measuring()) {
        kernels::layer_norm_modulate_bf16(txt_h, mod_d_txt.data + 3 * h, mod_d_txt.data + 4 * h, txt_norm.data, l_txt,
                                          h, k_norm_eps, c.stream);
        kernels::layer_norm_modulate_bf16(img_h, mod_d_img.data + 3 * h, mod_d_img.data + 4 * h, img_norm.data,
                                          l_img_all, h, k_norm_eps, c.stream);
      }
      auto txt_up = blk.txt_mlp_in(c, txt_norm);
      auto txt_act = c.alloc<__nv_bfloat16>(l_txt, m);
      if (!c.is_measuring()) kernels::swiglu_strided_bf16(txt_up.data, 2 * m, 0, txt_act.data, m, 0, l_txt, m, c.stream);
      auto txt_dn = blk.txt_mlp_out(c, txt_act);

      auto img_up = blk.img_mlp_in(c, img_norm);
      auto img_act = c.alloc<__nv_bfloat16>(l_img_all, m);
      if (!c.is_measuring()) {
        kernels::swiglu_strided_bf16(img_up.data, 2 * m, 0, img_act.data, m, 0, l_img_all, m, c.stream);
      }
      auto img_dn = blk.img_mlp_out(c, img_act);
      if (!c.is_measuring()) {
        kernels::gate_residual_add_bf16(txt_h, txt_dn.data, mod_d_txt.data + 5 * h, l_txt, h, c.stream);
        kernels::gate_residual_add_bf16(img_h, img_dn.data, mod_d_img.data + 5 * h, l_img_all, h, c.stream);
      }
    }
  }

  for (int i = 0; i < arch_.num_single_layers; ++i) {
    const SingleBlockW& blk = single_blocks_[static_cast<std::size_t>(i)];
    auto sc = c.scope();
    auto x_norm = c.alloc<__nv_bfloat16>(l_tot, h);
    if (!c.is_measuring()) {
      kernels::layer_norm_modulate_bf16(x_all.data, mod_s.data, mod_s.data + h, x_norm.data, l_tot, h, k_norm_eps,
                                        c.stream);
    }
    auto l1 = blk.linear1(c, x_norm);
    const int l1_stride = 3 * h + 2 * m;
    if (!c.is_measuring()) {
      kernels::qk_rmsnorm_rope_4d_bf16(l1.data, l1_stride, blk.q_norm, blk.k_norm, rope_cos_dev_, rope_sin_dev_,
                                       q_buf.data, k_buf.data, v_buf.data, l_tot, 0, heads, k_head_dim, k_norm_eps,
                                       c.stream);
    }
    run_attn();
    auto cat_in = c.alloc<__nv_bfloat16>(l_tot, h + m);
    if (!c.is_measuring()) {
      kernels::copy_2d_bf16(attn_out.data, h, cat_in.data, h + m, l_tot, h, c.stream);
      kernels::swiglu_strided_bf16(l1.data, l1_stride, 3 * h, cat_in.data, h + m, h, l_tot, m, c.stream);
    }
    auto l2 = blk.linear2(c, cat_in);
    if (!c.is_measuring()) {
      kernels::gate_residual_add_bf16(x_all.data, l2.data, mod_s.data + 2 * h, l_tot, h, c.stream);
    }
  }

  auto fin_norm = c.alloc<__nv_bfloat16>(l_img, h);
  if (!c.is_measuring()) {
    kernels::layer_norm_modulate_bf16(img_h, mod_fin.data, mod_fin.data + h, fin_norm.data, l_img, h, k_norm_eps,
                                      c.stream);
  }
  fixed_.final_linear.forward(c, fin_norm, nn::Tensor<__nv_bfloat16>{v_out_dev, l_img, arch_.out_channels});
}

void Flux2Dit::evaluate(const float* z_dev, float timestep, __nv_bfloat16* v_out_dev, cudaStream_t stream) {
  TELA_CHECK(loaded_ && prepared_l_text_ > 0 && prepared_l_img_ > 0, "flux2::Flux2Dit::evaluate: not prepared");
  TELA_CHECK(z_dev && v_out_dev, "flux2::Flux2Dit::evaluate: null io pointer");
  gpu::DeviceGuard dg(device_);

  nn::Ctx ec = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream);
  auto t_dev = ec.alloc<__nv_bfloat16>(1, k_time_embed_dim);
  kernels::sinusoidal_timestep_bf16(timestep, t_dev.data, k_time_embed_dim, stream);
  run_forward(ec, z_dev, t_dev.data, v_out_dev);
}

}

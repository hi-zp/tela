#include "common/bf16_support.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "models/flux2/config.h"
#include "models/flux2/dit.h"
#include "models/flux2/options.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using check::require;
using check::TempDir;
using namespace tela;
using namespace tela::models::flux2;

struct TensorBuf {
  std::string name;
  Dtype dtype;
  std::vector<std::int64_t> shape;
  std::vector<std::byte> bytes;
};

void write_pack(const fs::path& path, const std::vector<TensorBuf>& bufs) {
  std::vector<std::pair<std::string, TensorView>> views;
  views.reserve(bufs.size());
  for (const TensorBuf& b : bufs) {
    views.emplace_back(b.name, TensorView{b.dtype, b.shape, b.bytes.data(), b.bytes.size()});
  }
  write_safetensors(path, views);
}

TensorBuf bf16_val(std::string name, std::vector<std::int64_t> shape, float val, bool signed_alt = true) {
  std::size_t n = 1;
  for (std::int64_t d : shape) n *= static_cast<std::size_t>(d);
  std::vector<std::byte> bytes(n * sizeof(__nv_bfloat16));
  auto* p = reinterpret_cast<__nv_bfloat16*>(bytes.data());
  for (std::size_t i = 0; i < n; ++i) {
    const float sgn = (signed_alt && ((i ^ (i >> 3)) & 1u)) ? -1.0f : 1.0f;
    const float v = val * sgn * (0.7f + 0.08f * static_cast<float>(i % 5));
    p[i] = __float2bfloat16_rn(v);
  }
  return {std::move(name), Dtype::bf16, std::move(shape), std::move(bytes)};
}

std::vector<TensorBuf> make_full_flux2(int n_double, int n_single, int h, int joint_dim, int mlp_dim, bool is_diff) {
  std::vector<TensorBuf> t;
  if (is_diff) {
    t.push_back(bf16_val("x_embedder.weight", {h, 128}, 0.02f));
    t.push_back(bf16_val("context_embedder.weight", {h, joint_dim}, 0.02f));
    t.push_back(bf16_val("time_guidance_embed.timestep_embedder.linear_1.weight", {h, k_time_embed_dim}, 0.02f));
    t.push_back(bf16_val("time_guidance_embed.timestep_embedder.linear_2.weight", {h, h}, 0.02f));
    t.push_back(bf16_val("double_stream_modulation_img.linear.weight", {6 * h, h}, 0.01f));
    t.push_back(bf16_val("double_stream_modulation_txt.linear.weight", {6 * h, h}, 0.01f));
    t.push_back(bf16_val("single_stream_modulation.linear.weight", {3 * h, h}, 0.01f));
    t.push_back(bf16_val("norm_out.linear.weight", {2 * h, h}, 0.01f));
    t.push_back(bf16_val("proj_out.weight", {128, h}, 0.02f));
    for (int i = 0; i < n_double; ++i) {
      const std::string b = "transformer_blocks." + std::to_string(i) + ".";
      t.push_back(bf16_val(b + "attn.to_q.weight", {h, h}, 0.02f));
      t.push_back(bf16_val(b + "attn.to_k.weight", {h, h}, 0.02f));
      t.push_back(bf16_val(b + "attn.to_v.weight", {h, h}, 0.02f));
      t.push_back(bf16_val(b + "attn.to_out.0.weight", {h, h}, 0.02f));
      t.push_back(bf16_val(b + "ff.linear_in.weight", {2 * mlp_dim, h}, 0.02f));
      t.push_back(bf16_val(b + "ff.linear_out.weight", {h, mlp_dim}, 0.02f));
      t.push_back(bf16_val(b + "attn.add_q_proj.weight", {h, h}, 0.02f));
      t.push_back(bf16_val(b + "attn.add_k_proj.weight", {h, h}, 0.02f));
      t.push_back(bf16_val(b + "attn.add_v_proj.weight", {h, h}, 0.02f));
      t.push_back(bf16_val(b + "attn.to_add_out.weight", {h, h}, 0.02f));
      t.push_back(bf16_val(b + "ff_context.linear_in.weight", {2 * mlp_dim, h}, 0.02f));
      t.push_back(bf16_val(b + "ff_context.linear_out.weight", {h, mlp_dim}, 0.02f));
      t.push_back(bf16_val(b + "attn.norm_q.weight", {k_head_dim}, 1.0f));
      t.push_back(bf16_val(b + "attn.norm_k.weight", {k_head_dim}, 1.0f));
      t.push_back(bf16_val(b + "attn.norm_added_q.weight", {k_head_dim}, 1.0f));
      t.push_back(bf16_val(b + "attn.norm_added_k.weight", {k_head_dim}, 1.0f));
    }
    for (int i = 0; i < n_single; ++i) {
      const std::string b = "single_transformer_blocks." + std::to_string(i) + ".";
      t.push_back(bf16_val(b + "attn.to_qkv_mlp_proj.weight", {3 * h + 2 * mlp_dim, h}, 0.02f));
      t.push_back(bf16_val(b + "attn.to_out.weight", {h, h + mlp_dim}, 0.02f));
      t.push_back(bf16_val(b + "attn.norm_q.weight", {k_head_dim}, 1.0f));
      t.push_back(bf16_val(b + "attn.norm_k.weight", {k_head_dim}, 1.0f));
    }
  } else {
    t.push_back(bf16_val("img_in.weight", {h, 128}, 0.02f));
    t.push_back(bf16_val("txt_in.weight", {h, joint_dim}, 0.02f));
    t.push_back(bf16_val("time_in.in_layer.weight", {h, k_time_embed_dim}, 0.02f));
    t.push_back(bf16_val("time_in.out_layer.weight", {h, h}, 0.02f));
    t.push_back(bf16_val("double_stream_modulation_img.lin.weight", {6 * h, h}, 0.01f));
    t.push_back(bf16_val("double_stream_modulation_txt.lin.weight", {6 * h, h}, 0.01f));
    t.push_back(bf16_val("single_stream_modulation.lin.weight", {3 * h, h}, 0.01f));
    t.push_back(bf16_val("final_layer.adaLN_modulation.1.weight", {2 * h, h}, 0.01f));
    t.push_back(bf16_val("final_layer.linear.weight", {128, h}, 0.02f));
    for (int i = 0; i < n_double; ++i) {
      const std::string b = "double_blocks." + std::to_string(i) + ".";
      t.push_back(bf16_val(b + "img_attn.qkv.weight", {3 * h, h}, 0.02f));
      t.push_back(bf16_val(b + "img_attn.proj.weight", {h, h}, 0.02f));
      t.push_back(bf16_val(b + "img_mlp.0.weight", {2 * mlp_dim, h}, 0.02f));
      t.push_back(bf16_val(b + "img_mlp.2.weight", {h, mlp_dim}, 0.02f));
      t.push_back(bf16_val(b + "txt_attn.qkv.weight", {3 * h, h}, 0.02f));
      t.push_back(bf16_val(b + "txt_attn.proj.weight", {h, h}, 0.02f));
      t.push_back(bf16_val(b + "txt_mlp.0.weight", {2 * mlp_dim, h}, 0.02f));
      t.push_back(bf16_val(b + "txt_mlp.2.weight", {h, mlp_dim}, 0.02f));
      t.push_back(bf16_val(b + "img_attn.norm.query_norm.scale", {k_head_dim}, 1.0f));
      t.push_back(bf16_val(b + "img_attn.norm.key_norm.scale", {k_head_dim}, 1.0f));
      t.push_back(bf16_val(b + "txt_attn.norm.query_norm.scale", {k_head_dim}, 1.0f));
      t.push_back(bf16_val(b + "txt_attn.norm.key_norm.scale", {k_head_dim}, 1.0f));
    }
    for (int i = 0; i < n_single; ++i) {
      const std::string b = "single_blocks." + std::to_string(i) + ".";
      t.push_back(bf16_val(b + "linear1.weight", {3 * h + 2 * mlp_dim, h}, 0.02f));
      t.push_back(bf16_val(b + "linear2.weight", {h, h + mlp_dim}, 0.02f));
      t.push_back(bf16_val(b + "norm.query_norm.scale", {k_head_dim}, 1.0f));
      t.push_back(bf16_val(b + "norm.key_norm.scale", {k_head_dim}, 1.0f));
    }
  }
  return t;
}

void run_dit_case(bool is_diff) {
  TempDir td(is_diff ? "flux2_l0_diff" : "flux2_l0_native");
  const fs::path p = td.dir / "tiny_flux2.safetensors";
  constexpr int k_h = 256;
  constexpr int k_joint = 768;
  constexpr int k_mlp = 256;
  write_pack(p, make_full_flux2(2, 3, k_h, k_joint, k_mlp, is_diff));

  auto st = std::make_shared<const Safetensors>(p);
  const auto arch = probe_arch(*st);
  require(arch.has_value(), "probe tiny flux2");

  gpu::Stream stream;
  Flux2Dit dit;
  dit.set_device(0);
  dit.load(st, *arch, linear::Format::bf16, {}, 0, {}, stream.get());
  require(dit.is_loaded() && dit.vram_mapped_bytes() > 0, "dit loaded");

  const int l_text = 8;
  const int grid_h = 4;
  const int grid_w = 4;
  const std::pair<int, int> refs[] = {{2, 2}};
  const int l_ref = 4;
  std::vector<__nv_bfloat16> txt_feat(static_cast<std::size_t>(l_text) * k_joint, __float2bfloat16_rn(0.1f));
  std::vector<__nv_bfloat16> ref_tok(static_cast<std::size_t>(l_ref) * 128, __float2bfloat16_rn(-0.1f));

  CondSpec cond{};
  cond.text_features_host = txt_feat.data();
  cond.l_text = l_text;
  cond.ref_tokens_host = ref_tok.data();
  cond.l_ref = l_ref;
  cond.ref_grids = refs;
  cond.grid_h = grid_h;
  cond.grid_w = grid_w;
  dit.prepare(cond, stream.get());

  const std::size_t z_elems = static_cast<std::size_t>(grid_h) * grid_w * 128;
  std::vector<float> z_host(z_elems, 0.25f);
  Arena z_buf;
  Arena v_buf;
  z_buf.resize(z_elems * sizeof(float));
  v_buf.resize(z_elems * sizeof(__nv_bfloat16));
  CUDA_CHECK(cudaMemcpyAsync(z_buf.at(0), z_host.data(), z_elems * sizeof(float), cudaMemcpyHostToDevice, stream.get()));

  dit.evaluate(reinterpret_cast<const float*>(z_buf.at(0)), 0.75f, reinterpret_cast<__nv_bfloat16*>(v_buf.at(0)),
               stream.get());
  std::vector<__nv_bfloat16> out1(z_elems);
  CUDA_CHECK(cudaMemcpyAsync(out1.data(), v_buf.at(0), z_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost,
                             stream.get()));
  gpu::sync_download(stream.get());

  dit.evaluate(reinterpret_cast<const float*>(z_buf.at(0)), 0.75f, reinterpret_cast<__nv_bfloat16*>(v_buf.at(0)),
               stream.get());
  std::vector<__nv_bfloat16> out2(z_elems);
  CUDA_CHECK(cudaMemcpyAsync(out2.data(), v_buf.at(0), z_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost,
                             stream.get()));
  gpu::sync_download(stream.get());

  double sum_abs = 0.0;
  for (std::size_t i = 0; i < z_elems; ++i) {
    const float a = __bfloat162float(out1[i]);
    const float b = __bfloat162float(out2[i]);
    if (!std::isfinite(a)) {
      throw std::runtime_error("non-finite output at i=" + std::to_string(i) + " val=" + std::to_string(a) +
                               " is_diff=" + std::to_string(is_diff));
    }
    require(a == b, "deterministic bit-exact output");
    sum_abs += std::fabs(a);
  }
  require(sum_abs > 1e-3, "non-trivial output");

  dit.release_vram();
  require(!dit.is_loaded() && dit.vram_mapped_bytes() == 0, "vram released cleanly");
}

void run_int8_and_lora_cases() {
  TempDir td("flux2_l0_int8_lora");
  const fs::path ckpt_path = td.dir / "tiny_flux2.safetensors";
  const fs::path lora_path = td.dir / "tiny_lora.safetensors";
  constexpr int k_h = 256;
  constexpr int k_joint = 768;
  constexpr int k_mlp = 256;
  write_pack(ckpt_path, make_full_flux2(2, 2, k_h, k_joint, k_mlp, true));

  const int rank = 8;
  write_pack(lora_path, {
                            bf16_val("transformer.transformer_blocks.0.attn.to_v.lora_A.weight", {rank, k_h}, 0.35f),
                            bf16_val("transformer.transformer_blocks.0.attn.to_v.lora_B.weight", {k_h, rank}, 0.35f),
                            bf16_val("transformer.single_transformer_blocks.0.attn.to_qkv_mlp_proj.lora_A.weight",
                                     {rank, k_h}, 0.35f),
                            bf16_val("transformer.single_transformer_blocks.0.attn.to_qkv_mlp_proj.lora_B.weight",
                                     {3 * k_h + 2 * k_mlp, rank}, 0.35f),
                            bf16_val("transformer.proj_out.lora_A.weight", {rank, k_h}, 0.05f, false),
                            bf16_val("transformer.proj_out.lora_B.weight", {128, rank}, 0.05f, false),
                        });

  auto st = std::make_shared<const Safetensors>(ckpt_path);
  const auto arch = probe_arch(*st);
  require(arch.has_value(), "probe int8/lora flux2");

  gpu::Stream stream;
  const int l_text = 8;
  const int grid_h = 4;
  const int grid_w = 4;
  const std::pair<int, int> refs[] = {{2, 2}};
  const int l_ref = 4;
  std::vector<__nv_bfloat16> txt_feat(static_cast<std::size_t>(l_text) * k_joint, __float2bfloat16_rn(0.1f));
  std::vector<__nv_bfloat16> ref_tok(static_cast<std::size_t>(l_ref) * 128, __float2bfloat16_rn(-0.1f));
  const std::size_t z_elems = static_cast<std::size_t>(grid_h) * grid_w * 128;
  std::vector<float> z_host(z_elems, 0.25f);

  Arena z_buf;
  Arena v_buf;
  z_buf.resize(z_elems * sizeof(float));
  v_buf.resize(z_elems * sizeof(__nv_bfloat16));
  CUDA_CHECK(cudaMemcpyAsync(z_buf.at(0), z_host.data(), z_elems * sizeof(float), cudaMemcpyHostToDevice, stream.get()));

  auto eval_with = [&](linear::Format fmt, std::span<const lora::File> loras) {
    Flux2Dit dit;
    dit.set_device(0);
    dit.load(st, *arch, fmt, loras, 0, {}, stream.get());
    CondSpec cond{};
    cond.text_features_host = txt_feat.data();
    cond.l_text = l_text;
    cond.ref_tokens_host = ref_tok.data();
    cond.l_ref = l_ref;
    cond.ref_grids = refs;
    cond.grid_h = grid_h;
    cond.grid_w = grid_w;
    dit.prepare(cond, stream.get());
    dit.evaluate(reinterpret_cast<const float*>(z_buf.at(0)), 0.5f, reinterpret_cast<__nv_bfloat16*>(v_buf.at(0)),
                 stream.get());
    std::vector<__nv_bfloat16> out(z_elems);
    CUDA_CHECK(cudaMemcpyAsync(out.data(), v_buf.at(0), z_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost,
                               stream.get()));
    gpu::sync_download(stream.get());
    for (std::size_t i = 0; i < z_elems; ++i) require(std::isfinite(__bfloat162float(out[i])), "finite int8/lora");
    dit.release_vram();
    require(dit.vram_mapped_bytes() == 0, "int8/lora vram freed");
    return out;
  };

  const auto base_bf16 = eval_with(linear::Format::bf16, {});
  const auto int8_out = eval_with(linear::Format::int8, {});

  const lora::File fold_lora[] = {{lora_path, 1.0f, lora::Apply::fold}};
  const lora::File branch_lora[] = {{lora_path, 1.0f, lora::Apply::branch}};
  const auto fold_out = eval_with(linear::Format::bf16, fold_lora);
  const auto branch_out = eval_with(linear::Format::bf16, branch_lora);
  const auto int8_fold_out = eval_with(linear::Format::int8, fold_lora);

  double max_int8_diff = 0.0;
  double max_lora_delta = 0.0;
  double max_fold_branch_diff = 0.0;
  double max_int8_lora_delta = 0.0;
  for (std::size_t i = 0; i < z_elems; ++i) {
    const double b = __bfloat162float(base_bf16[i]);
    const double i8 = __bfloat162float(int8_out[i]);
    const double f = __bfloat162float(fold_out[i]);
    const double br = __bfloat162float(branch_out[i]);
    const double i8f = __bfloat162float(int8_fold_out[i]);
    max_int8_diff = std::max(max_int8_diff, std::fabs(b - i8));
    max_lora_delta = std::max(max_lora_delta, std::fabs(b - f));
    max_fold_branch_diff = std::max(max_fold_branch_diff, std::fabs(f - br));
    max_int8_lora_delta = std::max(max_int8_lora_delta, std::fabs(i8 - i8f));
  }
  require(max_int8_diff < 0.05, "otf int8 matches bf16");
  require(max_lora_delta > 1e-4, "lora fold affects bf16 output");
  require(max_fold_branch_diff < 0.05, "lora fold matches branch");
  require(max_int8_lora_delta > 1e-4, "lora fold affects int8 output");
}

}

int main() {
  run_dit_case(false);
  run_dit_case(true);
  run_int8_and_lora_cases();
  return 0;
}

#include "common/bf16_support.h"

#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "models/flux2/config.h"
#include "models/flux2/dit.h"
#include "models/flux2/lora_policy.h"
#include "models/flux2/options.h"
#include "models/flux2/pipeline.h"
#include "models/flux2_vae/flux2_vae.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <string_view>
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

TensorBuf dummy(std::string name, Dtype dt, std::vector<std::int64_t> shape) {
  std::size_t n = 1;
  for (std::int64_t d : shape) n *= static_cast<std::size_t>(d);
  const std::size_t esz = (dt == Dtype::f32) ? 4 : ((dt == Dtype::f16 || dt == Dtype::bf16) ? 2 : 1);
  return {std::move(name), dt, std::move(shape), std::vector<std::byte>(n * esz, std::byte{0})};
}

TensorBuf f32_tensor(std::string name, std::span<const float> vals) {
  std::vector<std::byte> b(vals.size() * sizeof(float));
  std::memcpy(b.data(), vals.data(), b.size());
  return {std::move(name), Dtype::f32, {static_cast<std::int64_t>(vals.size())}, std::move(b)};
}

std::vector<TensorBuf> make_synthetic_flux2(const std::string& pfx, int n_double, int n_single, int hidden,
                                            int joint_dim, int mlp_dim, bool is_diffusers, Dtype w_dt) {
  std::vector<TensorBuf> t;
  if (is_diffusers) {
    t.push_back(dummy(pfx + "x_embedder.weight", Dtype::bf16, {hidden, 128}));
    t.push_back(dummy(pfx + "context_embedder.weight", Dtype::bf16, {hidden, joint_dim}));
    t.push_back(dummy(pfx + "double_stream_modulation_img.linear.weight", Dtype::bf16, {6 * hidden, hidden}));
    t.push_back(dummy(pfx + "proj_out.weight", Dtype::bf16, {128, hidden}));
    for (int i = 0; i < n_double; ++i) {
      const std::string b = pfx + "transformer_blocks." + std::to_string(i) + ".";
      t.push_back(dummy(b + "attn.to_q.weight", w_dt, {hidden, hidden}));
      t.push_back(dummy(b + "ff.linear_in.weight", w_dt, {2 * mlp_dim, hidden}));
    }
    for (int i = 0; i < n_single; ++i) {
      const std::string b = pfx + "single_transformer_blocks." + std::to_string(i) + ".";
      t.push_back(dummy(b + "attn.to_qkv_mlp_proj.weight", w_dt, {3 * hidden + 2 * mlp_dim, hidden}));
    }
  } else {
    t.push_back(dummy(pfx + "img_in.weight", Dtype::bf16, {hidden, 128}));
    t.push_back(dummy(pfx + "txt_in.weight", Dtype::bf16, {hidden, joint_dim}));
    t.push_back(dummy(pfx + "double_stream_modulation_img.lin.weight", Dtype::bf16, {6 * hidden, hidden}));
    t.push_back(dummy(pfx + "final_layer.linear.weight", Dtype::bf16, {128, hidden}));
    for (int i = 0; i < n_double; ++i) {
      const std::string b = pfx + "double_blocks." + std::to_string(i) + ".";
      t.push_back(dummy(b + "img_attn.qkv.weight", w_dt, {3 * hidden, hidden}));
      t.push_back(dummy(b + "img_mlp.0.weight", w_dt, {2 * mlp_dim, hidden}));
    }
    for (int i = 0; i < n_single; ++i) {
      const std::string b = pfx + "single_blocks." + std::to_string(i) + ".";
      t.push_back(dummy(b + "linear1.weight", w_dt, {3 * hidden + 2 * mlp_dim, hidden}));
    }
  }
  return t;
}

void test_probe() {
  TempDir td("flux2_probe");

  {
    const fs::path p = td.dir / "klein_9b_native.safetensors";
    write_pack(p, make_synthetic_flux2("", 2, 4, 512, 1536, 512, false, Dtype::bf16));
    const Safetensors st(p);
    const auto arch = probe_arch(st);
    require(arch.has_value(), "klein 9b native should probe");
    require(arch->num_layers == 2 && arch->num_single_layers == 4 && arch->total_blocks() == 6, "native layers");
    require(arch->hidden == 512 && arch->num_heads == 4 && arch->head_dim == 128, "native hidden/heads");
    require(arch->joint_attention_dim == 1536 && arch->expected_text_hidden() == 512, "native text dim");
    require(!arch->is_diffusers && arch->ckpt_format == linear::Format::bf16, "native bf16");

    const auto ms = probe_model_spec(st);
    require(ms.has_value() && std::string_view(ms->family) == "flux2", "family flux2");
    require(ms->spatial_multiple == 16 && ms->latent_channels == 32 && ms->supports_image && !ms->supports_video,
            "model spec fields");
  }

  {
    const fs::path p = td.dir / "klein_4b_diffusers_i8.safetensors";
    write_pack(p, make_synthetic_flux2("model.diffusion_model.", 2, 3, 256, 768, 384, true, Dtype::i8));
    const Safetensors st(p);
    const auto arch = probe_arch(st);
    require(arch.has_value(), "klein 4b diffusers should probe");
    require(arch->prefix == "model.diffusion_model.", "prefix");
    require(arch->num_layers == 2 && arch->num_single_layers == 3 && arch->num_heads == 2, "diffusers dims");
    require(arch->expected_text_hidden() == 256, "diffusers text hidden");
    require(arch->is_diffusers && arch->ckpt_format == linear::Format::int8, "diffusers int8");
  }

  {
    const fs::path p = td.dir / "other.safetensors";
    write_pack(p, {dummy("some.random.weight", Dtype::bf16, {16, 16})});
    const Safetensors st(p);
    require(!probe_arch(st).has_value(), "non-flux2 must return nullopt");
  }
}

void test_bn_and_patchify() {
  TempDir td("flux2_bn");
  std::vector<float> mean(128, 0.25f);
  std::vector<float> var(128, 3.9999f);
  const fs::path p = td.dir / "vae_bn.safetensors";
  write_pack(p, {f32_tensor("bn.running_mean", mean), f32_tensor("bn.running_var", var)});
  const Safetensors st(p);
  const flux2_vae::BnStats bn = flux2_vae::load_bn_stats(st, k_bn_eps);
  require(bn.valid, "bn valid");
  require(std::fabs(bn.mean[0] - 0.25f) < 1e-6f && std::fabs(bn.std[0] - 2.0f) < 1e-4f, "bn values");

  std::vector<float> z(static_cast<std::size_t>(32) * 4 * 4);
  for (std::size_t i = 0; i < z.size(); ++i) z[i] = static_cast<float>(i) * 0.01f - 1.0f;
  const std::vector<float> tok = patchify_bn_2x2(z, bn, 2, 2, 32);
  const std::vector<float> rt = unpatchify_bn_2x2(tok, bn, 2, 2, 32);
  require(rt.size() == z.size(), "roundtrip size");
  for (std::size_t i = 0; i < z.size(); ++i) {
    require(std::fabs(rt[i] - z[i]) < 1e-5f, "roundtrip exact");
  }
}

void test_schedule_rope_and_lora() {
  const auto s4 = flow_match_schedule(1024, 1024, 4);
  require(s4.size() == 5 && s4.front() == 1.0f && s4.back() == 0.0f, "4-step endpoints");
  for (std::size_t i = 0; i + 1 < s4.size(); ++i) require(s4[i] > s4[i + 1], "strictly decreasing");

  const std::pair<int, int> refs[] = {{2, 2}, {1, 3}};
  const RopeTable rope = build_4d_rope_table(3, 2, 2, refs);
  require(rope.total_tokens == 3 + 4 + 4 + 3 && rope.half_dim == 64, "rope dimensions");
  for (std::size_t i = 0; i < rope.cos.size(); ++i) {
    const float norm2 = rope.cos[i] * rope.cos[i] + rope.sin[i] * rope.sin[i];
    require(std::fabs(norm2 - 1.0f) < 1e-5f, "rope unit circle");
  }

  ArchConfig arch{};
  arch.hidden = 4096;
  const auto a1 = lora_alias(arch, "transformer.transformer_blocks.3.attn.to_v");
  require(a1.has_value() && a1->target_key == "double_blocks.3.img_attn.qkv" && a1->row_offset == 8192, "diffusers to_v");
  const auto a2 = lora_alias(arch, "lora_unet_single_blocks_12_linear1");
  require(a2.has_value() && a2->target_key == "single_blocks.12.linear1" && a2->row_offset == 0, "kohya single linear1");
  const auto a3 = lora_alias(arch, "single_transformer_blocks.7.attn.to_qkv_mlp_proj");
  require(a3.has_value() && a3->target_key == "single_blocks.7.linear1", "diffusers single qkv_mlp");
  require(!lora_alias(arch, "double_blocks.0.img_mod.lin").has_value(), "flux1-only key rejected");

  const std::string fp = format_prompt("hello");
  require(fp.find("<|im_start|>user\nhello<|im_end|>") != std::string::npos, "chatml prompt");
}

}

int main() {
  test_probe();
  test_bn_and_patchify();
  test_schedule_rope_and_lora();
  return 0;
}

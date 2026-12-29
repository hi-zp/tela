#include "core/safetensors.h"
#include "models/qwen_image21/config.h"
#include "models/qwen_image21/dit.h"
#include "models/qwen_image21/lora_policy.h"
#include "models/qwen_image21/options.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace {

using namespace tela::models::qwen_image21;

#define CHECK(cond, msg)                                                           \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);           \
      return 1;                                                                    \
    }                                                                              \
  } while (0)

void write_mini_qwen21_st(const std::filesystem::path& path) {
  struct Spec {
    const char* name;
    std::vector<int> shape;
  };
  const std::vector<Spec> specs = {
      {"img_in.weight", {256, 64}},
      {"txt_in.text_norm.weight", {256}},
      {"txt_in.in_layer.weight", {256, 256}},
      {"txt_in.out_layer.weight", {256, 256}},
      {"modulation.1.weight", {1024, 256}},
      {"transformer_blocks.0.attn.to_q.weight", {256, 256}},
      {"transformer_blocks.0.img_mlp.gate_up.weight", {1536, 256}},
      {"proj_out.weight", {64, 256}},
  };
  nlohmann::json hdr;
  std::size_t off = 0;
  for (const auto& s : specs) {
    std::size_t elems = 1;
    for (int d : s.shape) elems *= static_cast<std::size_t>(d);
    const std::size_t bytes = elems * 2u;
    hdr[s.name] = {{"dtype", "BF16"}, {"shape", s.shape}, {"data_offsets", {off, off + bytes}}};
    off += bytes;
  }
  const std::string hs = hdr.dump();
  const std::uint64_t hlen = hs.size();
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char*>(&hlen), 8);
  f.write(hs.data(), static_cast<std::streamsize>(hs.size()));
  std::vector<char> zeros(off, 0);
  f.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
}

}

int main() {
  const std::filesystem::path tmp = std::filesystem::temp_directory_path() / "tela_qwen21_probe_test.safetensors";
  write_mini_qwen21_st(tmp);
  {
    const tela::Safetensors st(tmp);
    const auto arch = probe_arch(st);
    CHECK(arch.has_value(), "probe_arch failed");
    CHECK(arch->hidden == 256 && arch->num_layers == 1 && arch->num_heads == 2, "arch dims mismatch");
    CHECK(arch->mlp_dim == 768 && arch->fused_mlp, "mlp dims mismatch");
    const auto spec = probe_model_spec(st);
    CHECK(spec.has_value() && std::string_view(spec->family) == "qwen_image21" && spec->latent_channels == 64,
          "model spec mismatch");
  }
  std::filesystem::remove(tmp);

  const auto sigs = flow_match_schedule(1024, 1024, 8);
  CHECK(sigs.size() == 9u, "sigma count");
  CHECK(std::abs(sigs.front() - 1.0f) < 1e-5f, "sigma[0] == 1");
  CHECK(std::abs(sigs[7] - 0.02f) < 1e-4f, "sigma[steps-1] == 0.02 shift_terminal");
  CHECK(sigs.back() == 0.0f, "sigma[steps] == 0");

  const std::vector<int> slots = {5};
  const std::vector<std::pair<int, int>> refs = {{4, 4}};
  const auto rope = build_3d_rope_table(10, slots, refs, 8, 8);
  CHECK(rope.prefix_tokens == 10 + 16, "prefix token count");
  CHECK(rope.total_tokens == 10 + 16 + 64, "total token count");
  CHECK(rope.segments.size() == 4u && rope.segments[0].causal && !rope.segments[1].causal && rope.segments[2].causal &&
            !rope.segments[3].causal,
        "block-causal segments");

  ArchConfig cfg{};
  const auto r_q = lora_alias(cfg, "diffusion_model.transformer_blocks.3.attn.to_q");
  CHECK(r_q && r_q->target_key == "transformer_blocks.3.attn.qkv" && r_q->row_offset == 0, "route to_q");
  const auto r_v = lora_alias(cfg, "transformer.transformer_blocks.3.attn.to_v");
  CHECK(r_v && r_v->target_key == "transformer_blocks.3.attn.qkv" && r_v->row_offset == 8192, "route to_v");
  const auto r_mlp = lora_alias(cfg, "lora_unet_transformer_blocks_1_img_mlp_gate_up");
  CHECK(r_mlp && r_mlp->target_key == "transformer_blocks.1.img_mlp.gate_up", "route gate_up");

  std::vector<float> z(64 * 4, 1.25f);
  const std::vector<float> orig = z;
  normalize_latent_chw(z, 2, 2);
  denormalize_latent_chw(z, 2, 2);
  for (std::size_t i = 0; i < z.size(); ++i) {
    CHECK(std::abs(z[i] - orig[i]) < 1e-4f, "latent norm roundtrip");
  }

  const auto [rw, rh] = snap_reference_size(751, 1003);
  CHECK((rw % 16) == 0 && (rh % 16) == 0 && rw > 0 && rh > 0, "snap_reference_size multiple of 16");
  std::puts("qwen_image21_cpu PASS");
  return 0;
}

#include "models/qwen_image21/lora_policy.h"

#include <string>
#include <string_view>

namespace tela::models::qwen_image21 {
namespace {

bool strip_prefix(std::string_view& sv, std::string_view pfx) noexcept {
  if (!sv.starts_with(pfx)) return false;
  sv.remove_prefix(pfx.size());
  return true;
}

bool parse_block_index(std::string_view& sv, int& idx) noexcept {
  std::size_t pos = 0;
  int val = 0;
  while (pos < sv.size() && sv[pos] >= '0' && sv[pos] <= '9') {
    val = val * 10 + (sv[pos] - '0');
    ++pos;
  }
  if (pos == 0 || pos >= sv.size() || (sv[pos] != '.' && sv[pos] != '_')) return false;
  idx = val;
  sv.remove_prefix(pos + 1);
  return true;
}

std::optional<lora::Alias> make_alias(std::string target, int offset = 0) {
  lora::Alias a{};
  a.target_key = std::move(target);
  a.row_offset = offset;
  return a;
}

}

std::optional<lora::Alias> lora_alias(const ArchConfig& arch, std::string_view raw_key) {
  std::string_view sv = raw_key;
  strip_prefix(sv, "base_model.model.");
  strip_prefix(sv, "model.");
  strip_prefix(sv, "diffusion_model.");
  strip_prefix(sv, "transformer.");
  strip_prefix(sv, "lora_unet_");

  if (sv == "img_in") return make_alias("img_in");
  if (sv == "txt_in.in_layer" || sv == "txt_in_in_layer") return make_alias("txt_in.in_layer");
  if (sv == "txt_in.out_layer" || sv == "txt_in_out_layer") return make_alias("txt_in.out_layer");
  if (sv == "modulation.1" || sv == "modulation_1") return make_alias("modulation.1");
  if (sv == "norm_out.linear" || sv == "norm_out_linear") return make_alias("norm_out.linear");
  if (sv == "proj_out") return make_alias("proj_out");

  if (strip_prefix(sv, "transformer_blocks.") || strip_prefix(sv, "transformer_blocks_") ||
      strip_prefix(sv, "blocks.") || strip_prefix(sv, "blocks_")) {
    int bi = -1;
    if (!parse_block_index(sv, bi) || bi < 0 || bi >= arch.num_layers) return std::nullopt;
    const std::string p = "transformer_blocks." + std::to_string(bi) + ".";
    if (sv == "attn.to_q" || sv == "attn_to_q") return make_alias(p + "attn.qkv", 0);
    if (sv == "attn.to_k" || sv == "attn_to_k") return make_alias(p + "attn.qkv", arch.hidden);
    if (sv == "attn.to_v" || sv == "attn_to_v") return make_alias(p + "attn.qkv", 2 * arch.hidden);
    if (sv == "attn.to_out.0" || sv == "attn.to_out" || sv == "attn_to_out_0") return make_alias(p + "attn.to_out");
    if (sv == "img_mlp.gate_up" || sv == "img_mlp_gate_up") return make_alias(p + "img_mlp.gate_up");
    if (sv == "img_mlp.gate_layer" || sv == "img_mlp_gate_layer") {
      return make_alias(p + "img_mlp.gate_up", 0);
    }
    if (sv == "img_mlp.proj" || sv == "img_mlp_proj") {
      return make_alias(p + "img_mlp.gate_up", arch.mlp_dim);
    }
    if (sv == "img_mlp.out" || sv == "img_mlp_out") return make_alias(p + "img_mlp.out");
  }
  return std::nullopt;
}

lora::KeyPolicy lora_policy(const ArchConfig& arch) noexcept {
  lora::KeyPolicy pol{};
  pol.ctx = &arch;
  pol.alias = +[](const void* ctx, std::string_view key) {
    return lora_alias(*static_cast<const ArchConfig*>(ctx), key);
  };
  return pol;
}

}

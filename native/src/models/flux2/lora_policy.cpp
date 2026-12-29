#include "models/flux2/lora_policy.h"

#include <string>

namespace tela::models::flux2 {
namespace {

std::optional<lora::Alias> policy_alias(const void* ctx, std::string_view raw_key) {
  if (!ctx) return std::nullopt;
  return lora_alias(*static_cast<const ArchConfig*>(ctx), raw_key);
}

}

std::optional<lora::Alias> lora_alias(const ArchConfig& arch, std::string_view raw_key) {
  std::string_view bare = lora::strip_prefixes(raw_key);
  bool under = false;
  for (std::string_view pfx : {"lora_unet_", "lycoris_", "lora_transformer_"}) {
    if (bare.starts_with(pfx)) {
      bare.remove_prefix(pfx.size());
      under = true;
      break;
    }
  }

  struct TopMap {
    std::string_view src;
    std::string_view dst;
  };
  static constexpr TopMap k_tops[] = {
      {"img_in", "img_in"},
      {"x_embedder", "img_in"},
      {"txt_in", "txt_in"},
      {"context_embedder", "txt_in"},
      {"time_in.in_layer", "time_in.in_layer"},
      {"time_guidance_embed.timestep_embedder.linear_1", "time_in.in_layer"},
      {"time_in.out_layer", "time_in.out_layer"},
      {"time_guidance_embed.timestep_embedder.linear_2", "time_in.out_layer"},
      {"double_stream_modulation_img.lin", "double_stream_modulation_img.lin"},
      {"double_stream_modulation_img.linear", "double_stream_modulation_img.lin"},
      {"double_stream_modulation_txt.lin", "double_stream_modulation_txt.lin"},
      {"double_stream_modulation_txt.linear", "double_stream_modulation_txt.lin"},
      {"single_stream_modulation.lin", "single_stream_modulation.lin"},
      {"single_stream_modulation.linear", "single_stream_modulation.lin"},
      {"final_layer.linear", "final_layer.linear"},
      {"proj_out", "final_layer.linear"},
      {"final_layer.adaLN_modulation.1", "final_layer.adaLN_modulation.1"},
      {"norm_out.linear", "final_layer.adaLN_modulation.1"},
  };
  for (const TopMap& t : k_tops) {
    if (lora::eq_sep(bare, t.src, under)) return lora::Alias{std::string(t.dst), 0, false};
  }

  const char sep = under ? '_' : '.';
  auto parse_indexed = [&](std::string_view pfx_dot, std::string_view pfx_und, std::string_view& idx,
                           std::string_view& tail) -> bool {
    const std::string_view pfx = under ? pfx_und : pfx_dot;
    if (!bare.starts_with(pfx)) return false;
    const std::string_view rest = bare.substr(pfx.size());
    const std::size_t dot = rest.find(sep);
    if (dot == std::string_view::npos || dot == 0) return false;
    idx = rest.substr(0, dot);
    tail = rest.substr(dot);
    return true;
  };

  struct TailMap {
    std::string_view src;
    std::string_view dst;
    int row_offset;
  };

  std::string_view idx;
  std::string_view tail;
  if (parse_indexed("double_blocks.", "double_blocks_", idx, tail) ||
      parse_indexed("transformer_blocks.", "transformer_blocks_", idx, tail)) {
    const TailMap k_double_tails[] = {
        {".img_attn.qkv", ".img_attn.qkv", 0},
        {".attn.to_q", ".img_attn.qkv", 0},
        {".attn.to_k", ".img_attn.qkv", arch.hidden},
        {".attn.to_v", ".img_attn.qkv", 2 * arch.hidden},
        {".img_attn.proj", ".img_attn.proj", 0},
        {".attn.to_out.0", ".img_attn.proj", 0},
        {".img_mlp.0", ".img_mlp.0", 0},
        {".ff.linear_in", ".img_mlp.0", 0},
        {".img_mlp.2", ".img_mlp.2", 0},
        {".ff.linear_out", ".img_mlp.2", 0},
        {".txt_attn.qkv", ".txt_attn.qkv", 0},
        {".attn.add_q_proj", ".txt_attn.qkv", 0},
        {".attn.add_k_proj", ".txt_attn.qkv", arch.hidden},
        {".attn.add_v_proj", ".txt_attn.qkv", 2 * arch.hidden},
        {".txt_attn.proj", ".txt_attn.proj", 0},
        {".attn.to_add_out", ".txt_attn.proj", 0},
        {".txt_mlp.0", ".txt_mlp.0", 0},
        {".ff_context.linear_in", ".txt_mlp.0", 0},
        {".txt_mlp.2", ".txt_mlp.2", 0},
        {".ff_context.linear_out", ".txt_mlp.2", 0},
    };
    for (const TailMap& m : k_double_tails) {
      if (!lora::eq_sep(tail, m.src, under)) continue;
      std::string target;
      target.reserve(14 + idx.size() + m.dst.size());
      target.append("double_blocks.").append(idx).append(m.dst);
      return lora::Alias{std::move(target), m.row_offset, false};
    }
    return std::nullopt;
  }

  if (parse_indexed("single_blocks.", "single_blocks_", idx, tail) ||
      parse_indexed("single_transformer_blocks.", "single_transformer_blocks_", idx, tail)) {
    const TailMap k_single_tails[] = {
        {".linear1", ".linear1", 0},
        {".attn.to_qkv_mlp_proj", ".linear1", 0},
        {".linear2", ".linear2", 0},
        {".attn.to_out", ".linear2", 0},
        {".attn.to_out.0", ".linear2", 0},
    };
    for (const TailMap& m : k_single_tails) {
      if (!lora::eq_sep(tail, m.src, under)) continue;
      std::string target;
      target.reserve(14 + idx.size() + m.dst.size());
      target.append("single_blocks.").append(idx).append(m.dst);
      return lora::Alias{std::move(target), m.row_offset, false};
    }
    return std::nullopt;
  }

  return std::nullopt;
}

lora::KeyPolicy lora_policy(const ArchConfig& arch) noexcept {
  return {&arch, &policy_alias, nullptr, nullptr, nullptr};
}

}

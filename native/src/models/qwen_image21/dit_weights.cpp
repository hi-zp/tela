#include "models/qwen_image21/dit.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/pinned_uploader.h"
#include "gpu/profile.h"
#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"
#include "models/common/quantize.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/qwen_image21/lora_policy.h"

#include <algorithm>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

namespace tela::models::qwen_image21 {
namespace {

constexpr std::size_t k_align = 256;

std::vector<lora::Linear> build_qwen_lora_linears(const ArchConfig& arch) {
  std::vector<lora::Linear> out;
  out.reserve(static_cast<std::size_t>(arch.num_layers) * 4u + 6u);
  const int h = arch.hidden;
  const int m = arch.mlp_dim;
  auto add = [&](std::string key, int rows, int cols) {
    out.push_back(lora::Linear{std::move(key), rows, cols, rows, lora::BranchKind::kernel, false});
  };
  add("img_in", h, arch.in_channels);
  add("txt_in.in_layer", h, arch.context_in_dim);
  add("txt_in.out_layer", h, h);
  add("modulation.1", 4 * h, h);
  add("norm_out.linear", h, h);
  add("proj_out", arch.out_channels, h);
  for (int i = 0; i < arch.num_layers; ++i) {
    const std::string p = "transformer_blocks." + std::to_string(i) + ".";
    add(p + "attn.qkv", 3 * h, h);
    add(p + "attn.to_out", h, h);
    add(p + "img_mlp.gate_up", 2 * m, h);
    add(p + "img_mlp.out", h, m);
  }
  return out;
}

struct BuildScratch {
  Arena dev;
  float* w_f32 = nullptr;
  std::byte* raw = nullptr;
  std::byte* fold_ws = nullptr;
  std::size_t fold_ws_bytes = 0;
  std::size_t max_elems = 0;

  void ensure(std::size_t elems, std::size_t factor_bytes) {
    const std::size_t ws = std::max<std::size_t>(factor_bytes + (std::size_t(16) << 20), std::size_t(32) << 20);
    if (elems <= max_elems && ws <= fold_ws_bytes && dev.capacity() > 0) return;
    max_elems = std::max(max_elems, elems);
    fold_ws_bytes = std::max(fold_ws_bytes, ws);
    Bump m{};
    (void)m.alloc<float>(max_elems);
    (void)m.alloc<std::byte>(max_elems * sizeof(__nv_bfloat16) + 1024 * sizeof(float));
    (void)m.alloc<std::byte>(fold_ws_bytes);
    dev.resize(m.bytes());
    Bump b = Bump::over(dev.at(0), dev.capacity());
    w_f32 = b.alloc<float>(max_elems);
    raw = b.alloc<std::byte>(max_elems * sizeof(__nv_bfloat16) + 1024 * sizeof(float));
    fold_ws = b.alloc<std::byte>(fold_ws_bytes);
  }
};

void load_part_to_f32_dev(const Safetensors& st, const std::string& stem, int rows, int cols, float* dst_f32,
                          std::byte* raw_tmp, cudaStream_t stream) {
  const std::string w_key = stem + ".weight";
  const TensorView& tv = quant::require_tensor(st, w_key, "qwen_image21");
  const std::size_t elems = std::size_t(rows) * std::size_t(cols);
  if (tv.dtype == Dtype::i8) {
    quant::verify_convrot_256(st, stem, cols);
    std::vector<float> scales(static_cast<std::size_t>(rows));
    quant::read_int8_row_scales(st, stem, rows, scales.data());
    auto* codes_dev = reinterpret_cast<std::int8_t*>(raw_tmp);
    auto* scales_dev = reinterpret_cast<float*>(raw_tmp + round_up(elems, k_align));
    std::vector<std::int8_t> codes_host(elems);
    quant::read_tensor_bytes(st, w_key, codes_host.data(), elems, "qwen_image21");
    {
      gpu::StreamSyncGuard sg(stream);
      CUDA_CHECK(cudaMemcpyAsync(codes_dev, codes_host.data(), elems, cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(scales_dev, scales.data(), scales.size() * sizeof(float), cudaMemcpyHostToDevice,
                                 stream));
    }
    linear::Weight w{};
    w.codes = reinterpret_cast<std::byte*>(codes_dev);
    w.scale = scales_dev;
    w.rows = rows;
    w.cols = cols;
    linear::int8::dequantize_weight(w, dst_f32, stream);
    return;
  }
  if (tv.dtype == Dtype::bf16) {
    std::vector<__nv_bfloat16> host(elems);
    quant::read_tensor_bytes(st, w_key, host.data(), elems * sizeof(__nv_bfloat16), "qwen_image21");
    {
      gpu::StreamSyncGuard sg(stream);
      CUDA_CHECK(cudaMemcpyAsync(raw_tmp, host.data(), elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    }
    norm::bf16_to_f32(reinterpret_cast<const __nv_bfloat16*>(raw_tmp), dst_f32, elems, stream);
    return;
  }
  std::vector<float> host(elems);
  read_into(st, w_key, host.data(), elems);
  gpu::StreamSyncGuard sg(stream);
  CUDA_CHECK(cudaMemcpyAsync(dst_f32, host.data(), elems * sizeof(float), cudaMemcpyHostToDevice, stream));
}

std::vector<__nv_bfloat16> read_bf16_vec(const Safetensors& st, const std::string& key, std::size_t count) {
  std::vector<float> f32(count);
  read_into(st, key, f32.data(), count);
  std::vector<__nv_bfloat16> out(count);
  for (std::size_t i = 0; i < count; ++i) out[i] = __float2bfloat16_rn(f32[i]);
  return out;
}

struct WeightPacker {
  const Safetensors* st = nullptr;
  ArchConfig arch{};
  linear::Format target_fmt = linear::Format::bf16;
  const lora::Stack* stack = nullptr;
  const std::vector<std::string>* branch_keys = nullptr;
  const std::vector<std::vector<lora::Factors>>* branch_tables = nullptr;
  Bump bump{};
  bool record = false;
  BuildScratch* scratch = nullptr;
  cudaStream_t stream = nullptr;

  std::span<const lora::Factors> find_branch(const std::string& key) const noexcept {
    if (!branch_keys || !branch_tables) return {};
    for (std::size_t i = 0; i < branch_keys->size(); ++i) {
      if ((*branch_keys)[i] == key) return (*branch_tables)[i];
    }
    return {};
  }

  linear::Format pick_fmt(const std::string& stem, int cols, bool allow_int8) const {
    const TensorView& tv = quant::require_tensor(*st, stem + ".weight", "qwen_image21");
    if (allow_int8 && tv.dtype == Dtype::u8 && st->has(stem + ".weight_scale_2") && (cols % 64) == 0) {
      return linear::Format::nvfp4;
    }
    const bool raw_i8 = (tv.dtype == Dtype::i8);
    if (allow_int8 && (raw_i8 || target_fmt == linear::Format::int8) && (cols % 256) == 0) {
      return linear::Format::int8;
    }
    return linear::Format::bf16;
  }

  const __nv_bfloat16* norm_req(const std::string& key, int cols) {
    __nv_bfloat16* dst = bump.alloc<__nv_bfloat16>(static_cast<std::size_t>(cols));
    if (record) {
      const auto vec = read_bf16_vec(*st, key, static_cast<std::size_t>(cols));
      gpu::StreamSyncGuard sg(stream);
      CUDA_CHECK(cudaMemcpyAsync(dst, vec.data(), vec.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    }
    return dst;
  }

  nn::Linear linear_parts(std::span<const std::string> stems, std::span<const int> part_rows, int cols,
                          const std::string& lora_key, bool allow_int8) {
    int total_rows = 0;
    for (int r : part_rows) total_rows += r;
    const linear::Format fmt = pick_fmt(stems[0], cols, allow_int8);

    nn::Linear l{};
    l.format = fmt;
    l.w.rows = total_rows;
    l.w.cols = cols;
    l.branch = find_branch(lora_key);
    const std::size_t elems = std::size_t(total_rows) * std::size_t(cols);
    if (fmt == linear::Format::nvfp4) {
      const std::size_t wb = linear::nvfp4::weight_bytes(total_rows, cols, false);
      void* mem = bump.alloc<std::byte>(wb);
      if (record) l.w = linear::nvfp4::place_weight(mem, total_rows, cols, 0, false);
    } else if (fmt == linear::Format::int8) {
      l.w.codes = reinterpret_cast<std::byte*>(bump.alloc<std::int8_t>(elems));
      l.w.scale = bump.alloc<float>(static_cast<std::size_t>(total_rows));
    } else {
      l.w.codes = reinterpret_cast<std::byte*>(bump.alloc<__nv_bfloat16>(elems));
    }
    const bool has_bias = st->has(stems[0] + ".bias");
    __nv_bfloat16* b_dst = has_bias ? bump.alloc<__nv_bfloat16>(static_cast<std::size_t>(total_rows)) : nullptr;
    l.w.bias = b_dst;
    if (!record) return l;

    const bool has_fold = stack && lora::has_entries(*stack, lora::Apply::fold, lora_key);
    if (fmt == linear::Format::nvfp4) {
      TELA_CHECK(!has_fold, "qwen_image21: use :branch (not :fold) for LoRA on NVFP4 weights");
      float s2_common = 0.0f;
      std::vector<float> s2_vals(stems.size(), 1.0f);
      for (std::size_t i = 0; i < stems.size(); ++i) {
        float v = 1.0f;
        read_into(*st, stems[i] + ".weight_scale_2", &v, 1);
        s2_vals[i] = v;
        s2_common = std::max(s2_common, v);
      }
      const std::size_t code_bytes = std::size_t(total_rows) * static_cast<std::size_t>(cols / 2);
      const std::size_t scale_u32_count = (std::size_t(total_rows) * static_cast<std::size_t>(cols / 16)) / 4u;
      std::vector<std::uint8_t> codes_host(code_bytes);
      std::vector<std::uint32_t> scales_host(scale_u32_count, 0u);
      int row_off = 0;
      for (std::size_t i = 0; i < stems.size(); ++i) {
        const TensorView& wv = quant::require_tensor(*st, stems[i] + ".weight", "qwen_image21");
        const TensorView& sv = quant::require_tensor(*st, stems[i] + ".weight_scale", "qwen_image21");
        const std::size_t p_bytes = std::size_t(part_rows[i]) * static_cast<std::size_t>(cols / 2);
        TELA_CHECK(wv.dtype == Dtype::u8 && wv.bytes == p_bytes, "qwen_image21: invalid NVFP4 weight tensor");
        TELA_CHECK(sv.dtype == Dtype::f8_e4m3, "qwen_image21: invalid NVFP4 weight_scale tensor");
        text_encoder::detail::swap_fp4_nibbles(reinterpret_cast<const std::uint8_t*>(wv.data),
                                               codes_host.data() + std::size_t(row_off) * static_cast<std::size_t>(cols / 2),
                                               p_bytes);
        const float ratio = (s2_vals[i] == s2_common || s2_common <= 0.0f) ? 1.0f : (s2_vals[i] / s2_common);
        text_encoder::detail::repack_swizzled_nvfp4_scales(reinterpret_cast<const std::uint8_t*>(sv.data),
                                                           scales_host.data(), part_rows[i], cols, row_off, total_rows,
                                                           ratio);
        row_off += part_rows[i];
      }
      gpu::StreamSyncGuard sg(stream);
      CUDA_CHECK(cudaMemcpyAsync(l.w.codes, codes_host.data(), code_bytes, cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(const_cast<std::uint8_t*>(l.w.block_scale), scales_host.data(),
                                 scale_u32_count * sizeof(std::uint32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(l.w.scale, &s2_common, sizeof(float), cudaMemcpyHostToDevice, stream));
    } else {
    bool all_raw_i8 = (fmt == linear::Format::int8 && !has_fold);
    if (all_raw_i8) {
      for (const std::string& s : stems) {
        if (st->at(s + ".weight").dtype != Dtype::i8) {
          all_raw_i8 = false;
          break;
        }
      }
    }

    if (all_raw_i8) {
      auto* codes_dst = const_cast<std::int8_t*>(reinterpret_cast<const std::int8_t*>(l.w.codes));
      auto* scales_dst = const_cast<float*>(l.w.scale);
      std::size_t row_off = 0;
      for (std::size_t i = 0; i < stems.size(); ++i) {
        quant::verify_convrot_256(*st, stems[i], cols);
        const std::size_t part_elems = std::size_t(part_rows[i]) * std::size_t(cols);
        std::vector<std::int8_t> codes_host(part_elems);
        quant::read_tensor_bytes(*st, stems[i] + ".weight", codes_host.data(), part_elems, "qwen_image21");
        std::vector<float> scales_host(static_cast<std::size_t>(part_rows[i]));
        quant::read_int8_row_scales(*st, stems[i], part_rows[i], scales_host.data());
        gpu::StreamSyncGuard sg(stream);
        CUDA_CHECK(cudaMemcpyAsync(codes_dst + row_off * std::size_t(cols), codes_host.data(), part_elems,
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(scales_dst + row_off, scales_host.data(), scales_host.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
        row_off += static_cast<std::size_t>(part_rows[i]);
      }
    } else {
      const std::size_t fb = has_fold ? lora::factor_bytes(*stack, lora::Apply::fold, lora_key) : 0;
      scratch->ensure(elems, fb);
      std::size_t row_off = 0;
      for (std::size_t i = 0; i < stems.size(); ++i) {
        load_part_to_f32_dev(*st, stems[i], part_rows[i], cols, scratch->w_f32 + row_off * std::size_t(cols),
                             scratch->raw, stream);
        row_off += static_cast<std::size_t>(part_rows[i]);
      }
      if (has_fold) {
        Arena fac_arena;
        fac_arena.resize(fb);
        const auto factors = lora::read_factors(*stack, lora::Apply::fold, lora_key, fac_arena.at(0), stream);
        gpu::StreamSyncGuard sg(stream);
        lora::fold(scratch->w_f32, total_rows, cols, factors, stream, scratch->fold_ws, scratch->fold_ws_bytes);
      }
      if (fmt == linear::Format::int8) {
        linear::int8::quantize_weight(scratch->w_f32, std::nullopt, l.w, stream);
      } else {
        norm::f32_to_bf16(scratch->w_f32, reinterpret_cast<__nv_bfloat16*>(l.w.codes), elems, stream);
      }
      gpu::sync_setup(stream);
    }
    }

    if (has_bias) {
      std::vector<float> b_f32(static_cast<std::size_t>(total_rows));
      std::size_t off = 0;
      for (std::size_t i = 0; i < stems.size(); ++i) {
        read_into(*st, stems[i] + ".bias", b_f32.data() + off, static_cast<std::size_t>(part_rows[i]));
        off += static_cast<std::size_t>(part_rows[i]);
      }
      if (stack && lora::has_bias_entries(*stack, lora::Apply::fold, lora_key)) {
        lora::fold_bias(*stack, lora::Apply::fold, lora_key, b_f32);
      }
      std::vector<__nv_bfloat16> b16(static_cast<std::size_t>(total_rows));
      for (int i = 0; i < total_rows; ++i) b16[static_cast<std::size_t>(i)] = __float2bfloat16_rn(b_f32[static_cast<std::size_t>(i)]);
      gpu::StreamSyncGuard sg(stream);
      CUDA_CHECK(cudaMemcpyAsync(b_dst, b16.data(), b16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    }
    return l;
  }

  nn::Linear linear_one(const std::string& stem, int rows, int cols, const std::string& lora_key, bool allow_int8) {
    const std::string s[1] = {stem};
    const int r[1] = {rows};
    return linear_parts(s, r, cols, lora_key, allow_int8);
  }

  void pack_all(FixedWeights& fixed, std::vector<BlockW>& blocks) {
    const std::string& p = arch.prefix;
    const int h = arch.hidden;
    const int m = arch.mlp_dim;

    fixed.img_in = linear_one(p + "img_in", h, arch.in_channels, "img_in", false);
    fixed.txt_norm_w = norm_req(p + "txt_in.text_norm.weight", arch.context_in_dim);
    fixed.txt_in_1 = linear_one(p + "txt_in.in_layer", h, arch.context_in_dim, "txt_in.in_layer", true);
    fixed.txt_in_2 = linear_one(p + "txt_in.out_layer", h, h, "txt_in.out_layer", true);
    fixed.time_1 = linear_one(p + "time_text_embed.timestep_embedder.linear_1", h, k_time_embed_dim, "", false);
    fixed.time_2 = linear_one(p + "time_text_embed.timestep_embedder.linear_2", h, h, "", false);
    fixed.modulation = linear_one(p + "modulation.1", 4 * h, h, "modulation.1", false);
    fixed.norm_out_lin = linear_one(p + "norm_out.linear", h, h, "norm_out.linear", false);
    fixed.proj_out = linear_one(p + "proj_out", arch.out_channels, h, "proj_out", false);

    blocks.resize(static_cast<std::size_t>(arch.num_layers));
    for (int i = 0; i < arch.num_layers; ++i) {
      BlockW& blk = blocks[static_cast<std::size_t>(i)];
      const std::string b = p + "transformer_blocks." + std::to_string(i) + ".";
      const std::string lk = "transformer_blocks." + std::to_string(i) + ".";
      const std::string qkv_stems[3] = {b + "attn.to_q", b + "attn.to_k", b + "attn.to_v"};
      const int qkv_rows[3] = {h, h, h};
      blk.qkv = linear_parts(qkv_stems, qkv_rows, h, lk + "attn.qkv", true);
      blk.to_out = linear_one(b + "attn.to_out.0", h, h, lk + "attn.to_out", true);
      if (arch.fused_mlp) {
        blk.mlp_gate_up = linear_one(b + "img_mlp.gate_up", 2 * m, h, lk + "img_mlp.gate_up", true);
      } else {
        const std::string mlp_stems[2] = {b + "img_mlp.gate_layer", b + "img_mlp.proj"};
        const int mlp_rows[2] = {m, m};
        blk.mlp_gate_up = linear_parts(mlp_stems, mlp_rows, h, lk + "img_mlp.gate_up", true);
      }
      blk.mlp_out = linear_one(b + "img_mlp.out", h, m, lk + "img_mlp.out", true);
      blk.norm_q = norm_req(b + "attn.norm_q.weight", k_head_dim);
      blk.norm_k = norm_req(b + "attn.norm_k.weight", k_head_dim);
    }
  }
};

}

void QwenImage21Dit::load(std::shared_ptr<const Safetensors> st_owner, const ArchConfig& arch,
                          linear::Format target_format, std::span<const lora::File> lora_files,
                          std::size_t vram_budget_bytes, const std::filesystem::path& spill_dir, cudaStream_t stream) {
  (void)vram_budget_bytes;
  (void)spill_dir;
  TELA_CHECK(st_owner != nullptr, "qwen_image21::QwenImage21Dit::load: null safetensors");
  gpu::DeviceGuard dg(device_);
  release_vram();

  std::optional<lora::Stack> lora_stack;
  std::vector<std::string> branch_keys;
  if (!lora_files.empty()) {
    const std::vector<lora::Linear> linears = build_qwen_lora_linears(arch);
    lora_stack = lora::open(lora_files, linears, lora_policy(arch));
    std::size_t total_branch_bytes = 0;
    for (const lora::Linear& lin : linears) {
      if (lora::has_entries(*lora_stack, lora::Apply::branch, lin.key)) {
        total_branch_bytes = round_up(total_branch_bytes, k_align);
        total_branch_bytes += lora::factor_bytes(*lora_stack, lora::Apply::branch, lin.key);
        branch_keys.push_back(lin.key);
      }
    }
    if (total_branch_bytes > 0) {
      branch_arena_.resize(round_up(total_branch_bytes, k_align));
      branch_tables_.reserve(branch_keys.size());
      std::size_t off = 0;
      for (const std::string& key : branch_keys) {
        off = round_up(off, k_align);
        const std::size_t bytes = lora::factor_bytes(*lora_stack, lora::Apply::branch, key);
        branch_tables_.push_back(lora::read_factors(*lora_stack, lora::Apply::branch, key, branch_arena_.at(off), stream));
        off += bytes;
      }
    }
  }
  const lora::Stack* stack_ptr = lora_stack ? &(*lora_stack) : nullptr;

  const gpu::Facts facts = gpu::read(device_);
  attn_dev_ = gpu::device(facts);
  attn_path_ = (facts.has_fp8 && target_format == linear::Format::int8) ? attn::Path::mma_fp8 : attn::Path::mma_int8_f16;

  WeightPacker measure{st_owner.get(), arch, target_format, stack_ptr, &branch_keys, &branch_tables_, {}, false,
                       nullptr, stream};
  FixedWeights dummy_f{};
  std::vector<BlockW> dummy_b;
  measure.pack_all(dummy_f, dummy_b);

  weights_arena_.resize(measure.bump.bytes());
  BuildScratch scratch;
  WeightPacker pack{st_owner.get(), arch, target_format, stack_ptr, &branch_keys, &branch_tables_,
                    Bump::over(weights_arena_.at(0), weights_arena_.capacity()), true, &scratch, stream};
  pack.pack_all(fixed_, blocks_);

  st_owner_ = std::move(st_owner);
  arch_ = arch;
  format_ = target_format;
  loaded_ = true;
}

}

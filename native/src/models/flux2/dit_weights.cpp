#include "models/flux2/dit.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/pinned_uploader.h"
#include "gpu/profile.h"
#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"
#include "models/common/quantize.h"
#include "models/flux2/lora_policy.h"

#include <algorithm>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::flux2 {
namespace {

constexpr std::size_t k_align = 256;

std::vector<lora::Linear> build_lora_linears(const ArchConfig& arch) {
  std::vector<lora::Linear> out;
  out.reserve(static_cast<std::size_t>(arch.num_layers) * 8u + static_cast<std::size_t>(arch.num_single_layers) * 2u + 9u);
  const int h = arch.hidden;
  const int m = arch.mlp_dim;
  auto add = [&](std::string key, int rows, int cols) {
    out.push_back(lora::Linear{std::move(key), rows, cols, rows, lora::BranchKind::kernel, false});
  };
  add("img_in", h, arch.in_channels);
  add("txt_in", h, arch.joint_attention_dim);
  add("time_in.in_layer", h, k_time_embed_dim);
  add("time_in.out_layer", h, h);
  add("double_stream_modulation_img.lin", 6 * h, h);
  add("double_stream_modulation_txt.lin", 6 * h, h);
  add("single_stream_modulation.lin", 3 * h, h);
  add("final_layer.adaLN_modulation.1", 2 * h, h);
  add("final_layer.linear", arch.out_channels, h);
  for (int i = 0; i < arch.num_layers; ++i) {
    const std::string p = "double_blocks." + std::to_string(i) + ".";
    add(p + "img_attn.qkv", 3 * h, h);
    add(p + "img_attn.proj", h, h);
    add(p + "img_mlp.0", 2 * m, h);
    add(p + "img_mlp.2", h, m);
    add(p + "txt_attn.qkv", 3 * h, h);
    add(p + "txt_attn.proj", h, h);
    add(p + "txt_mlp.0", 2 * m, h);
    add(p + "txt_mlp.2", h, m);
  }
  for (int i = 0; i < arch.num_single_layers; ++i) {
    const std::string p = "single_blocks." + std::to_string(i) + ".";
    add(p + "linear1", 3 * h + 2 * m, h);
    add(p + "linear2", h, h + m);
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
  const TensorView& tv = quant::require_tensor(st, w_key, "flux2");
  const std::size_t elems = std::size_t(rows) * std::size_t(cols);
  if (tv.dtype == Dtype::i8) {
    quant::verify_convrot_256(st, stem, cols);
    std::vector<float> scales(static_cast<std::size_t>(rows));
    quant::read_int8_row_scales(st, stem, rows, scales.data());
    auto* codes_dev = reinterpret_cast<std::int8_t*>(raw_tmp);
    auto* scales_dev = reinterpret_cast<float*>(raw_tmp + round_up(elems, k_align));
    std::vector<std::int8_t> codes_host(elems);
    quant::read_tensor_bytes(st, w_key, codes_host.data(), elems, "flux2");
    {
      gpu::StreamSyncGuard sg(stream);
      CUDA_CHECK(cudaMemcpyAsync(codes_dev, codes_host.data(), elems, cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(scales_dev, scales.data(), scales.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    }
    linear::Weight w{};
    w.codes = codes_dev;
    w.scale = scales_dev;
    w.rows = rows;
    w.cols = cols;
    linear::int8::dequantize_weight(w, dst_f32, stream);
  } else {
    std::vector<float> host_f32(elems);
    read_into(st, w_key, host_f32.data(), elems);
    gpu::StreamSyncGuard sg(stream);
    CUDA_CHECK(cudaMemcpyAsync(dst_f32, host_f32.data(), elems * sizeof(float), cudaMemcpyHostToDevice, stream));
  }
}

std::vector<__nv_bfloat16> read_bf16_vec(const Safetensors& st, const std::string& key, std::size_t elems) {
  const TensorView& tv = quant::require_tensor(st, key, "flux2");
  std::vector<__nv_bfloat16> out(elems);
  if (tv.dtype == Dtype::bf16) {
    quant::read_tensor_bytes(st, key, out.data(), elems * sizeof(__nv_bfloat16), "flux2");
    return out;
  }
  std::vector<float> f32(elems);
  read_into(st, key, f32.data(), elems);
  for (std::size_t i = 0; i < elems; ++i) out[i] = __float2bfloat16_rn(f32[i]);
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

  std::span<const lora::Factors> find_branch(std::string_view key) const noexcept {
    if (!branch_keys || !branch_tables) return {};
    for (std::size_t i = 0; i < branch_keys->size(); ++i) {
      if ((*branch_keys)[i] == key) return (*branch_tables)[i];
    }
    return {};
  }

  linear::Format pick_fmt(const std::string& probe_stem, int cols, bool allow_int8) const {
    const std::string w_key = probe_stem + ".weight";
    const bool raw_i8 = st->has(w_key) && st->at(w_key).dtype == Dtype::i8;
    if (allow_int8 && (raw_i8 || target_fmt == linear::Format::int8) && (cols % 256) == 0) {
      return linear::Format::int8;
    }
    return linear::Format::bf16;
  }

  const __nv_bfloat16* norm_opt(const std::string& key, int cols) {
    std::string resolved = key;
    if (!st->has(resolved) && resolved.ends_with(".scale")) {
      resolved.replace(resolved.size() - 6u, 6u, ".weight");
    }
    if (!st->has(resolved)) return nullptr;
    __nv_bfloat16* dst = bump.alloc<__nv_bfloat16>(static_cast<std::size_t>(cols));
    if (record) {
      const auto vec = read_bf16_vec(*st, resolved, static_cast<std::size_t>(cols));
      gpu::StreamSyncGuard sg(stream);
      CUDA_CHECK(cudaMemcpyAsync(dst, vec.data(), vec.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    }
    return dst;
  }

  nn::Linear linear_parts(std::span<const std::string> stems, std::span<const int> part_rows, int cols,
                          const std::string& lora_key, bool allow_int8, bool flip_halves = false) {
    int total_rows = 0;
    for (int r : part_rows) total_rows += r;
    const linear::Format fmt = pick_fmt(stems[0], cols, allow_int8);

    nn::Linear l{};
    l.format = fmt;
    l.w.rows = total_rows;
    l.w.cols = cols;
    l.branch = find_branch(lora_key);
    const std::size_t elems = std::size_t(total_rows) * std::size_t(cols);
    if (fmt == linear::Format::int8) {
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
    const bool raw_i8 = st->at(stems[0] + ".weight").dtype == Dtype::i8;
    if (fmt == linear::Format::int8 && raw_i8 && !has_fold && stems.size() == 1 && !flip_halves) {
      quant::verify_convrot_256(*st, stems[0], cols);
      std::vector<std::int8_t> codes_host(elems);
      std::vector<float> scales_host(static_cast<std::size_t>(total_rows));
      quant::read_tensor_bytes(*st, stems[0] + ".weight", codes_host.data(), elems, "flux2");
      quant::read_int8_row_scales(*st, stems[0], total_rows, scales_host.data());
      gpu::StreamSyncGuard sg(stream);
      CUDA_CHECK(cudaMemcpyAsync(l.w.codes, codes_host.data(), elems, cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(l.w.scale, scales_host.data(), scales_host.size() * sizeof(float),
                                 cudaMemcpyHostToDevice, stream));
    } else if (fmt == linear::Format::bf16 && !raw_i8 && !has_fold && !flip_halves) {
      std::size_t dst_off = 0;
      for (std::size_t i = 0; i < stems.size(); ++i) {
        const std::size_t pe = std::size_t(part_rows[i]) * std::size_t(cols);
        const auto vec = read_bf16_vec(*st, stems[i] + ".weight", pe);
        gpu::StreamSyncGuard sg(stream);
        CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<__nv_bfloat16*>(l.w.codes) + dst_off, vec.data(),
                                   pe * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        dst_off += pe;
      }
    } else {
      const std::size_t fbytes = has_fold ? lora::factor_bytes(*stack, lora::Apply::fold, lora_key) : 0;
      scratch->ensure(elems, fbytes);
      std::size_t row_off = 0;
      for (std::size_t i = 0; i < stems.size(); ++i) {
        load_part_to_f32_dev(*st, stems[i], part_rows[i], cols, scratch->w_f32 + row_off * std::size_t(cols),
                             scratch->raw, stream);
        row_off += static_cast<std::size_t>(part_rows[i]);
      }
      if (flip_halves) {
        const std::size_t half = elems / 2;
        CUDA_CHECK(cudaMemcpyAsync(scratch->raw, scratch->w_f32, half * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(scratch->w_f32, scratch->w_f32 + half, half * sizeof(float), cudaMemcpyDeviceToDevice,
                                   stream));
        CUDA_CHECK(cudaMemcpyAsync(scratch->w_f32 + half, scratch->raw, half * sizeof(float), cudaMemcpyDeviceToDevice,
                                   stream));
      }
      if (has_fold) {
        Arena fac_arena;
        fac_arena.resize(fbytes);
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

    if (has_bias) {
      std::vector<float> b_f32(static_cast<std::size_t>(total_rows));
      std::size_t off = 0;
      for (std::size_t i = 0; i < stems.size(); ++i) {
        read_into(*st, stems[i] + ".bias", b_f32.data() + off, static_cast<std::size_t>(part_rows[i]));
        off += static_cast<std::size_t>(part_rows[i]);
      }
      if (flip_halves) {
        const std::size_t half = static_cast<std::size_t>(total_rows) / 2;
        std::rotate(b_f32.begin(), b_f32.begin() + static_cast<std::ptrdiff_t>(half), b_f32.end());
      }
      if (stack && lora::has_bias_entries(*stack, lora::Apply::fold, lora_key)) {
        lora::fold_bias(*stack, lora::Apply::fold, lora_key, b_f32);
      }
      std::vector<__nv_bfloat16> b_bf16(static_cast<std::size_t>(total_rows));
      for (int i = 0; i < total_rows; ++i) b_bf16[static_cast<std::size_t>(i)] = __float2bfloat16_rn(b_f32[static_cast<std::size_t>(i)]);
      gpu::StreamSyncGuard sg(stream);
      CUDA_CHECK(cudaMemcpyAsync(b_dst, b_bf16.data(), b_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice,
                                 stream));
    }
    return l;
  }

  nn::Linear linear_one(const std::string& stem, int rows, int cols, const std::string& lora_key, bool allow_int8,
                        bool flip_halves = false) {
    const std::string s_arr[1] = {stem};
    const int r_arr[1] = {rows};
    return linear_parts(s_arr, r_arr, cols, lora_key, allow_int8, flip_halves);
  }

  void pack_all(FixedWeights& fixed, std::vector<DoubleBlockW>& doubles, std::vector<SingleBlockW>& singles) {
    const std::string& p = arch.prefix;
    const int h = arch.hidden;
    const int m = arch.mlp_dim;
    const bool d = arch.is_diffusers;

    fixed.img_in = linear_one(p + (d ? "x_embedder" : "img_in"), h, arch.in_channels, "img_in", false);
    fixed.txt_in = linear_one(p + (d ? "context_embedder" : "txt_in"), h, arch.joint_attention_dim, "txt_in", false);
    fixed.time_in_1 = linear_one(p + (d ? "time_guidance_embed.timestep_embedder.linear_1" : "time_in.in_layer"), h,
                                 k_time_embed_dim, "time_in.in_layer", false);
    fixed.time_in_2 = linear_one(p + (d ? "time_guidance_embed.timestep_embedder.linear_2" : "time_in.out_layer"), h, h,
                                 "time_in.out_layer", false);
    fixed.mod_double_img =
        linear_one(p + (d ? "double_stream_modulation_img.linear" : "double_stream_modulation_img.lin"), 6 * h, h,
                   "double_stream_modulation_img.lin", false);
    fixed.mod_double_txt =
        linear_one(p + (d ? "double_stream_modulation_txt.linear" : "double_stream_modulation_txt.lin"), 6 * h, h,
                   "double_stream_modulation_txt.lin", false);
    fixed.mod_single = linear_one(p + (d ? "single_stream_modulation.linear" : "single_stream_modulation.lin"), 3 * h,
                                  h, "single_stream_modulation.lin", false);
    fixed.final_mod = linear_one(p + (d ? "norm_out.linear" : "final_layer.adaLN_modulation.1"), 2 * h, h,
                                 "final_layer.adaLN_modulation.1", false, d);
    fixed.final_linear =
        linear_one(p + (d ? "proj_out" : "final_layer.linear"), arch.out_channels, h, "final_layer.linear", false);

    doubles.resize(static_cast<std::size_t>(arch.num_layers));
    for (int i = 0; i < arch.num_layers; ++i) {
      DoubleBlockW& blk = doubles[static_cast<std::size_t>(i)];
      const std::string b = p + (d ? "transformer_blocks." : "double_blocks.") + std::to_string(i) + ".";
      const std::string lk = "double_blocks." + std::to_string(i) + ".";
      if (d) {
        const std::string iq[3] = {b + "attn.to_q", b + "attn.to_k", b + "attn.to_v"};
        const std::string tq[3] = {b + "attn.add_q_proj", b + "attn.add_k_proj", b + "attn.add_v_proj"};
        const int hr[3] = {h, h, h};
        blk.img_qkv = linear_parts(iq, hr, h, lk + "img_attn.qkv", true);
        blk.img_proj = linear_one(b + "attn.to_out.0", h, h, lk + "img_attn.proj", true);
        blk.img_mlp_in = linear_one(b + "ff.linear_in", 2 * m, h, lk + "img_mlp.0", true);
        blk.img_mlp_out = linear_one(b + "ff.linear_out", h, m, lk + "img_mlp.2", true);
        blk.txt_qkv = linear_parts(tq, hr, h, lk + "txt_attn.qkv", true);
        blk.txt_proj = linear_one(b + "attn.to_add_out", h, h, lk + "txt_attn.proj", true);
        blk.txt_mlp_in = linear_one(b + "ff_context.linear_in", 2 * m, h, lk + "txt_mlp.0", true);
        blk.txt_mlp_out = linear_one(b + "ff_context.linear_out", h, m, lk + "txt_mlp.2", true);
        blk.img_q_norm = norm_opt(b + "attn.norm_q.weight", k_head_dim);
        blk.img_k_norm = norm_opt(b + "attn.norm_k.weight", k_head_dim);
        blk.txt_q_norm = norm_opt(b + "attn.norm_added_q.weight", k_head_dim);
        blk.txt_k_norm = norm_opt(b + "attn.norm_added_k.weight", k_head_dim);
      } else {
        blk.img_qkv = linear_one(b + "img_attn.qkv", 3 * h, h, lk + "img_attn.qkv", true);
        blk.img_proj = linear_one(b + "img_attn.proj", h, h, lk + "img_attn.proj", true);
        blk.img_mlp_in = linear_one(b + "img_mlp.0", 2 * m, h, lk + "img_mlp.0", true);
        blk.img_mlp_out = linear_one(b + "img_mlp.2", h, m, lk + "img_mlp.2", true);
        blk.txt_qkv = linear_one(b + "txt_attn.qkv", 3 * h, h, lk + "txt_attn.qkv", true);
        blk.txt_proj = linear_one(b + "txt_attn.proj", h, h, lk + "txt_attn.proj", true);
        blk.txt_mlp_in = linear_one(b + "txt_mlp.0", 2 * m, h, lk + "txt_mlp.0", true);
        blk.txt_mlp_out = linear_one(b + "txt_mlp.2", h, m, lk + "txt_mlp.2", true);
        blk.img_q_norm = norm_opt(b + "img_attn.norm.query_norm.scale", k_head_dim);
        blk.img_k_norm = norm_opt(b + "img_attn.norm.key_norm.scale", k_head_dim);
        blk.txt_q_norm = norm_opt(b + "txt_attn.norm.query_norm.scale", k_head_dim);
        blk.txt_k_norm = norm_opt(b + "txt_attn.norm.key_norm.scale", k_head_dim);
      }
    }

    singles.resize(static_cast<std::size_t>(arch.num_single_layers));
    for (int i = 0; i < arch.num_single_layers; ++i) {
      SingleBlockW& blk = singles[static_cast<std::size_t>(i)];
      const std::string b = p + (d ? "single_transformer_blocks." : "single_blocks.") + std::to_string(i) + ".";
      const std::string lk = "single_blocks." + std::to_string(i) + ".";
      if (d) {
        blk.linear1 = linear_one(b + "attn.to_qkv_mlp_proj", 3 * h + 2 * m, h, lk + "linear1", true);
        blk.linear2 = linear_one(b + "attn.to_out", h, h + m, lk + "linear2", true);
        blk.q_norm = norm_opt(b + "attn.norm_q.weight", k_head_dim);
        blk.k_norm = norm_opt(b + "attn.norm_k.weight", k_head_dim);
      } else {
        blk.linear1 = linear_one(b + "linear1", 3 * h + 2 * m, h, lk + "linear1", true);
        blk.linear2 = linear_one(b + "linear2", h, h + m, lk + "linear2", true);
        blk.q_norm = norm_opt(b + "norm.query_norm.scale", k_head_dim);
        blk.k_norm = norm_opt(b + "norm.key_norm.scale", k_head_dim);
      }
    }
  }
};

}

void Flux2Dit::load(std::shared_ptr<const Safetensors> st_owner, const ArchConfig& arch, linear::Format target_format,
                    std::span<const lora::File> lora_files, std::size_t vram_budget_bytes,
                    const std::filesystem::path& spill_dir, cudaStream_t stream) {
  (void)vram_budget_bytes;
  (void)spill_dir;
  TELA_CHECK(st_owner != nullptr, "flux2::Flux2Dit::load: null safetensors");
  gpu::DeviceGuard dg(device_);
  release_vram();

  std::optional<lora::Stack> lora_stack;
  std::vector<std::string> branch_keys;
  if (!lora_files.empty()) {
    const std::vector<lora::Linear> linears = build_lora_linears(arch);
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

  WeightPacker measure{st_owner.get(), arch, target_format, stack_ptr, &branch_keys, &branch_tables_, {}, false, nullptr,
                       stream};
  FixedWeights dummy_f{};
  std::vector<DoubleBlockW> dummy_d;
  std::vector<SingleBlockW> dummy_s;
  measure.pack_all(dummy_f, dummy_d, dummy_s);

  weights_arena_.resize(measure.bump.bytes());
  BuildScratch scratch;
  WeightPacker pack{st_owner.get(), arch, target_format, stack_ptr, &branch_keys, &branch_tables_,
                    Bump::over(weights_arena_.at(0), weights_arena_.capacity()), true, &scratch, stream};
  pack.pack_all(fixed_, double_blocks_, single_blocks_);

  st_owner_ = std::move(st_owner);
  arch_ = arch;
  format_ = target_format;
  loaded_ = true;
}

}

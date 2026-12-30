#pragma once

#include "core/arena.h"
#include "core/safetensors.h"
#include "kernels/attn/attn.h"
#include "kernels/linear/linear.h"
#include "lora/lora.h"
#include "models/qwen_image21/config.h"
#include "nn/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace tela::models::qwen_image21 {

struct Segment {
  int start = 0;
  int len = 0;
  bool causal = false;
};

struct Rope3DTable {
  std::vector<float> cos;
  std::vector<float> sin;
  std::vector<Segment> segments;
  int prefix_tokens = 0;
  int total_tokens = 0;
  int half_dim = k_head_dim / 2;
};

Rope3DTable build_3d_rope_table(int l_text, std::span<const int> image_slots,
                                std::span<const std::pair<int, int>> ref_grids, int grid_h, int grid_w);

struct CondSpec {
  const __nv_bfloat16* text_features_host = nullptr;
  int l_text = 0;
  std::span<const int> image_slots{};
  std::span<const std::vector<__nv_bfloat16>> ref_tokens_host{};
  std::span<const std::pair<int, int>> ref_grids{};
  int grid_h = 0;
  int grid_w = 0;
};

struct BlockW {
  nn::Linear qkv{};
  nn::Linear to_out{};
  nn::Linear mlp_gate_up{};
  nn::Linear mlp_out{};
  const __nv_bfloat16* norm_q = nullptr;
  const __nv_bfloat16* norm_k = nullptr;
};

struct FixedWeights {
  nn::Linear img_in{};
  const __nv_bfloat16* txt_norm_w = nullptr;
  nn::Linear txt_in_1{};
  nn::Linear txt_in_2{};
  nn::Linear time_1{};
  nn::Linear time_2{};
  nn::Linear modulation{};
  nn::Linear norm_out_lin{};
  nn::Linear proj_out{};
};

class QwenImage21Dit {
 public:
  QwenImage21Dit() noexcept = default;
  ~QwenImage21Dit() noexcept { release_vram(); }
  QwenImage21Dit(const QwenImage21Dit&) = delete;
  QwenImage21Dit& operator=(const QwenImage21Dit&) = delete;

  void set_device(int device) noexcept { device_ = device; }
  void set_cancel_flag(const std::atomic<bool>* flag) noexcept { cancel_flag_ = flag; }

  void load(std::shared_ptr<const Safetensors> st_owner, const ArchConfig& arch, linear::Format target_format,
            std::span<const lora::File> lora_files, std::size_t vram_budget_bytes,
            const std::filesystem::path& spill_dir, cudaStream_t stream);
  void release_scratch() noexcept;
  bool free_vram(cudaStream_t stream);
  void release_vram() noexcept;

  void prepare(const CondSpec& cond, cudaStream_t stream);
  void evaluate(const float* z_chw_dev, float timestep, __nv_bfloat16* v_chw_out_dev, cudaStream_t stream);

  bool is_loaded() const noexcept { return loaded_; }
  const ArchConfig& arch() const noexcept { return arch_; }
  linear::Format format() const noexcept { return format_; }
  std::size_t vram_mapped_bytes() const noexcept {
    return weights_arena_.capacity() + branch_arena_.capacity() + cond_arena_.capacity() + scratch_.capacity();
  }

 private:
  void run_target_forward(nn::Ctx& c, const float* z_chw_dev, float timestep, __nv_bfloat16* v_chw_out_dev);

  int device_ = 0;
  const std::atomic<bool>* cancel_flag_ = nullptr;
  bool loaded_ = false;
  ArchConfig arch_{};
  linear::Format format_ = linear::Format::bf16;
  attn::Device attn_dev_{};
  attn::Path attn_path_ = attn::Path::mma_int8_f16;
  std::shared_ptr<const Safetensors> st_owner_;

  Arena weights_arena_;
  Arena branch_arena_;
  std::vector<std::vector<lora::Factors>> branch_tables_;
  FixedWeights fixed_{};
  std::vector<BlockW> blocks_;

  Arena cond_arena_;
  Arena scratch_;
  const __nv_bfloat16* prefix_k_dev_ = nullptr;
  const __nv_bfloat16* prefix_v_dev_ = nullptr;
  const float* rope_cos_dev_ = nullptr;
  const float* rope_sin_dev_ = nullptr;

  int prepared_prefix_ = 0;
  int prepared_grid_h_ = 0;
  int prepared_grid_w_ = 0;
};

}

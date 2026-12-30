#pragma once

#include "core/arena.h"
#include "core/safetensors.h"
#include "kernels/attn/attn.h"
#include "kernels/linear/linear.h"
#include "lora/lora.h"
#include "models/flux2/config.h"
#include "nn/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace tela::models::flux2 {

struct RopeTable {
  std::vector<float> cos;
  std::vector<float> sin;
  int total_tokens = 0;
  int half_dim = k_head_dim / 2;
};

RopeTable build_4d_rope_table(int l_text, int grid_h, int grid_w,
                              std::span<const std::pair<int, int>> ref_grids);

struct CondSpec {
  const __nv_bfloat16* text_features_host = nullptr;
  int l_text = 0;
  const __nv_bfloat16* ref_tokens_host = nullptr;
  int l_ref = 0;
  std::span<const std::pair<int, int>> ref_grids{};
  int grid_h = 0;
  int grid_w = 0;
};

struct DoubleBlockW {
  nn::Linear img_qkv{};
  nn::Linear img_proj{};
  nn::Linear img_mlp_in{};
  nn::Linear img_mlp_out{};
  nn::Linear txt_qkv{};
  nn::Linear txt_proj{};
  nn::Linear txt_mlp_in{};
  nn::Linear txt_mlp_out{};
  const __nv_bfloat16* img_q_norm = nullptr;
  const __nv_bfloat16* img_k_norm = nullptr;
  const __nv_bfloat16* txt_q_norm = nullptr;
  const __nv_bfloat16* txt_k_norm = nullptr;
};

struct SingleBlockW {
  nn::Linear linear1{};
  nn::Linear linear2{};
  const __nv_bfloat16* q_norm = nullptr;
  const __nv_bfloat16* k_norm = nullptr;
};

struct FixedWeights {
  nn::Linear img_in{};
  nn::Linear txt_in{};
  nn::Linear time_in_1{};
  nn::Linear time_in_2{};
  nn::Linear mod_double_img{};
  nn::Linear mod_double_txt{};
  nn::Linear mod_single{};
  nn::Linear final_mod{};
  nn::Linear final_linear{};
};

class Flux2Dit {
 public:
  Flux2Dit() noexcept = default;
  ~Flux2Dit() noexcept;
  Flux2Dit(const Flux2Dit&) = delete;
  Flux2Dit& operator=(const Flux2Dit&) = delete;

  void set_device(int device) noexcept { device_ = device; }
  void set_cancel_flag(const std::atomic<bool>* flag) noexcept { cancel_flag_ = flag; }

  void load(std::shared_ptr<const Safetensors> st_owner, const ArchConfig& arch, linear::Format target_format,
            std::span<const lora::File> lora_files, std::size_t vram_budget_bytes,
            const std::filesystem::path& spill_dir, cudaStream_t stream);
  void release_scratch() noexcept;
  bool free_vram(cudaStream_t stream);
  void release_vram() noexcept;

  void prepare(const CondSpec& cond, cudaStream_t stream);
  void evaluate(const float* z_dev, float timestep, __nv_bfloat16* v_out_dev, cudaStream_t stream);

  bool is_loaded() const noexcept { return loaded_; }
  const ArchConfig& arch() const noexcept { return arch_; }
  linear::Format format() const noexcept { return format_; }
  std::size_t vram_mapped_bytes() const noexcept {
    return weights_arena_.capacity() + branch_arena_.capacity() + cond_arena_.capacity() + scratch_.capacity();
  }

 private:
  void run_forward(nn::Ctx& c, const float* z_dev, const __nv_bfloat16* t_emb_dev, __nv_bfloat16* v_out_dev);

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
  std::vector<DoubleBlockW> double_blocks_;
  std::vector<SingleBlockW> single_blocks_;

  Arena cond_arena_;
  Arena scratch_;
  const __nv_bfloat16* txt_cond_dev_ = nullptr;
  const __nv_bfloat16* ref_cond_dev_ = nullptr;
  const float* rope_cos_dev_ = nullptr;
  const float* rope_sin_dev_ = nullptr;

  int prepared_l_text_ = 0;
  int prepared_l_img_ = 0;
  int prepared_l_ref_ = 0;
};

}

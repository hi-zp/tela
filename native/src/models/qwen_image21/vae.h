#pragma once

#include "core/arena.h"
#include "core/safetensors.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tela::models::qwen_image21 {

struct VaeConvW {
  const __nv_bfloat16* w = nullptr;
  const float* b = nullptr;
  const __nv_bfloat16* b_bf16 = nullptr;
  int c_out = 0;
  int c_in = 0;
  int k = 1;
};

struct VaeResBlockW {
  const float* gamma1 = nullptr;
  VaeConvW conv1{};
  const float* gamma2 = nullptr;
  VaeConvW conv2{};
  bool has_shortcut = false;
  VaeConvW shortcut{};
};

struct VaeMidAttnW {
  const float* gamma = nullptr;
  VaeConvW to_qkv{};
  VaeConvW proj{};
};

struct VaeUpStageW {
  std::array<VaeResBlockW, 3> blocks{};
  bool has_upsample = false;
  VaeConvW upsample{};
  int in_c = 0;
  int out_c = 0;
  int factor_t = 1;
};

struct VaeDownStageW {
  std::array<VaeResBlockW, 2> blocks{};
  bool has_downsample = false;
  VaeConvW downsample{};
  int in_c = 0;
  int out_c = 0;
  int factor_t = 1;
};

struct VaeDecoderW {
  VaeConvW conv2{};
  VaeConvW conv1{};
  VaeResBlockW mid_block1{};
  VaeMidAttnW mid_attn{};
  VaeResBlockW mid_block2{};
  std::array<VaeUpStageW, 5> up{};
  const float* head_gamma = nullptr;
  VaeConvW head_conv{};
};

struct VaeEncoderW {
  VaeConvW conv1{};
  std::array<VaeDownStageW, 5> down{};
  VaeResBlockW mid_block1{};
  VaeMidAttnW mid_attn{};
  VaeResBlockW mid_block2{};
  const float* head_gamma = nullptr;
  VaeConvW head_conv{};
  VaeConvW quant_conv{};
};

class AutoEncoder {
 public:
  AutoEncoder() noexcept = default;
  ~AutoEncoder() noexcept { release_vram(); }
  AutoEncoder(const AutoEncoder&) = delete;
  AutoEncoder& operator=(const AutoEncoder&) = delete;

  void set_device(int device) noexcept { device_ = device; }
  void set_cancel_flag(const std::atomic<bool>* flag) noexcept { cancel_flag_ = flag; }

  void load_decoder(const Safetensors& st, cudaStream_t stream);
  void load_encoder(const Safetensors& st, cudaStream_t stream);
  void release_decoder() noexcept;
  void release_encoder() noexcept;
  void release_vram() noexcept;

  std::size_t vram_bytes() const noexcept {
    return dec_arena_.capacity() + enc_arena_.capacity() + scratch_.capacity();
  }

  std::vector<std::uint8_t> decode(const float* z_chw, int lat_h, int lat_w, cudaStream_t stream);
  std::vector<float> encode(const std::uint8_t* rgb, int height, int width, cudaStream_t stream);

 private:
  int device_ = 0;
  const std::atomic<bool>* cancel_flag_ = nullptr;
  int enc_dim_ = 96;
  int dec_dim_ = 144;
  bool dec_loaded_ = false;
  bool enc_loaded_ = false;
  Arena dec_arena_;
  Arena enc_arena_;
  Arena scratch_;
  VaeDecoderW dec_{};
  VaeEncoderW enc_{};
};

}

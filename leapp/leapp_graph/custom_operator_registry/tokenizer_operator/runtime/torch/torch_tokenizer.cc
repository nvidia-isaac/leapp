// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/library.h>
#include <cstring>
#include <memory>

extern "C" {
struct TokenBatch { int64_t rows, width; const int64_t* data; };
const char* leapp_text_error();
TokenBatch* leapp_tokenize_config(const uint8_t*, size_t, const uint8_t*,
                                  const int64_t*, size_t, size_t, bool);
void leapp_token_batch_destroy(TokenBatch*);
}

namespace {
std::tuple<at::Tensor, at::Tensor, at::Tensor> tokenize(
    const at::Tensor& data, const at::Tensor& lengths,
    const std::string& configuration, bool special) {
  TORCH_CHECK(data.device().is_cpu() && lengths.device().is_cpu(), "Tokenizer requires CPU tensors");
  TORCH_CHECK(data.scalar_type() == at::kByte && data.dim() == 2 &&
              lengths.scalar_type() == at::kLong && lengths.dim() == 1 &&
              data.size(0) == lengths.size(0) && data.size(0) > 0 && data.size(1) > 0,
              "Expected uint8[batch, capacity] bytes and int64[batch] lengths");
  const auto bytes = data.contiguous(), sizes = lengths.contiguous();
  std::unique_ptr<TokenBatch, decltype(&leapp_token_batch_destroy)> result(
      leapp_tokenize_config(reinterpret_cast<const uint8_t*>(configuration.data()),
                            configuration.size(), bytes.data_ptr<uint8_t>(),
                            sizes.data_ptr<int64_t>(), data.size(0), data.size(1), special),
      leapp_token_batch_destroy);
  TORCH_CHECK(result, leapp_text_error());
  auto copy = [&](int64_t index) {
    auto output = at::empty({result->rows, result->width}, at::TensorOptions().dtype(at::kLong));
    if (output.numel()) {
      std::memcpy(output.data_ptr<int64_t>(), result->data + index * output.numel(),
                  output.nbytes());
    }
    return output;
  };
  return {copy(0), copy(1), copy(2)};
}

// The engine reads host memory, so CUDA inputs and outputs are copied around it.
std::tuple<at::Tensor, at::Tensor, at::Tensor> tokenize_cuda(
    const at::Tensor& data, const at::Tensor& lengths,
    const std::string& configuration, bool special) {
  TORCH_CHECK(data.device() == lengths.device(), "Tokenizer inputs must share a device");
  auto [ids, mask, types] = tokenize(data.cpu(), lengths.cpu(), configuration, special);
  return {ids.to(data.device()), mask.to(data.device()), types.to(data.device())};
}

// LEAPP's Python defines the schema first so capture needs no native runtime.
// Define it here only for hosts that load this library without LEAPP.
const auto schema = [] {
  if (c10::Dispatcher::singleton().findSchema({"leapp_text::tokenize", ""})) {
    return std::unique_ptr<torch::Library>();
  }
  auto library = std::make_unique<torch::Library>(
      torch::Library::FRAGMENT, "leapp_text", std::nullopt, __FILE__, __LINE__);
  library->def("tokenize(Tensor data, Tensor lengths, str configuration, "
               "bool special=True) -> (Tensor, Tensor, Tensor)");
  return library;
}();
}  // namespace

TORCH_LIBRARY_IMPL(leapp_text, CPU, m) { m.impl("tokenize", tokenize); }
TORCH_LIBRARY_IMPL(leapp_text, CUDA, m) { m.impl("tokenize", tokenize_cuda); }

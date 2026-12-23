#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "../load_tensors/tensor_load.h"
#include "../layer_operations/embedding.cuh"

inline void test_embedding(const TensorMap& tensor_info) {
  // test vector // shd add a system to parse this from .json
  // TODO: make a simple template function to cudaMalloc and cudaMemcpy anything
  std::vector<uint32_t> token_ids = {35808, 1978}; // Hello There
  uint32_t seq_len = static_cast<uint32_t>(token_ids.size());

  uint32_t* d_token_ids = nullptr;
  CUDA_CHECK(cudaMalloc(&d_token_ids, seq_len * sizeof(uint32_t)));
  CUDA_CHECK(cudaMemcpy(d_token_ids, token_ids.data(),
                        seq_len * sizeof(uint32_t), cudaMemcpyHostToDevice));

  const auto& embed_weights = tensor_info.at("token_embd.weight"); // use .at to get error msgs
  uint32_t hidden_dim = static_cast<uint32_t>(embed_weights.dimensions[0]);

  __half* d_token = nullptr;
  size_t token_hidden_size = static_cast<size_t>(seq_len) * hidden_dim * sizeof(__half);
  CUDA_CHECK(cudaMalloc(&d_token, token_hidden_size));

  launch_embedding(embed_weights, d_token_ids, seq_len, d_token);
  std::cout << "===embedding finished===\n";

  std::vector<__half> h_token_vec(static_cast<size_t>(seq_len) * hidden_dim);
  CUDA_CHECK(cudaMemcpy(h_token_vec.data(), d_token, token_hidden_size,
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaDeviceSynchronize());

  CUDA_CHECK(cudaFree(d_token_ids));
  CUDA_CHECK(cudaFree(d_token));

  // checking the results
  // TODO: make a simple helper function for verification next time so reading th e.json and all 
  std::string verification_file = "verification/model_embed_tokens_out.bin";
  std::ifstream token_vec_file(verification_file, std::ios::binary);
  if (!token_vec_file) {
    std::cerr << "Failed to open " << verification_file << "\n";
    return;
  }

  std::vector<float> verifier_token_vec(static_cast<size_t>(seq_len) * hidden_dim);
  token_vec_file.read(reinterpret_cast<char*>(verifier_token_vec.data()),
                      verifier_token_vec.size() * sizeof(float));

  std::cout << "\nVerification returned:\n";
  for (int i = 0; i < 5; i++) {
    std::cout << verifier_token_vec[i] << ",";
  }
  std::cout << "\nGPU embedding returned:\n";
  for (int i = 0; i < 5; i++) {
    std::cout << __half2float(h_token_vec[i]) << ",";
  }

  float max_err = 0.0f;
  for (size_t i = 0; i < verifier_token_vec.size(); ++i) {
    float err = std::fabs(verifier_token_vec[i] - __half2float(h_token_vec[i]));
    max_err = std::max(max_err, err);
  }
  std::cout << "\nmax_abs_err throughout: " << max_err << "\n";
}

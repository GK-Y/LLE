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
#include "../layer_operations/RMSnorm.cuh"


//test parameters
constexpr const uint32_t seq_len = 2; // Hello There -> [35808, 1978]


template<typename dtype = float>
dtype* load_test_input2device(std::string input_bin,int buffer){
  std::ifstream file(input_bin, std::ios::binary);
  if (!file) {
    std::cerr << "Failed to open " << input_bin << "\n";
    exit(1);
  }
  //read the input tensor (always stored as float32 on disk)
  std::vector<float> raw(static_cast<size_t>(buffer));
  file.read(reinterpret_cast<char*>(raw.data()), buffer * sizeof(float));

  std::vector<dtype> input_vec(static_cast<size_t>(buffer));
  for (size_t i = 0; i < raw.size(); ++i) {
    input_vec[i] = static_cast<dtype>(raw[i]);
  }

  //load this into gpu
  dtype* tensor_ip = nullptr;
  CUDA_CHECK(cudaMalloc(&tensor_ip, buffer * sizeof(dtype)));
  CUDA_CHECK(cudaMemcpy(tensor_ip, input_vec.data(), buffer * sizeof(dtype), cudaMemcpyHostToDevice));

  return tensor_ip;
}

template<typename dtype = float>
void verify_tensors(std::string out_bin, int buffer, dtype* d_tensor){
  //read the expected ouput
  std::ifstream file(out_bin, std::ios::binary);
  if (!file) {
    std::cerr << "Failed to open " << out_bin << "\n";
    return;
  }

  std::vector<float> op_vec(static_cast<size_t>(buffer));
  file.read(reinterpret_cast<char*>(op_vec.data()),
            op_vec.size() * sizeof(float));


  //load the result device2host
  std::vector<dtype> h_tensor(static_cast<size_t>(buffer));
  CUDA_CHECK(cudaMemcpy(h_tensor.data(), d_tensor, buffer * sizeof(dtype), cudaMemcpyDeviceToHost));

  std::cout << "\n===verification===\n";
  std::cout << "\nExpected (first 5 elements):\n";
  for (int i = 0; i < 5; i++) {
    std::cout << op_vec[i] << ",";
  }
  std::cout << "\nDevice (first 5 elements):\n";
  for (int i = 0; i < 5; i++) {
    std::cout << static_cast<float>(h_tensor[i]) << ",";
  }

  float max_err = 0.0f;
  for (size_t i = 0; i < op_vec.size(); ++i) {
    float err = std::fabs(static_cast<float>(h_tensor[i]) - op_vec[i]);
    max_err = std::max(max_err, err);
  }
  std::cout << "\nmax_abs_err (all " << op_vec.size() << " elements): " << max_err << "\n";
}

inline void test_embedding(const TensorMap& tensor_info) {
  std::cout << "\n===embedding test===\n";
  uint32_t* d_token_ids =
      load_test_input2device<uint32_t>("verification/token_embd_in.bin", seq_len);

  const auto& embed_weights = tensor_info.at("token_embd.weight");
  uint32_t hidden_dim = static_cast<uint32_t>(embed_weights.dimensions[0]);

  __half* d_token = nullptr;
  size_t out_elems = static_cast<size_t>(seq_len) * hidden_dim;
  CUDA_CHECK(cudaMalloc(&d_token, out_elems * sizeof(__half)));

  launch_embedding(embed_weights, d_token_ids, seq_len, d_token);
  std::cout << "===embedding test finished===\n";

  verify_tensors<__half>("verification/token_embd_out.bin",
                         static_cast<int>(out_elems), d_token);

  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaFree(d_token_ids));
  CUDA_CHECK(cudaFree(d_token));
}


inline void test_RMSnorm(const TensorMap& tensor_info) {
  std::cout << "\n===RMSnorm test===\n";

  const auto& norm_weights = tensor_info.at("blk.0.attn_norm.weight");
  const float* d_norm_w = static_cast<const float*>(norm_weights.d_tensor_pos);
  
  int hidden_dim = static_cast<int>(norm_weights.dimensions[0]);
  int buffer = static_cast<int>(seq_len) * hidden_dim;

  __half* d_in =
      load_test_input2device<__half>("verification/blk_0_attn_norm_in.bin", buffer);

  __half* d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(buffer) * sizeof(__half)));

  launch_RMSnorm_kernel(static_cast<int>(seq_len), d_in, d_norm_w, d_out);
  std::cout << "===RMSnorm test finished===\n";

  verify_tensors<__half>("verification/blk_0_attn_norm_out.bin", buffer, d_out);

  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));
}

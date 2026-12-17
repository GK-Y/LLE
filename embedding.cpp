// Embedding lookup: maps token_ids -> rows of token_embd.weight [vocab_size, hidden_size]

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "load_tensors/tensor_load.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err = (call);                                                  \
    if (err != cudaSuccess) {                                                  \
      std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__             \
                << " (" << #call << "): " << cudaGetErrorString(err) << "\n";  \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)


int main() {
  std::string file_path = "../models/LFM3-1.7B-F16.gguf";

  loaded_tensor_package tensor_package = load_tensors(file_path);

  std::vector<uint> token_ids = {35808,1978}; //Hello There
  gguf_tensor_info_t embedding_layer;
  //getting embedding layer offset
  for(auto t:tensor_package.tensor_info){
    if(t.name == "model.embed_tokens"){
      embedding_layer = t;
    }
  }

  CUDA_CHECK(cudaFree(tensor_package.d_tensors));
  return 0;
}

// Embedding lookup: maps token_ids -> rows of token_embd.weight [vocab_size, hidden_size]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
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


//we need to knwo seq_len and hidden_dim to kow till where to read starting from d_embed_table
//we only have to return the starting pointer to the token stream 
__global__ void embed_kernel(__half* d_embed_table,const uint32_t* token_ids,
                             int seq_len,const uint32_t hidden_dim,
                             __half* d_out){
  //each block is tasked to store only 1 token vector 
  //so block 0 will store 1st token(134) value to d_out
  int token_id = token_ids[blockIdx.x];

  //now each thread shd know which float4 to transfer inside that 256 chunk   
  int tid = threadIdx.x;
  int vec_dim = hidden_dim/8; 
  //we now are gonna calulate in terms of float4 so tht means /8 as we storing 8 fp16 at once 
  int offset = token_id*vec_dim;
  
  float4* d_embed_vec = reinterpret_cast<float4*>(d_embed_table);
  float4 chunk = d_embed_vec[offset+tid];
  
  float4* d_out_vec = reinterpret_cast<float4*>(d_out);
  d_out_vec[blockIdx.x*vec_dim + tid] = chunk;
}

int main() {
  std::string file_path = "../models/LFM3-1.7B-F16.gguf";

  loaded_tensor_package tensor_package = load_tensors(file_path);
  TensorMap tensor_info = tensor_package.tensor_map;

  //test vector //shd add a system to parse this from .json
  //
  //TODO: make a simple template function to cudaMalloc and cudacopy anything 
  std::vector<uint32_t> token_ids = {35808, 1978}; //Hello There
  uint32_t seq_len = token_ids.size();

  uint32_t* d_token_ids = nullptr;
  CUDA_CHECK(cudaMalloc(&d_token_ids, seq_len * sizeof(uint32_t)));
  CUDA_CHECK(cudaMemcpy(d_token_ids, token_ids.data(), seq_len * sizeof(uint32_t), cudaMemcpyHostToDevice));

  //embeddig_layer : [2400, 128 000] in gguf the dimensions are innermost,outermost format 
  //2048 vocab and each one is a 128 000 dim 1d tensor
  //embed_layer 
  const auto& embed_weights = tensor_info.at("token_embd.weight"); //use .at to get error msgs  
  //TODO: make a simple template function to deal with getting the pointer for kenrel reading
  __half* d_embed_table = reinterpret_cast<__half*>(embed_weights.d_tensor_pos); //__half cuz their type is B-F16
  uint32_t hidden_dim = embed_weights.dimensions[0];

  __half* d_token = nullptr;
  uint32_t token_hidden_size = seq_len * hidden_dim * sizeof(__half); //bytes of token vector 
  CUDA_CHECK(cudaMalloc(&d_token, token_hidden_size));

  //we only doing a 1D system where each thread will return the offset pointer for each token
  //each thread will hnadle one elemnt so for each token we need 2048 but we will do vector loading 
  //so float4 = 8fp16 so per token we need 2048/8 = 256 threads ohhhhhhh damn did lfm3 wantedly settle on this number cuz of their hardware in the loop search for the arch 
  
  const uint32_t num_threads_block = hidden_dim/8;
  const uint32_t num_blocks = seq_len; //each block handles one token

  embed_kernel<<<num_blocks,num_threads_block>>>
  (d_embed_table,d_token_ids, seq_len, hidden_dim, d_token);
  CUDA_CHECK(cudaGetLastError());
  std::cout<<"===kernel finished===\n";
  std::vector<__half> h_token_vec(seq_len * hidden_dim);
  CUDA_CHECK(cudaMemcpy(h_token_vec.data(), d_token, token_hidden_size, cudaMemcpyDeviceToHost));


  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaFree(d_token_ids));
  CUDA_CHECK(cudaFree(d_token));
  CUDA_CHECK(cudaFree(tensor_package.d_tensors));

  //checking the results
  //TODO: make a simple helper fuction for verification next time 
  
  std::string verification_file = "verification/model_embed_tokens_out.bin";
  std::ifstream token_vec_file(verification_file,std::ios::binary);

  std::vector<float> verifier_token_vec;
  verifier_token_vec.resize(2*2048);
  token_vec_file.read(reinterpret_cast<char*>(verifier_token_vec.data()),(verifier_token_vec).size() * sizeof(float));
  

  std::cout<<"\njson returned:\n";
  for(int i = 0; i<5; i++){
    std::cout<<verifier_token_vec[i]<<",";
  }
  std::cout<<"\nkenrel returned:\n";
  for(int i = 0; i<5; i++){
    std::cout<<float(h_token_vec[i])<<",";
  }

  float max_err = 0.0f;
for (size_t i = 0; i < verifier_token_vec.size(); ++i) {
    float err = std::fabs(verifier_token_vec[i] - __half2float(h_token_vec[i]));
    max_err = std::max(max_err, err);
}
std::cout << "\nmax_abs_err throughout: " << max_err << "\n";

  return 0;
}

#pragma once

// Embedding lookup: maps token_ids -> rows of token_embd.weight [vocab_size, hidden_size]
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "../load_tensors/tensor_load.h"

// we need to know seq_len and hidden_dim to know till where to read starting from d_embed_table
// we only have to return the starting pointer to the token stream
__global__ void embed_kernel(const __half* d_embed_table, const uint32_t* token_ids,
                             uint32_t seq_len, uint32_t hidden_dim,
                             __half* d_out) {
  if (blockIdx.x >= seq_len) return;

  // each block is tasked to store only 1 token vector
  // so block 0 will store 1st token(134) value to d_out
  uint32_t token_id = token_ids[blockIdx.x];

  // now each thread shd know which float4 to transfer inside that 256 chunk
  uint32_t tid = threadIdx.x;
  uint32_t vec_dim = hidden_dim / 8;
  // we now are gonna calculate in terms of float4 so tht means /8 as we storing 8 fp16 at once
  size_t offset = static_cast<size_t>(token_id) * vec_dim;

  const float4* d_embed_vec = reinterpret_cast<const float4*>(d_embed_table);
  float4 chunk = d_embed_vec[offset + tid];

  float4* d_out_vec = reinterpret_cast<float4*>(d_out);
  d_out_vec[static_cast<size_t>(blockIdx.x) * vec_dim + tid] = chunk;
}

inline void launch_embedding(const gguf_tensor_info_t& embed_weights,
                             const uint32_t* d_token_ids,
                             uint32_t seq_len,
                             __half* d_out) {
  // embedding_layer : [2048, 128000] in gguf the dimensions are innermost,outermost format
  // 128000 vocab and each one is a 2048 dim 1d tensor
  const __half* d_embed_table = static_cast<const __half*>(embed_weights.d_tensor_pos); // __half cuz gguf type is F16
  uint32_t hidden_dim = static_cast<uint32_t>(embed_weights.dimensions[0]);

  // we only doing a 1D system where each thread will copy a chunk for each token
  // each thread will handle one float4 so for each token we need 2048/8 = 256 threads
  // so float4 = 8 fp16 -> per token we need 2048/8 = 256 threads
  const uint32_t num_threads_block = hidden_dim / 8;
  const uint32_t num_blocks = seq_len; // each block handles one token

  embed_kernel<<<num_blocks, num_threads_block>>>(
      d_embed_table, d_token_ids, seq_len, hidden_dim, d_out);
  CUDA_CHECK(cudaGetLastError());
}




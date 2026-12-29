#pragma once

//all these are for type definitons
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include<iostream>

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

constexpr const float HIDDEN_DIM = 2048.0f;
constexpr const float norm_eps = 1e-5;
constexpr const int packed_f16_per_f4 = 8; //128/16 = 8
constexpr const int warp_dim = 32;

#define FULL_MASK 0xffffffff

//2048 x 2B = 4096B per token 

//1 block processes 1 token same as embedding 
//1 thread processes 8 token_ele
//<<num_tokens,2048/8==256>>

//to store and load the float4 which are 8 halfs in a more strucured manner 
//this way we dont need to reinterpret as float8 rather as half8 directly 
//align to 16B as tht is the alingment of float4
struct __align__(16) half8{
  __half2 v[4];
};

__global__ void RMSnorm_kernel(const __half* hidden_state, const float* rms_norm_weight, __half* norm_state){

  //offset for each thread 
  int tid = threadIdx.x;
  int warp_id = tid / warp_dim;
  // uint32_t vec_dim = HIDDEN_DIM / packed_f16_per_f4;
  uint32_t offset = blockIdx.x * blockDim.x + tid;

  //reinterpret as hidden8
  const half8* hidden8 = reinterpret_cast<const half8*>(hidden_state);
  half8 big_chunk = hidden8[offset]; //the offset need not change as we still follow 16B stride as each thread originally handled float4 

  //upscale them to float type
  float2 p8[4];
  #pragma unroll
  for(int i = 0; i<4;i++){
    p8[i] = __half22float2(big_chunk.v[i]);
  }

  float p_accumulate = 0;
  #pragma unroll
  for(int i =0; i<4; i++){
    p_accumulate += p8[i].x*p8[i].x + p8[i].y*p8[i].y;
  }

  //sqr and accumulate
  //warp shufl
  __syncwarp();
  for(int offset = 16; offset >0; offset/=2){
    p_accumulate += __shfl_down_sync(FULL_MASK,p_accumulate,offset);
  }
  
  __shared__ float warp_sums[8];
  __syncthreads();

  if(tid%warpSize == 0){
    warp_sums[warp_id] = p_accumulate;
  }
  __syncthreads(); //can we do syncwarps rather
  
  //or shd i do this with only a leader
  p_accumulate = 0;
  for(int i = 0; i<8; i++){
    p_accumulate+=warp_sums[i];
  }

  //reciprocal sqrt
  float inv_rms = rsqrtf((p_accumulate/HIDDEN_DIM) + norm_eps);

  //now to nomalise 
  //each thread normalises 8 elements
  //we will be using the same rms_norm_weight for all tokens
  //also to simplify the indexing lets reinterpret as a float2 now each element holds 2 floats
  const float2* rms_w = reinterpret_cast<const float2*>(rms_norm_weight);
  #pragma unroll
  for(int i = 0; i<4; i++){
    float2 w = rms_w[tid*4 + i];

    p8[i].x = p8[i].x * w.x * inv_rms;
    p8[i].y = p8[i].y * w.y * inv_rms;
  }

  //loaf them back as half dtype
  #pragma unroll
  for(int i = 0; i<4;i++){
    big_chunk.v[i] = __float22half2_rn(p8[i]);
  }
  half8* out8 = reinterpret_cast<half8*>(norm_state);
  out8[offset] = big_chunk;
}

void launch_RMSnorm_kernel(int seq_len,const __half *hidden_state, const float *rms_norm_weight, __half *norm_state){
  int num_blocks = seq_len;
  int threads_per_block = HIDDEN_DIM/packed_f16_per_f4; //each thread handles 8 fp16
  RMSnorm_kernel<<<num_blocks,threads_per_block>>>(hidden_state,rms_norm_weight,norm_state);
  CUDA_CHECK(cudaGetLastError()); //kernels cannot be wrapped in cudacheck so we rather catch them right after launching them

}

//blk.0.attn_norm  model.layers.0.operator_norm   Lfm3RMSNorm


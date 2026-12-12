#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <ios>
#include <iostream>
#include <fstream>
#include <cstdint>
#include <memory>
#include <string>
#include <sys/types.h>
#include <vector>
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

constexpr uint64_t ALIGNMENT = 32;

enum ggml_type: uint32_t {
    GGML_TYPE_F32     = 0,
    GGML_TYPE_F16     = 1,
    GGML_TYPE_Q4_0    = 2,
    GGML_TYPE_Q4_1    = 3,
    GGML_TYPE_Q5_0    = 6,
    GGML_TYPE_Q5_1    = 7,
    GGML_TYPE_Q8_0    = 8,
    GGML_TYPE_Q8_1    = 9,
    GGML_TYPE_Q2_K    = 10,
    GGML_TYPE_Q3_K    = 11,
    GGML_TYPE_Q4_K    = 12,
    GGML_TYPE_Q5_K    = 13,
    GGML_TYPE_Q6_K    = 14,
    GGML_TYPE_Q8_K    = 15,
    GGML_TYPE_IQ2_XXS = 16,
    GGML_TYPE_IQ2_XS  = 17,
    GGML_TYPE_IQ3_XXS = 18,
    GGML_TYPE_IQ1_S   = 19,
    GGML_TYPE_IQ4_NL  = 20,
    GGML_TYPE_IQ3_S   = 21,
    GGML_TYPE_IQ2_S   = 22,
    GGML_TYPE_IQ4_XS  = 23,
    GGML_TYPE_I8      = 24,
    GGML_TYPE_I16     = 25,
    GGML_TYPE_I32     = 26,
    GGML_TYPE_I64     = 27,
    GGML_TYPE_F64     = 28,
    GGML_TYPE_IQ1_M   = 29,
    GGML_TYPE_BF16    = 30,
    // GGML_TYPE_Q4_0_4_4 = 31, support has been removed from gguf files
    // GGML_TYPE_Q4_0_4_8 = 32,
    // GGML_TYPE_Q4_0_8_8 = 33,
    GGML_TYPE_TQ1_0   = 34,
    GGML_TYPE_TQ2_0   = 35,
    // GGML_TYPE_IQ4_NL_4_4 = 36,
    // GGML_TYPE_IQ4_NL_4_8 = 37,
    // GGML_TYPE_IQ4_NL_8_8 = 38,
    GGML_TYPE_MXFP4   = 39, // MXFP4 (1 block)
    GGML_TYPE_NVFP4   = 40, // NVFP4 (4 blocks, E4M3 scale)
    GGML_TYPE_Q1_0    = 41,
    GGML_TYPE_Q2_0    = 42,
    GGML_TYPE_F8_E4M3 = 43,
    GGML_TYPE_COUNT   = 44,
};

//NOTE: should prolly merge read_gguf_string into read_value similar to skip_buffer template 
std::string read_gguf_string(std::ifstream &file){
  uint64_t len = 0;
  file.read(reinterpret_cast<char*>(&len), sizeof(len));

  std::string gguf_string(len,'\0'); 
  file.read(gguf_string.data(), len);
  return gguf_string;
}

enum gguf_metadata_value_type: uint32_t {
    // The value is a 8-bit unsigned integer.
    GGUF_METADATA_VALUE_TYPE_UINT8 = 0,
    // The value is a 8-bit signed integer.
    GGUF_METADATA_VALUE_TYPE_INT8 = 1,
    // The value is a 16-bit unsigned little-endian integer.
    GGUF_METADATA_VALUE_TYPE_UINT16 = 2,
    // The value is a 16-bit signed little-endian integer.
    GGUF_METADATA_VALUE_TYPE_INT16 = 3,
    // The value is a 32-bit unsigned little-endian integer.
    GGUF_METADATA_VALUE_TYPE_UINT32 = 4,
    // The value is a 32-bit signed little-endian integer.
    GGUF_METADATA_VALUE_TYPE_INT32 = 5,
    // The value is a 32-bit IEEE754 floating point number.
    GGUF_METADATA_VALUE_TYPE_FLOAT32 = 6,
    // The value is a boolean.
    // 1-byte value where 0 is false and 1 is true.
    // Anything else is invalid, and should be treated as either the model being invalid or the reader being buggy.
    GGUF_METADATA_VALUE_TYPE_BOOL = 7,
    // The value is a UTF-8 non-null-terminated string, with length prepended.
    GGUF_METADATA_VALUE_TYPE_STRING = 8,
    // The value is an array of other values, with the length and type prepended.
    ///
    // Arrays can be nested, and the length of the array is the number of elements in the array, not the number of bytes.
    GGUF_METADATA_VALUE_TYPE_ARRAY = 9,
    // The value is a 64-bit unsigned little-endian integer.
    GGUF_METADATA_VALUE_TYPE_UINT64 = 10,
    // The value is a 64-bit signed little-endian integer.
    GGUF_METADATA_VALUE_TYPE_INT64 = 11,
    // The value is a 64-bit IEEE754 floating point number.
    GGUF_METADATA_VALUE_TYPE_FLOAT64 = 12,
};

template<typename gg_dtype>
gg_dtype read_value(std::ifstream &file){
  gg_dtype val{}; //"{}" are to ensure 0 init in any gguf_type 
  file.read(reinterpret_cast<char *>(&val),sizeof(gg_dtype));
  return val;
}

//intresting to make this template we use ios_base::seekdir cuz thts the typing of beg,cur,end 
//handles even string only need to mention true
template<bool is_string = false,std::ios_base::seekdir way = std::ios::cur>
void skip_buffer(std::ifstream &file, uint64_t buffer_size = 0){
  if constexpr (is_string){ //ok so basically constexpr means constant expression its not just static but rather known at compile time so things like cin>>x and then constexpr a = x wont be valid as x is not known in compile time and in this case we know is_string in compile time so might as well use it for some better speed or lower number of if branches 
    uint64_t len;
    len = read_value<uint64_t>(file);
    skip_buffer(file, len);
    return;
  }
  file.seekg(buffer_size,way);
}

//NOTE: for now i am not implementing nested array skip will do that later not needed for lfm3 
//NOTE: also not reading the general.alignment for now as it is default 32 bytes for lfm3 gguf 
void skip_metadata_kv_entry(std::ifstream &file) { 
  //skipping key -> read len and then skip by len
  skip_buffer<true>(file);

  //reading value_type
  gguf_metadata_value_type type;
  type = read_value<gguf_metadata_value_type>(file);

  //skipping the value
  if(type != GGUF_METADATA_VALUE_TYPE_ARRAY){
    switch (type) {
      case GGUF_METADATA_VALUE_TYPE_UINT8:   skip_buffer(file, sizeof(uint8_t));  break;
      case GGUF_METADATA_VALUE_TYPE_INT8:    skip_buffer(file, sizeof(int8_t));   break;
      case GGUF_METADATA_VALUE_TYPE_UINT16:  skip_buffer(file, sizeof(uint16_t)); break;
      case GGUF_METADATA_VALUE_TYPE_INT16:   skip_buffer(file, sizeof(int16_t));  break;
      case GGUF_METADATA_VALUE_TYPE_UINT32:  skip_buffer(file, sizeof(uint32_t)); break;
      case GGUF_METADATA_VALUE_TYPE_INT32:   skip_buffer(file, sizeof(int32_t));  break;
      case GGUF_METADATA_VALUE_TYPE_FLOAT32: skip_buffer(file, sizeof(float));    break;
      case GGUF_METADATA_VALUE_TYPE_BOOL:    skip_buffer(file, sizeof(bool));     break;
      case GGUF_METADATA_VALUE_TYPE_STRING:  skip_buffer<true>(file);             break;
      case GGUF_METADATA_VALUE_TYPE_UINT64:  skip_buffer(file, sizeof(uint64_t)); break;
      case GGUF_METADATA_VALUE_TYPE_INT64:   skip_buffer(file, sizeof(int64_t));  break;
      case GGUF_METADATA_VALUE_TYPE_FLOAT64: skip_buffer(file, sizeof(double));   break;
      default: break;
    }
  }else{ //array type
    gguf_metadata_value_type element_type;
    element_type =read_value<gguf_metadata_value_type>(file);
    
    uint64_t len;
    len = read_value<uint64_t>(file);

    switch (element_type) {
      case GGUF_METADATA_VALUE_TYPE_UINT8:   skip_buffer(file, len * sizeof(uint8_t));  break;
      case GGUF_METADATA_VALUE_TYPE_INT8:    skip_buffer(file, len * sizeof(int8_t));   break;
      case GGUF_METADATA_VALUE_TYPE_UINT16:  skip_buffer(file, len * sizeof(uint16_t)); break;
      case GGUF_METADATA_VALUE_TYPE_INT16:   skip_buffer(file, len * sizeof(int16_t));  break;
      case GGUF_METADATA_VALUE_TYPE_UINT32:  skip_buffer(file, len * sizeof(uint32_t)); break;
      case GGUF_METADATA_VALUE_TYPE_INT32:   skip_buffer(file, len * sizeof(int32_t));  break;
      case GGUF_METADATA_VALUE_TYPE_FLOAT32: skip_buffer(file, len * sizeof(float));    break;
      case GGUF_METADATA_VALUE_TYPE_BOOL:    skip_buffer(file, len * sizeof(bool));     break;
      case GGUF_METADATA_VALUE_TYPE_UINT64:  skip_buffer(file, len * sizeof(uint64_t)); break;
      case GGUF_METADATA_VALUE_TYPE_INT64:   skip_buffer(file, len * sizeof(int64_t));  break;
      case GGUF_METADATA_VALUE_TYPE_FLOAT64: skip_buffer(file, len * sizeof(double));   break;
      case GGUF_METADATA_VALUE_TYPE_STRING:
        for(uint64_t i = 0; i<len; i++){
          skip_buffer<true>(file); //each string element would be variable len 
        }break;
      case GGUF_METADATA_VALUE_TYPE_ARRAY : std::cout<<"Not implemnted nested array skip."; break;
      default: break;
    }
  }
}

struct gguf_tensor_info_t {
  std::string name;
  // uint32_t n_dimensions; //number of dimensions actually wew dont need to store this we can just use it to read dimensions and then just walk it as dimesnions is a vector whose size gives ndim 
  std::vector<uint64_t> dimensions;//number of ele in each dim size(dimensions) = n_dimensions
  ggml_type type;
  uint64_t offset;
  void* d_tensor_pos = nullptr;
};

gguf_tensor_info_t read_tensor_info(std::ifstream &file){
  gguf_tensor_info_t tensor_info;

  tensor_info.name = read_gguf_string(file);
  uint32_t n_dimensions = read_value<uint32_t>(file);
  
  tensor_info.dimensions.resize(n_dimensions);
  file.read(reinterpret_cast<char*>(tensor_info.dimensions.data()), n_dimensions * sizeof(uint64_t));
  tensor_info.type = read_value<ggml_type>(file);
  tensor_info.offset = read_value<uint64_t>(file);

  return tensor_info;
}

int main(){

  std::string file_path = "../../models/LFM3-1.7B-F16.gguf";
 
  std::ifstream model_weights(file_path,std::ios::binary);

  if(!model_weights){
    std::cerr<<"Model weights file inable to open.";
    return 1;
  }

  //header: magic (4B) + version (4B) + tensor_count (8B) + metadata_kv_count (8B)
  skip_buffer(model_weights, 8);

  uint64_t tensor_count = read_value<uint64_t>(model_weights);
  uint64_t metadata_kv_count = read_value<uint64_t>(model_weights);
  
  //skipping thru the metadata_kv entries
  for(uint64_t i = 0; i<metadata_kv_count; i++){
    skip_metadata_kv_entry(model_weights);
  }

  // std::cout<<model_weights.tellg();

  //now to read tensor info
  //alignmnet is 32 byte so need current cursor pos and find the next 32 multiple 
  std::vector<gguf_tensor_info_t> tensor_info;
  tensor_info.reserve(tensor_count); //rather than push back allocating once it reached capacity allocate the known amount aka the chunk amount at once 

  for(uint64_t i = 0; i<tensor_count; i++){
    tensor_info.push_back(read_tensor_info(model_weights));
  }

  //now there is going to be certain amount of bytes which is padding 
  //and in this case would be 32 byte so find current posiotn then modulo and ferrminder to see by how much to move to find actual tensor data 
  
  if (!model_weights) {
    std::cerr << "Error reading GGUF header/tensor info.\n";
    return 1;
  }

  uint64_t cur_stream_pos = model_weights.tellg();

  //the start position is a mulitple of ALIGNMENT
  uint64_t tensor_data_start = ALIGNMENT * ((cur_stream_pos + ALIGNMENT - 1)/ALIGNMENT);

  model_weights.seekg(0,std::ios_base::end);
  uint64_t tensor_data_end = model_weights.tellg();
  model_weights.seekg(tensor_data_start,std::ios_base::beg);//get it back to tensor_data_start
  
  //loading the weights finally
  size_t tensor_data_buffer = tensor_data_end - tensor_data_start; //its in bytes 

  std::vector<uint8_t> h_tensors(tensor_data_buffer);
  if (!model_weights.read(reinterpret_cast<char*>(h_tensors.data()), tensor_data_buffer)) {
    std::cerr << "Failed to read tensor data blob.\n";
    return 1;
  }

  uint8_t* d_tensors = nullptr;
  CUDA_CHECK(cudaMalloc(&d_tensors, tensor_data_buffer));

  CUDA_CHECK(cudaMemcpy(d_tensors, h_tensors.data(), tensor_data_buffer, cudaMemcpyHostToDevice));

  //now we have an index of each tensor position in the tensor info struct 
  //thx to gguf_offset all we have to do is add the offset 
  for(auto &t: tensor_info){
    t.d_tensor_pos = d_tensors + t.offset;
  }

  for (const auto &t : tensor_info) {
    if (t.type == GGML_TYPE_F32) {
      constexpr int check = 5;

      std::vector<float> from_gpu(check);
      CUDA_CHECK(cudaMemcpy(from_gpu.data(), t.d_tensor_pos,
                            sizeof(float) * check, cudaMemcpyDeviceToHost));

      std::vector<float> from_cpu(check);
      std::memcpy(from_cpu.data(), h_tensors.data() + t.offset,
                  sizeof(float) * check);

      std::cout << "Checking F32 tensor: " << t.name << "\n";
      std::cout << "GPU: ";
      for (float v : from_gpu) std::cout << v << " ";
      std::cout << "\nCPU: ";
      for (float v : from_cpu) std::cout << v << " ";
      std::cout << "\n";
      break;
    }
  }




  CUDA_CHECK(cudaFree(d_tensors));

  return 0;
}


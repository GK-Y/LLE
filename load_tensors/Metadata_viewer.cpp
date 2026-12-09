#include<iostream>
#include<fstream>
#include<cstdint>
#include <string>
#include <type_traits>
#include <variant>
#include<vector>

//NOTE: gguf strucure is in the file gguf_structure.md 

std::string read_gguf_string(std::ifstream &file){
  //first 8 bytes is the len mentioned in the struct above  
  uint64_t len = 0;
  file.read(reinterpret_cast<char*>(&len), sizeof(len));

  std::string gguf_string(len,'\0'); //2 reasons cuz string is immutable we need to allocate the size noe and null temrinations is a gd practice 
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

//first time using template programming 
template<typename gg_dtype>
gg_dtype read_value(std::ifstream &file){
  gg_dtype val{}; //"{}" are to ensure 0 init in any gguf_type 
  file.read(reinterpret_cast<char *>(&val),sizeof(gg_dtype));
  return val;
}

template<typename gg_dtype>
std::vector<gg_dtype> read_array(std::ifstream &file,uint64_t len){
  std::vector<gg_dtype> arr(len);
  file.read(reinterpret_cast<char*>(arr.data()),len * sizeof(gg_dtype));
  return arr;
}

//NOTE: does not have the capability to read nested arrays add that later ig 

void read_gguf_metadata_kv_t(std::ifstream &file){
  //walk key 
  std::string key = read_gguf_string(file);
  std::cout << key << " = ";

  //walk value_type
  gguf_metadata_value_type value_type;
  file.read(reinterpret_cast<char*>(&value_type), sizeof(gguf_metadata_value_type));

  //we have to now check if value type is array or not 
  //cuz if array we need a vector and again checl the value type in the internal struct 
  //else gguf_metadata_kv_t will just be a scalar 
  if(value_type != GGUF_METADATA_VALUE_TYPE_ARRAY){
    if(value_type == GGUF_METADATA_VALUE_TYPE_STRING){
      std::string value = read_gguf_string(file);
      std::cout << "\"" << value << "\"\n";
    }
    else{
      std::variant<
      uint8_t,
      int8_t,
      uint16_t,
      int16_t,
      uint32_t,
      int32_t,
      float,
      uint64_t,
      int64_t,
      double,
      bool
      >value;
      
      //forllow gguf_metadata_value_type enum 
      switch (value_type) {
        case GGUF_METADATA_VALUE_TYPE_UINT8:   value = read_value<uint8_t>(file);  break;
        case GGUF_METADATA_VALUE_TYPE_INT8:    value = read_value<int8_t>(file);   break;
        case GGUF_METADATA_VALUE_TYPE_UINT16:  value = read_value<uint16_t>(file); break;
        case GGUF_METADATA_VALUE_TYPE_INT16:   value = read_value<int16_t>(file);  break;
        case GGUF_METADATA_VALUE_TYPE_UINT32:  value = read_value<uint32_t>(file); break;
        case GGUF_METADATA_VALUE_TYPE_INT32:   value = read_value<int32_t>(file);  break;
        case GGUF_METADATA_VALUE_TYPE_FLOAT32: value = read_value<float>(file);    break;
        case GGUF_METADATA_VALUE_TYPE_BOOL:    value = read_value<bool>(file);     break;
        case GGUF_METADATA_VALUE_TYPE_UINT64:  value = read_value<uint64_t>(file); break;
        case GGUF_METADATA_VALUE_TYPE_INT64:   value = read_value<int64_t>(file);  break;
        case GGUF_METADATA_VALUE_TYPE_FLOAT64: value = read_value<double>(file);   break;
        default: break;
      }

      std::visit([](auto v) {
        if constexpr (std::is_same_v<decltype(v), uint8_t> || std::is_same_v<decltype(v), int8_t>) {
          std::cout << static_cast<int>(v) << "\n";
        } else {
          std::cout << v << "\n";
        }
      }, value);
    }
  }else {
    //array read -> value_type,len,array[len]
    gguf_metadata_value_type value_type;
    file.read(reinterpret_cast<char*>(&value_type), sizeof(gguf_metadata_value_type));

    uint64_t len;
    file.read(reinterpret_cast<char*>(&len), sizeof(len));

    switch (value_type) {
      case GGUF_METADATA_VALUE_TYPE_UINT8:   read_array<uint8_t>(file, len);  break;
      case GGUF_METADATA_VALUE_TYPE_INT8:    read_array<int8_t>(file, len);   break;
      case GGUF_METADATA_VALUE_TYPE_UINT16:  read_array<uint16_t>(file, len); break;
      case GGUF_METADATA_VALUE_TYPE_INT16:   read_array<int16_t>(file, len);  break;
      case GGUF_METADATA_VALUE_TYPE_UINT32:  read_array<uint32_t>(file, len); break;
      case GGUF_METADATA_VALUE_TYPE_INT32:   read_array<int32_t>(file, len);  break;
      case GGUF_METADATA_VALUE_TYPE_FLOAT32: read_array<float>(file, len);    break;
      case GGUF_METADATA_VALUE_TYPE_BOOL:    read_array<uint8_t>(file, len);  break; // vector<bool> has no .data()
      case GGUF_METADATA_VALUE_TYPE_UINT64:  read_array<uint64_t>(file, len); break;
      case GGUF_METADATA_VALUE_TYPE_INT64:   read_array<int64_t>(file, len);  break;
      case GGUF_METADATA_VALUE_TYPE_FLOAT64: read_array<double>(file, len); break;     
      case GGUF_METADATA_VALUE_TYPE_STRING:
        for (uint64_t i = 0; i < len; ++i) {
            uint64_t str_len = read_value<uint64_t>(file);
            file.seekg(str_len, std::ios::cur);
        }break;
      case GGUF_METADATA_VALUE_TYPE_ARRAY: std::cout<<"array cant walk"; break;
      default: break;
    }

    std::cout << "[array, type=" << value_type << ", len=" << len << "]\n";
  }

}


int main(){
  std::string file_path = "../../models/LFM3-1.7B-F16.gguf";
 
  std::ifstream model_weights(file_path,std::ios::binary);

  if(!model_weights){
    std::cerr<<"Model weights file inable to open.";
    return 1;
  }
  
  // read 24-byte GGUF header
  char magic[5] = {};
  model_weights.read(magic, 4);
  uint32_t version = read_value<uint32_t>(model_weights);
  uint64_t tensor_count = read_value<uint64_t>(model_weights);
  uint64_t kv_count = read_value<uint64_t>(model_weights);

  std::cout << "magic: " << magic
            << " | version: " << version
            << " | tensors: " << tensor_count
            << " | kvs: " << kv_count << "\n\n";

  //read the kv entries till the kv_count 
  for (uint64_t i = 0; i < kv_count; ++i) {
    read_gguf_metadata_kv_t(model_weights);
  }
  return 0;
}

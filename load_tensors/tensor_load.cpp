#include<iostream>
#include<fstream>
#include<cstdint>
#include <memory>
#include <sys/types.h>

std::string read_gguf_string(std::ifstream &file);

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
  if(is_string){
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
        for(int i = 0; i<len; i++){
          skip_buffer<true>(file); //each string element would be variable len 
        }break;
      case GGUF_METADATA_VALUE_TYPE_ARRAY : std::cout<<"Not implemnted nested array skip."; break;
      default: break;
    }
  }
}

int main(){

  std::string file_path = "../../models/LFM3-1.7B-F16.gguf";
 
  std::ifstream model_weights(file_path,std::ios::binary);

  if(!model_weights){
    std::cerr<<"Model weights file inable to open.";
    return 1;
  }

  //header
  uint64_t header_size = 16;
  skip_buffer(model_weights, header_size);

  uint64_t metadata_kv_count;
  metadata_kv_count = read_value<uint64_t>(model_weights);
  
  //skipping thru the metadata_kv entries
  for(int i = 0; i<metadata_kv_count; i++){
    skip_metadata_kv_entry(model_weights);
  }

  std::cout<<model_weights.tellg();

  return 0;
}

std::string read_gguf_string(std::ifstream &file){
  uint64_t len = 0;
  file.read(reinterpret_cast<char*>(&len), sizeof(len));

  std::string gguf_string(len,'\0'); 
  file.read(gguf_string.data(), len);
  return gguf_string;
}

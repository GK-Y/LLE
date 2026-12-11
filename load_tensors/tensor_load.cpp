#include<iostream>
#include<fstream>
#include<cstdint>
#include <memory>
#include <sys/types.h>

std::string read_gguf_string(std::ifstream &file);

//intresting to make this template we use ios_base::seekdir cuz thts the typing of beg,cur,end 
template<std::ios_base::seekdir way = std::ios::cur>
void skip_buffer(std::ifstream &file, uint64_t buffer_size){
  file.seekg(buffer_size,way);
}

template<typename gg_dtype>
gg_dtype read_value(std::ifstream &file){
  gg_dtype val{}; //"{}" are to ensure 0 init in any gguf_type 
  file.read(reinterpret_cast<char *>(&val),sizeof(gg_dtype));
  return val;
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
  
  //skipping thru the metadata_kv 
  //NOTE: we are not implmenting
  for(int i = 0; i<metadata_kv_count; i++){

  }

  return 0;
}

std::string read_gguf_string(std::ifstream &file){
  uint64_t len = 0;
  file.read(reinterpret_cast<char*>(&len), sizeof(len));

  std::string gguf_string(len,'\0'); 
  file.read(gguf_string.data(), len);
  return gguf_string;
}


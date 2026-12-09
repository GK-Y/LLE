#include<iostream>
#include<fstream>
#include<cstdint>

struct tensor{

};

int main(){
  std::string file_path = "../models/LFM3-1.7B-F16.gguf";
 
  std::ifstream model_weights(file_path,std::ios::binary);

  if(!model_weights){
    std::cerr<<"Model weights file inable to open.";
    return 1;
  }

  //since we are reading it as a bin getline will not work 
  
  // uint64_t format_buffer = 0;
  char format_buffer[4];
  model_weights.read(reinterpret_cast<char*>(&format_buffer), 4);

  std::cout<<format_buffer;



  return 0;
}

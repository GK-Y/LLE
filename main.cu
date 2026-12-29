#include <iostream>
#include <string>

#include "load_tensors/tensor_load.h"
#include "verification/tests.cuh"

int main(int argc, char* argv[]) {
  std::string mode = (argc > 1) ? argv[1] : "all";
  std::string file_path = "../models/LFM3-1.7B-F16.gguf";

  loaded_tensor_package tensor_package = load_tensors(file_path);
  const TensorMap& tensor_info = tensor_package.tensor_map;

  if (mode == "--tst" || mode == "all") {
      if(argc >= 2)
    {
      std::string layer = argv[2];

      if (layer == "embedding") {
        test_embedding(tensor_info);
      } else if (layer == "rmsnorm") {
        test_RMSnorm(tensor_info);
      }
    }
  } else {
    std::cerr << "Unknown mode: " << mode << "\n";
  }

  CUDA_CHECK(cudaFree(tensor_package.d_tensors));
  return 0;
}

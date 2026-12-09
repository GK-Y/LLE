#include <fstream>
#include <iostream>

int main() {
  std::string tensor_file = "../models/LFM3-1.7B/model.safetensors";
  fd = open(path.c_s)
      // first 8 bytes is just the header

      if (!file.is_open()) {
    std::cout << "File not readable";
    return 1;
  }

  std::string s;
  int i = 8;
  while (std::getline(file, s)) {
    std::cout << s << std::endl;
    if (i == 0)
      break;
    i--;
  }

  file.close();

  return 0;
}

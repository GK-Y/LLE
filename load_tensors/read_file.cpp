#include <fstream>
#include <iostream>

int main() {
  std::ifstream file("rand_txt.txt");

  if (!file.is_open()) {
    std::cout << "File not readable";
    return 1;
  }

  std::string s;
  while (std::getline(file, s)) {
    std::cout << s << std::endl;
  }

  file.close();

  return 0;
}

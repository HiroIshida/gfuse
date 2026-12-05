#include "gfuse/assembler.hpp"

#include <iomanip>
#include <iostream>

int main() {
  using namespace gfuse::amd;
  Assembler a;
  a.v_add_f32(v6, v4, v5);
  a.v_mul_f32(v7, 2.0, v6);
  a.v_fma_f32(v4, -v5, v6, v7);
  a.s_endpgm();

  for (auto byte : a.code()) {
    std::cout << std::hex << std::setfill('0') << std::setw(2) << unsigned(byte) << ' ';
  }
  std::cout << '\n';
}

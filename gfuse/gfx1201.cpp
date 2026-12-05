#include "gfuse/gfx1201.hpp"

#include <bit>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace gfuse {

std::string emit_gfx1201(const Program& program) {
  if (program.register_count > 256) {
    throw std::runtime_error("gfx1201 fragment exceeds 256 VGPRs; spilling is unsupported");
  }

  std::ostringstream assembly;
  for (const auto& instruction : program.instructions) {
    const char* opcode;
    switch (instruction.op) {
      case Op::constant:
        assembly << "v_mov_b32_e32 v" << instruction.dst << ", 0x" << std::hex
                 << std::bit_cast<std::uint32_t>(instruction.immediate) << std::dec << '\n';
        continue;
      case Op::add:
        opcode = "v_add_f32_e32";
        break;
      case Op::sub:
        opcode = "v_sub_f32_e32";
        break;
      case Op::mul:
        opcode = "v_mul_f32_e32";
        break;
      case Op::fma:
        opcode = "v_fma_f32";
        break;
      case Op::input:
        throw std::invalid_argument("inputs must be supplied in live-in registers");
      default:
        throw std::invalid_argument("unknown operation");
    }
    assembly << opcode << " v" << instruction.dst << ", v" << instruction.src[0] << ", v"
             << instruction.src[1];
    if (instruction.op == Op::fma) {
      assembly << ", v" << instruction.src[2];
    }
    assembly << '\n';
  }
  return assembly.str();
}

}  // namespace gfuse

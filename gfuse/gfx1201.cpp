#include "gfuse/gfx1201.hpp"

#include <bit>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "gfuse/assembler.hpp"

namespace gfuse {

std::vector<std::uint8_t> encode_gfx1201(const Program& program) {
  if (program.register_count > 256) {
    throw std::runtime_error("gfx1201 fragment exceeds 256 VGPRs; spilling is unsupported");
  }
  amd::Assembler assembler;
  for (const auto& instruction : program.instructions) {
    auto dst = amd::VReg(instruction.dst);
    auto a = amd::VReg(instruction.src[0]);
    auto b = amd::VReg(instruction.src[1]);
    switch (instruction.op) {
      case Op::constant:
        assembler.v_mov_b32(dst, std::bit_cast<std::uint32_t>(instruction.immediate));
        break;
      case Op::add:
        assembler.v_add_f32(dst, a, b);
        break;
      case Op::sub:
        assembler.v_sub_f32(dst, a, b);
        break;
      case Op::mul:
        assembler.v_mul_f32(dst, a, b);
        break;
      case Op::fma:
        assembler.v_fma_f32(dst, a, b, amd::VReg(instruction.src[2]));
        break;
      case Op::fnma:
        assembler.v_fma_f32(dst, -a, b, amd::VReg(instruction.src[2]));
        break;
      case Op::max:
        assembler.v_max_num_f32(dst, a, b);
        break;
      case Op::abs:
        assembler.v_and_b32(dst, 0x7fffffff, a);
        break;
      case Op::logical_or:
        assembler.v_or_b32(dst, a, b);
        break;
      case Op::bit_step:
        assembler.v_add_nc_u32(dst, static_cast<std::int64_t>(instruction.immediate), a);
        break;
      case Op::sqrt_hw:
        assembler.v_sqrt_f32(dst, a);
        assembler.s_delay_alu(amd::Dependency::TRANS32_DEP_1);
        break;
      case Op::le:
      case Op::lt:
      case Op::gt:
        if (instruction.op == Op::le) {
          assembler.v_cmp_le_f32(amd::vcc_lo, a, b);
        } else if (instruction.op == Op::lt) {
          assembler.v_cmp_lt_f32(amd::vcc_lo, a, b);
        } else {
          assembler.v_cmp_gt_f32(amd::vcc_lo, a, b);
        }
        assembler.s_wait_alu({.va_vcc = 0});
        assembler.v_cndmask_b32_e64(dst, 0, 1, amd::vcc_lo);
        break;
      case Op::select:
      case Op::select_zero_inf:
        if (instruction.op == Op::select) {
          assembler.v_cmp_ne_u32(amd::vcc_lo, 0, a);
        } else {
          assembler.v_cmp_class_f32(amd::vcc_lo, a, 0x260);
        }
        assembler.s_wait_alu({.va_vcc = 0});
        assembler.v_cndmask_b32_e64(dst, amd::VReg(instruction.src[2]), b, amd::vcc_lo);
        break;
      default:
        throw std::invalid_argument("expected an arithmetic instruction");
    }
  }
  return assembler.code();
}

std::string emit_gfx1201(const Program& program) {
  if (program.register_count > 256) {
    throw std::runtime_error("gfx1201 fragment exceeds 256 VGPRs; spilling is unsupported");
  }

  std::ostringstream assembly;
  for (const auto& instruction : program.instructions) {
    auto dst = "v" + std::to_string(instruction.dst);
    auto a = "v" + std::to_string(instruction.src[0]);
    auto b = "v" + std::to_string(instruction.src[1]);
    auto c = "v" + std::to_string(instruction.src[2]);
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
      case Op::fnma:
        assembly << "v_fma_f32 " << dst << ", -" << a << ", " << b << ", " << c << '\n';
        continue;
      case Op::max:
        opcode = "v_max_num_f32";
        break;
      case Op::logical_or:
        opcode = "v_or_b32";
        break;
      case Op::abs:
        assembly << "v_and_b32 " << dst << ", 0x7fffffff, " << a << '\n';
        continue;
      case Op::bit_step:
        assembly << "v_add_nc_u32 " << dst << ", " << static_cast<int>(instruction.immediate)
                 << ", " << a << '\n';
        continue;
      case Op::sqrt_hw:
        assembly << "v_sqrt_f32 " << dst << ", " << a << "\ns_delay_alu instid0(TRANS32_DEP_1)\n";
        continue;
      case Op::le:
      case Op::lt:
      case Op::gt:
        opcode = instruction.op == Op::le ? "le" : instruction.op == Op::lt ? "lt" : "gt";
        assembly << "v_cmp_" << opcode << "_f32 vcc_lo, " << a << ", " << b
                 << "\ns_wait_alu depctr_va_vcc(0)\nv_cndmask_b32_e64 " << dst
                 << ", 0, 1, vcc_lo\n";
        continue;
      case Op::select:
      case Op::select_zero_inf:
        if (instruction.op == Op::select) {
          assembly << "v_cmp_ne_u32 vcc_lo, 0, " << a << '\n';
        } else {
          assembly << "v_cmp_class_f32 vcc_lo, " << a << ", 0x260\n";
        }
        assembly << "s_wait_alu depctr_va_vcc(0)\nv_cndmask_b32_e64 " << dst << ", " << c << ", "
                 << b << ", vcc_lo\n";
        continue;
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

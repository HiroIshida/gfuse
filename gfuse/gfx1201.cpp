#include "gfuse/gfx1201.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "gfuse/assembler.hpp"

namespace gfuse {

namespace {

// Spill slot i lives at s32 + spill_base + 4 * i. A load result is not interlocked, so the first
// instruction after loads waits for them; a reload waits for a store to its slot to finish.
std::vector<std::uint8_t> encode_body(const Program& program, int spill_base) {
  if (program.register_count > 256) {
    throw std::runtime_error("gfx1201 fragment exceeds 256 VGPRs");
  }
  amd::Assembler assembler;
  std::vector<std::size_t> branches;
  std::size_t exit = 0;
  bool loads_pending = false;
  std::vector<bool> store_pending(program.spill_slots);
  for (const auto& instruction : program.instructions) {
    auto dst = amd::VReg(instruction.dst);
    auto a = amd::VReg(instruction.src[0]);
    auto b = amd::VReg(instruction.src[1]);
    if (loads_pending && instruction.op != Op::reload) {
      assembler.s_wait_loadcnt(0);
      loads_pending = false;
    }
    switch (instruction.op) {
      case Op::spill:
        assembler.scratch_store_b32(amd::s32, a,
                                    spill_base + 4 * static_cast<int>(instruction.slot));
        store_pending[instruction.slot] = true;
        break;
      case Op::reload:
        if (store_pending[instruction.slot]) {
          assembler.s_wait_storecnt(0);
          store_pending.assign(store_pending.size(), false);
        }
        assembler.scratch_load_b32(dst, amd::s32,
                                   spill_base + 4 * static_cast<int>(instruction.slot));
        loads_pending = true;
        break;
      case Op::begin_any:
        assembler.s_mov_b32(amd::s4, amd::exec_lo);
        assembler.s_wait_alu({.sa_sdst = 0});
        break;
      case Op::return_if:
        assembler.v_cmp_ne_u32(amd::vcc_lo, 0, a);
        assembler.s_wait_alu({.va_vcc = 0});
        assembler.s_andn2_b32(amd::exec_lo, amd::exec_lo, amd::vcc_lo);
        branches.push_back(assembler.code().size());
        assembler.s_cbranch_execz(0);
        break;
      case Op::end_any:
        exit = assembler.code().size();
        // Lanes removed from EXEC are exactly those that returned true.
        assembler.s_andn2_b32(amd::vcc_lo, amd::s4, amd::exec_lo);
        assembler.s_mov_b32(amd::exec_lo, amd::s4);
        assembler.s_wait_alu({.sa_sdst = 0});
        assembler.v_cndmask_b32_e64(dst, 0, 1, amd::vcc_lo);
        break;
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
  if (loads_pending) {
    assembler.s_wait_loadcnt(0);
  }
  auto code = assembler.code();
  for (auto branch : branches) {
    auto offset = (exit - branch - 4) / 4;
    if (offset > 32767) {
      throw std::out_of_range("early-return branch exceeds the gfx1201 displacement range");
    }
    amd::Assembler jump;
    jump.s_cbranch_execz(static_cast<int>(offset));
    std::copy(jump.code().begin(), jump.code().end(), code.begin() + branch);
  }
  return code;
}

}  // namespace

std::vector<std::uint8_t> encode_gfx1201(const Program& program) {
  return encode_body(program, 0);
}

std::vector<std::uint8_t> encode_function_gfx1201(const Program& program) {
  // Callee-saved registers the body writes go to the stack, which grows up from s32 (per lane,
  // in scratch), followed by the spill slots. s32 moves past all of it, so the body reaches its
  // slots below s32. The body's branches are relative, so putting the prologue first is safe. EXEC
  // is the caller's on entry and again at the end, so both sides touch the same lanes.
  amd::Assembler prologue;
  const auto stack_bytes = static_cast<int>(program.stack_bytes());
  for (std::size_t i = 0; i < program.saved_registers.size(); ++i) {
    prologue.scratch_store_b32(amd::s32, amd::VReg(program.saved_registers[i]),
                               static_cast<int>(4 * i));
  }
  if (stack_bytes != 0) {
    prologue.s_add_co_i32(amd::s32, amd::s32, stack_bytes);
  }
  auto code = prologue.code();
  auto body =
      encode_body(program, static_cast<int>(4 * program.saved_registers.size()) - stack_bytes);
  code.insert(code.end(), body.begin(), body.end());

  // Return value i goes to v_i. This is a parallel move: outputs may share registers or sit in
  // each other's destinations, so emit a move only once nothing pending still reads its target.
  struct Move {
    std::size_t source;
    std::size_t target;
  };
  std::vector<Move> pending;
  for (std::size_t i = 0; i < program.outputs.size(); ++i) {
    if (program.outputs[i] != i) {
      pending.push_back({program.outputs[i], i});
    }
  }
  amd::Assembler epilogue;
  while (!pending.empty()) {
    auto ready = std::find_if(pending.begin(), pending.end(), [&](const Move& move) {
      return std::none_of(pending.begin(), pending.end(),
                          [&](const Move& other) { return other.source == move.target; });
    });
    if (ready != pending.end()) {
      epilogue.v_mov_b32(amd::VReg(ready->target), amd::VReg(ready->source));
      pending.erase(ready);
      continue;
    }
    // Only cycles remain: park one source in a caller-saved register nobody uses.
    std::size_t spare = 0;
    auto in_use = [&](std::size_t reg) {
      return is_callee_saved_vgpr(reg) || reg < program.outputs.size() ||
             std::any_of(
                 pending.begin(), pending.end(),
                 [&](const Move& move) { return move.source == reg || move.target == reg; });
    };
    while (in_use(spare)) {
      ++spare;
    }
    auto parked = pending.front().source;
    epilogue.v_mov_b32(amd::VReg(spare), amd::VReg(parked));
    for (auto& move : pending) {
      if (move.source == parked) {
        move.source = spare;
      }
    }
  }
  // Outputs have left the callee-saved registers, so they can be restored now.
  if (stack_bytes != 0) {
    epilogue.s_add_co_i32(amd::s32, amd::s32, -stack_bytes);
    for (std::size_t i = 0; i < program.saved_registers.size(); ++i) {
      epilogue.scratch_load_b32(amd::VReg(program.saved_registers[i]), amd::s32,
                                static_cast<int>(4 * i));
    }
    epilogue.s_wait_loadcnt(0);
  }
  epilogue.s_setpc_b64(amd::s30);
  code.insert(code.end(), epilogue.code().begin(), epilogue.code().end());
  return code;
}

std::string emit_gfx1201(const Program& program) {
  if (program.register_count > 256) {
    throw std::runtime_error("gfx1201 fragment exceeds 256 VGPRs");
  }

  std::ostringstream assembly;
  bool loads_pending = false;
  std::vector<bool> store_pending(program.spill_slots);
  for (const auto& instruction : program.instructions) {
    if (loads_pending && instruction.op != Op::reload) {
      assembly << "s_wait_loadcnt 0\n";
      loads_pending = false;
    }
    auto dst = "v" + std::to_string(instruction.dst);
    auto a = "v" + std::to_string(instruction.src[0]);
    auto b = "v" + std::to_string(instruction.src[1]);
    auto c = "v" + std::to_string(instruction.src[2]);
    const char* opcode;
    switch (instruction.op) {
      case Op::spill:
        assembly << "scratch_store_b32 off, " << a << ", s32 offset:" << 4 * instruction.slot
                 << '\n';
        store_pending[instruction.slot] = true;
        continue;
      case Op::reload:
        if (store_pending[instruction.slot]) {
          assembly << "s_wait_storecnt 0\n";
          store_pending.assign(store_pending.size(), false);
        }
        assembly << "scratch_load_b32 " << dst << ", off, s32 offset:" << 4 * instruction.slot
                 << '\n';
        loads_pending = true;
        continue;
      case Op::begin_any:
        assembly << "s_mov_b32 s4, exec_lo\ns_wait_alu depctr_sa_sdst(0)\n";
        continue;
      case Op::return_if:
        assembly << "v_cmp_ne_u32 vcc_lo, 0, " << a
                 << "\ns_wait_alu depctr_va_vcc(0)\ns_andn2_b32 exec_lo, exec_lo, vcc_lo\n"
                    "s_cbranch_execz 1f\n";
        continue;
      case Op::end_any:
        assembly << "1:\ns_andn2_b32 vcc_lo, s4, exec_lo\ns_mov_b32 exec_lo, s4\n"
                    "s_wait_alu depctr_sa_sdst(0)\nv_cndmask_b32_e64 "
                 << dst << ", 0, 1, vcc_lo\n";
        continue;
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
  if (loads_pending) {
    assembly << "s_wait_loadcnt 0\n";
  }
  return assembly.str();
}

}  // namespace gfuse

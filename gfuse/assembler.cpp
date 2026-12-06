#include "gfuse/assembler.hpp"

#include <algorithm>
#include <bit>
#include <limits>

namespace gfuse::amd {
namespace {

std::uint32_t unsigned_field(unsigned value, unsigned width) {
  if (value >> width) {
    throw std::out_of_range("unsigned instruction field is out of range");
  }
  return value;
}

std::uint32_t signed_field(int value, unsigned width) {
  if (value < -(1 << (width - 1)) || value >= (1 << (width - 1))) {
    throw std::out_of_range("signed instruction field is out of range");
  }
  return static_cast<std::uint32_t>(value) & ((1u << width) - 1);
}

}  // namespace

void Assembler::v_mov_b32(VReg dst, Source a) {
  vop1(1, dst, a);
}
void Assembler::v_sqrt_f32(VReg dst, Source a) {
  vop1(51, dst, a);
}
void Assembler::v_add_f32(VReg dst, Source a, VReg b) {
  vop2(3, dst, a, b);
}
void Assembler::v_sub_f32(VReg dst, Source a, VReg b) {
  vop2(4, dst, a, b);
}
void Assembler::v_subrev_f32(VReg dst, Source a, VReg b) {
  vop2(5, dst, a, b);
}
void Assembler::v_mul_f32(VReg dst, Source a, VReg b) {
  vop2(8, dst, a, b);
}
void Assembler::v_max_num_f32(VReg dst, Source a, VReg b) {
  vop2(22, dst, a, b);
}
void Assembler::v_lshlrev_b32(VReg dst, Source a, VReg b) {
  vop2(24, dst, a, b);
}
void Assembler::v_and_b32(VReg dst, Source a, VReg b) {
  vop2(27, dst, a, b);
}
void Assembler::v_or_b32(VReg dst, Source a, VReg b) {
  vop2(28, dst, a, b);
}
void Assembler::v_xor_b32(VReg dst, Source a, VReg b) {
  vop2(29, dst, a, b);
}
void Assembler::v_add_nc_u32(VReg dst, Source a, VReg b) {
  vop2(37, dst, a, b);
}
void Assembler::v_fmac_f32(VReg dst, Source a, VReg b) {
  vop2(43, dst, a, b);
}

void Assembler::v_fma_f32(VReg dst, FloatSource a, FloatSource b, FloatSource c) {
  vop3(531, dst.index(), {source(a), source(b), source(c)});
}

void Assembler::v_mul_lo_u32(VReg dst, Source a, Source b) {
  vop3(812, dst.index(), {source(a), source(b), bits(0)});
}

void Assembler::v_cndmask_b32_e64(VReg dst, Source a, Source b, SReg condition) {
  vop3(257, dst.index(), {source(a), source(b), source(condition)});
}

void Assembler::v_add_co_u32(VReg dst, SReg carry, Source a, Source b) {
  vop3(768, dst.index(), {source(a), source(b), bits(0)}, carry.index());
}

void Assembler::v_add_co_ci_u32_e64(VReg dst, SReg carry, Source a, Source b, SReg carry_in) {
  vop3(288, dst.index(), {source(a), source(b), source(carry_in)}, carry.index());
}

void Assembler::v_cmp_lt_f32(SReg dst, Source a, Source b) {
  compare(17, dst, a, b);
}
void Assembler::v_cmp_eq_f32(SReg dst, Source a, Source b) {
  compare(18, dst, a, b);
}
void Assembler::v_cmp_le_f32(SReg dst, Source a, Source b) {
  compare(19, dst, a, b);
}
void Assembler::v_cmp_gt_f32(SReg dst, Source a, Source b) {
  compare(20, dst, a, b);
}
void Assembler::v_cmp_ge_f32(SReg dst, Source a, Source b) {
  compare(22, dst, a, b);
}
void Assembler::v_cmp_ne_u32(SReg dst, Source a, Source b) {
  compare(77, dst, a, b);
}
void Assembler::v_cmp_class_f32(SReg dst, Source a, Source b) {
  compare(126, dst, a, b);
}
void Assembler::s_lshl_b32(SReg dst, ScalarSource a, ScalarSource b) {
  sop2(8, dst, a, b);
}
void Assembler::s_or_b32(SReg dst, ScalarSource a, ScalarSource b) {
  sop2(24, dst, a, b);
}
void Assembler::s_mov_b32(SReg dst, ScalarSource a) {
  auto operand = source(a);
  emit({0xbe800000 | dst.index() << 16 | operand.code}, {operand});
}
void Assembler::s_andn2_b32(SReg dst, ScalarSource a, ScalarSource b) {
  sop2(34, dst, a, b);
}
void Assembler::s_add_co_i32(SReg dst, ScalarSource a, ScalarSource b) {
  sop2(2, dst, a, b);
}
void Assembler::s_cbranch_execz(int offset) {
  emit({0xbfa50000 | signed_field(offset, 16)});
}

void Assembler::s_load_b128(SReg dst, SReg base, int offset) {
  if (dst.index() % 4 || base.index() % 2 || dst.index() + 3 > 105 || base.index() + 1 > 105) {
    throw std::invalid_argument("unaligned or overflowing scalar register group");
  }
  if (offset % 4) {
    throw std::invalid_argument("scalar load offset must be a multiple of four");
  }
  emit({0xf4000000 | 2 << 13 | dst.index() << 6 | base.index() / 2,
        signed_field(offset, 24) | 124u << 25});
}

void Assembler::global_load_b32(VReg dst, VReg address, int offset) {
  load(20, dst, address, offset);
}
void Assembler::global_load_b64(VReg dst, VReg address, int offset) {
  load(21, dst, address, offset);
}
void Assembler::global_load_b96(VReg dst, VReg address, int offset) {
  load(22, dst, address, offset);
}
void Assembler::global_load_b128(VReg dst, VReg address, int offset) {
  load(23, dst, address, offset);
}

void Assembler::global_store_b32(VReg address, VReg data, int offset) {
  if (address.index() == 255) {
    throw std::invalid_argument("global address requires two consecutive VGPRs");
  }
  emit({0xee000000 | 26 << 14 | 124, data.index() << 23,
        address.index() | signed_field(offset, 24) << 8});
}

void Assembler::scratch_load_b32(VReg dst, SReg base, int offset) {
  emit({0xed000000 | 20 << 14 | base.index(), dst.index(), signed_field(offset, 24) << 8});
}
void Assembler::scratch_store_b32(SReg base, VReg data, int offset) {
  emit({0xed000000 | 26 << 14 | base.index(), data.index() << 23, signed_field(offset, 24) << 8});
}

void Assembler::s_wait_storecnt(unsigned count) {
  emit({0xbfc10000 | unsigned_field(count, 16)});
}
void Assembler::s_wait_loadcnt(unsigned count) {
  emit({0xbfc00000 | unsigned_field(count, 16)});
}
void Assembler::s_wait_kmcnt(unsigned count) {
  emit({0xbfc70000 | unsigned_field(count, 16)});
}

void Assembler::s_wait_alu(AluWait wait) {
  auto immediate = unsigned_field(wait.sa_sdst, 1) | unsigned_field(wait.va_vcc, 1) << 1 |
                   unsigned_field(wait.vm_vsrc, 3) << 2 | unsigned_field(wait.hold_cnt, 1) << 7 |
                   unsigned_field(wait.va_ssrc, 1) << 8 | unsigned_field(wait.va_sdst, 3) << 9 |
                   unsigned_field(wait.va_vdst, 4) << 12;
  emit({0xbf880000 | immediate});
}

void Assembler::s_delay_alu(Dependency first, Dependency second, unsigned skip) {
  emit({0xbf870000 | unsigned_field(static_cast<unsigned>(first), 3) |
        unsigned_field(skip, 3) << 4 | unsigned_field(static_cast<unsigned>(second), 3) << 7});
}

void Assembler::s_setpc_b64(SReg address) {
  if (address.index() % 2 || address.index() > 104) {
    throw std::invalid_argument("jump address requires an aligned SGPR pair");
  }
  emit({0xbe800000 | 72 << 8 | address.index()});
}

void Assembler::s_endpgm() {
  emit({0xbfb00000});
}

void Assembler::vopd(DualInstruction x, DualInstruction y) {
  auto ax = source(x.a), ay = source(y.a);
  auto bx = source(x.b), by = source(y.b);
  if (x.dst.index() % 2 == y.dst.index() % 2) {
    throw std::invalid_argument("VOPD destinations must have opposite parity");
  }
  for (auto pair : {std::array{ax.code, ay.code}, std::array{bx.code, by.code}}) {
    if (pair[0] >= 256 && pair[1] >= 256 && pair[0] != pair[1] && pair[0] % 4 == pair[1] % 4) {
      throw std::invalid_argument("VOPD source bank conflict");
    }
  }
  emit({0xc8000000 | unsigned_field(x.op, 4) << 22 | unsigned_field(y.op, 5) << 17 |
            x.b.index() << 9 | ax.code,
        x.dst.index() << 24 | (y.dst.index() / 2) << 17 | y.b.index() << 9 | ay.code},
       {ax, ay});
}

DualInstruction v_dual_fmac_f32(VReg dst, Source a, VReg b) {
  return {0, dst, a, b};
}
DualInstruction v_dual_mul_f32(VReg dst, Source a, VReg b) {
  return {3, dst, a, b};
}
DualInstruction v_dual_add_f32(VReg dst, Source a, VReg b) {
  return {4, dst, a, b};
}
DualInstruction v_dual_sub_f32(VReg dst, Source a, VReg b) {
  return {5, dst, a, b};
}
DualInstruction v_dual_subrev_f32(VReg dst, Source a, VReg b) {
  return {6, dst, a, b};
}
DualInstruction v_dual_max_num_f32(VReg dst, Source a, VReg b) {
  return {10, dst, a, b};
}

Assembler::Operand Assembler::source(VReg value) {
  return {256 + value.index()};
}
Assembler::Operand Assembler::source(SReg value) {
  return {value.index()};
}

Assembler::Operand Assembler::source(std::int64_t value) {
  if (value < std::numeric_limits<std::int32_t>::min() || value > 0xffffffffLL) {
    throw std::out_of_range("literal is outside 32 bits");
  }
  return bits(static_cast<std::uint32_t>(value));
}

Assembler::Operand Assembler::source(double value) {
  return bits(std::bit_cast<std::uint32_t>(static_cast<float>(value)));
}

Assembler::Operand Assembler::source(Negated value) {
  auto result = source(value.reg);
  result.negate = true;
  return result;
}

Assembler::Operand Assembler::bits(std::uint32_t value) {
  if (value <= 64) {
    return {128 + value};
  }
  if (value >= 0xfffffff0) {
    return {192 + (0u - value)};
  }
  constexpr std::array<std::uint32_t, 8> floats{0x3f000000, 0xbf000000, 0x3f800000, 0xbf800000,
                                                0x40000000, 0xc0000000, 0x40800000, 0xc0800000};
  auto found = std::find(floats.begin(), floats.end(), value);
  if (found != floats.end()) {
    return {240 + static_cast<std::uint32_t>(found - floats.begin())};
  }
  return {255, value};
}

void Assembler::emit(std::initializer_list<std::uint32_t> words,
                     std::initializer_list<Operand> sources) {
  std::optional<std::uint32_t> literal;
  for (const auto& operand : sources) {
    if (operand.literal) {
      if (literal && literal != operand.literal) {
        throw std::invalid_argument("an instruction can encode only one distinct literal");
      }
      literal = operand.literal;
    }
  }
  auto append = [&](std::uint32_t word) {
    for (unsigned shift = 0; shift < 32; shift += 8) {
      code_.push_back(static_cast<std::uint8_t>(word >> shift));
    }
  };
  for (auto word : words) {
    append(word);
  }
  if (literal) {
    append(*literal);
  }
}

void Assembler::vop1(unsigned op, VReg dst, Source a) {
  auto operand = source(a);
  emit({0x7e000000 | dst.index() << 17 | op << 9 | operand.code}, {operand});
}

void Assembler::vop2(unsigned op, VReg dst, Source a, VReg b) {
  auto operand = source(a);
  emit({op << 25 | dst.index() << 17 | b.index() << 9 | operand.code}, {operand});
}

void Assembler::vop3(unsigned op, unsigned dst, std::array<Operand, 3> sources, unsigned carry) {
  std::uint32_t second = 0;
  for (std::size_t i = 0; i < sources.size(); ++i) {
    second |= sources[i].code << (9 * i) | std::uint32_t{sources[i].negate} << (29 + i);
  }
  emit({0xd4000000 | op << 16 | carry << 8 | dst, second}, {sources[0], sources[1], sources[2]});
}

void Assembler::compare(unsigned op, SReg dst, Source a, Source b) {
  auto left = source(a), right = source(b);
  if (dst == vcc_lo && std::holds_alternative<VReg>(b)) {
    emit({0x7c000000 | op << 17 | std::get<VReg>(b).index() << 9 | left.code}, {left});
  } else {
    vop3(op, dst.index(), {left, right, bits(0)});
  }
}

void Assembler::sop2(unsigned op, SReg dst, ScalarSource a, ScalarSource b) {
  auto left = source(a), right = source(b);
  emit({0x80000000 | op << 23 | dst.index() << 16 | left.code | right.code << 8}, {left, right});
}

void Assembler::load(unsigned op, VReg dst, VReg address, int offset) {
  if (dst.index() + op - 20 > 255 || address.index() == 255) {
    throw std::invalid_argument("global load register group extends past v255");
  }
  emit({0xee000000 | op << 14 | 124, dst.index(), address.index() | signed_field(offset, 24) << 8});
}

}  // namespace gfuse::amd

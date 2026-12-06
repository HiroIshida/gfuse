#pragma once

#include "gfuse/registers.hpp"

#include <array>
#include <initializer_list>
#include <optional>
#include <vector>

namespace gfuse::amd {

enum class Dependency {
  NONE,
  VALU_DEP_1,
  VALU_DEP_2,
  VALU_DEP_3,
  VALU_DEP_4,
  TRANS32_DEP_1,
  TRANS32_DEP_2,
  TRANS32_DEP_3
};

struct AluWait {
  unsigned sa_sdst = 1, va_vcc = 1, vm_vsrc = 7, hold_cnt = 1;
  unsigned va_ssrc = 1, va_sdst = 7, va_vdst = 15;
};

struct DualInstruction {
  unsigned op;
  VReg dst;
  Source a;
  VReg b;
};

// Wave32 gfx1201. Multi-register operands name their first register.
class Assembler {
 public:
  const std::vector<std::uint8_t>& code() const { return code_; }

  void v_mov_b32(VReg dst, Source a);
  void v_add_f32(VReg dst, Source a, VReg b);
  void v_sub_f32(VReg dst, Source a, VReg b);
  void v_subrev_f32(VReg dst, Source a, VReg b);
  void v_mul_f32(VReg dst, Source a, VReg b);
  void v_max_num_f32(VReg dst, Source a, VReg b);
  void v_lshlrev_b32(VReg dst, Source a, VReg b);
  void v_and_b32(VReg dst, Source a, VReg b);
  void v_or_b32(VReg dst, Source a, VReg b);
  void v_xor_b32(VReg dst, Source a, VReg b);
  void v_add_nc_u32(VReg dst, Source a, VReg b);
  void v_fmac_f32(VReg dst, Source a, VReg b);
  void v_sqrt_f32(VReg dst, Source a);
  void v_fma_f32(VReg dst, FloatSource a, FloatSource b, FloatSource c);
  void v_mul_lo_u32(VReg dst, Source a, Source b);
  void v_cndmask_b32_e64(VReg dst, Source a, Source b, SReg condition);
  void v_add_co_u32(VReg dst, SReg carry, Source a, Source b);
  void v_add_co_ci_u32_e64(VReg dst, SReg carry, Source a, Source b, SReg carry_in);

  void v_cmp_lt_f32(SReg dst, Source a, Source b);
  void v_cmp_eq_f32(SReg dst, Source a, Source b);
  void v_cmp_le_f32(SReg dst, Source a, Source b);
  void v_cmp_gt_f32(SReg dst, Source a, Source b);
  void v_cmp_ge_f32(SReg dst, Source a, Source b);
  void v_cmp_ne_u32(SReg dst, Source a, Source b);
  void v_cmp_class_f32(SReg dst, Source a, Source b);

  void s_lshl_b32(SReg dst, ScalarSource a, ScalarSource b);
  void s_or_b32(SReg dst, ScalarSource a, ScalarSource b);
  void s_mov_b32(SReg dst, ScalarSource a);
  void s_andn2_b32(SReg dst, ScalarSource a, ScalarSource b);
  void s_add_co_i32(SReg dst, ScalarSource a, ScalarSource b);
  // Signed dword displacement from the instruction following the branch.
  void s_cbranch_execz(int offset);
  void s_load_b128(SReg dst, SReg base, int offset = 0);
  void global_load_b32(VReg dst, VReg address, int offset = 0);
  void global_load_b64(VReg dst, VReg address, int offset = 0);
  void global_load_b96(VReg dst, VReg address, int offset = 0);
  void global_load_b128(VReg dst, VReg address, int offset = 0);
  void global_store_b32(VReg address, VReg data, int offset = 0);
  // Per-lane scratch (stack) access at `base` + offset, with `base` an SGPR such as s32.
  void scratch_load_b32(VReg dst, SReg base, int offset = 0);
  void scratch_store_b32(SReg base, VReg data, int offset = 0);
  void s_wait_loadcnt(unsigned count);
  void s_wait_storecnt(unsigned count);
  void s_wait_kmcnt(unsigned count);
  void s_wait_alu(AluWait wait = {});
  void s_delay_alu(Dependency first, Dependency second = Dependency::NONE, unsigned skip = 0);
  void s_setpc_b64(SReg address);
  void s_endpgm();
  void vopd(DualInstruction x, DualInstruction y);

 private:
  struct Operand {
    std::uint32_t code;
    std::optional<std::uint32_t> literal = {};
    bool negate = false;
  };

  static Operand source(VReg value);
  static Operand source(SReg value);
  static Operand source(std::int64_t value);
  static Operand source(double value);
  static Operand source(Negated value);
  template <typename... T>
  static Operand source(const std::variant<T...>& value) {
    return std::visit([](auto item) { return source(item); }, value);
  }
  static Operand bits(std::uint32_t value);
  void emit(std::initializer_list<std::uint32_t> words,
            std::initializer_list<Operand> sources = {});
  void vop1(unsigned op, VReg dst, Source a);
  void vop2(unsigned op, VReg dst, Source a, VReg b);
  void vop3(unsigned op, unsigned dst, std::array<Operand, 3> sources, unsigned carry = 0);
  void compare(unsigned op, SReg dst, Source a, Source b);
  void sop2(unsigned op, SReg dst, ScalarSource a, ScalarSource b);
  void load(unsigned op, VReg dst, VReg address, int offset);
  std::vector<std::uint8_t> code_;
};

DualInstruction v_dual_fmac_f32(VReg dst, Source a, VReg b);
DualInstruction v_dual_mul_f32(VReg dst, Source a, VReg b);
DualInstruction v_dual_add_f32(VReg dst, Source a, VReg b);
DualInstruction v_dual_sub_f32(VReg dst, Source a, VReg b);
DualInstruction v_dual_subrev_f32(VReg dst, Source a, VReg b);
DualInstruction v_dual_max_num_f32(VReg dst, Source a, VReg b);

}  // namespace gfuse::amd

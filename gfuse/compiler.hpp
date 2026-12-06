#pragma once

#include <array>
#include <cstddef>
#include <initializer_list>
#include <span>
#include <vector>

namespace gfuse {

// AMDGPU non-kernel function ABI (LLVM, gfx12 wave32), the part gfuse relies on:
//  - arguments arrive in v0..v31 in declaration order; results are returned in v0..v31;
//  - v40..v47, v56..v63, ..., v248..v255 (8 of every 16 from v40) are callee-saved;
//  - all other VGPRs and the SGPRs gfuse uses (s4, vcc, scc) are caller-saved;
//  - the return address is s[30:31].
// Stack arguments, stack results, and saving callee-saved registers are not supported.
inline constexpr std::size_t abi_register_arguments = 32;
inline constexpr std::size_t abi_vgpr_count = 256;
constexpr bool is_callee_saved_vgpr(std::size_t reg) {
  return reg >= 40 && (reg - 40) % 16 < 8;
}

struct Value {
  std::size_t id;
  bool operator==(const Value&) const = default;
};

enum class Op {
  input,
  constant,
  add,
  sub,
  mul,
  fma,
  max,
  abs,
  le,
  logical_or,
  sqrt_hw,
  lt,
  gt,
  select,
  bit_step,
  fnma,
  select_zero_inf,
  begin_any,
  return_if,
  end_any
};

struct Instruction {
  Op op;
  std::size_t dst;
  std::array<std::size_t, 3> src{};
  float immediate = 0;
};

struct Input {
  Value value;
  std::size_t reg;
};

struct Program {
  std::vector<Instruction> instructions;
  std::vector<Input> inputs;
  std::vector<std::size_t> outputs;
  std::size_t register_count = 0;
};

class Dag {
 public:
  Value input();
  Value constant(float value);
  Value add(Value a, Value b);
  Value sub(Value a, Value b);
  Value mul(Value a, Value b);
  Value fma(Value a, Value b, Value c);
  Value max(Value a, Value b);
  Value abs(Value value);
  Value sqrt(Value value);
  // Predicates use uint32 0/1 bit patterns so kernels can store them directly.
  Value less_equal(Value a, Value b);
  Value logical_or(Value a, Value b);

 private:
  struct Node {
    Op op;
    std::array<Value, 3> operands{};
    float immediate;
  };

  Value append(Op op, std::initializer_list<Value> operands = {}, float immediate = 0);
  enum class ResultKind { values, any };
  Program lower(std::span<const Value> roots, ResultKind result) const;
  std::vector<Node> nodes_;
  friend Program compile(const Dag&, std::span<const Value>);
  friend Program compile_any(const Dag&, std::span<const Value>);
};

// Follows the AMDGPU function ABI above, so the result can be called without knowing
// how it was compiled. Every dag.input() is an argument whether or not it is used, and
// the i-th one arrives in v_i. Only caller-saved VGPRs are written, so no registers need
// saving. `outputs` lists where the results live at block exit; encode_function_gfx1201
// moves them to v0.. for return. At most 32 inputs and outputs, and no spilling.
Program compile(const Dag& dag, std::span<const Value> outputs);

// Evaluate conditions in order until one has nonzero bits. The single output is
// uint32 0/1; an empty list yields 0. Only needed dependencies are evaluated.
Program compile_any(const Dag& dag, std::span<const Value> ordered_conditions);

}  // namespace gfuse

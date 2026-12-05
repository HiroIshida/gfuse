#pragma once

#include <array>
#include <cstddef>
#include <initializer_list>
#include <span>
#include <vector>

namespace gfuse {

struct Value {
  std::size_t id;
  bool operator==(const Value&) const = default;
};

enum class Op { input, constant, add, sub, mul, fma };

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

 private:
  struct Node {
    Op op;
    std::array<Value, 3> operands{};
    float immediate;
  };

  Value append(Op op, std::initializer_list<Value> operands = {}, float immediate = 0);
  std::vector<Node> nodes_;
  friend Program compile(const Dag&, std::span<const Value>);
};

// Inputs are live-in VGPRs; outputs remain live at block exit.
Program compile(const Dag& dag, std::span<const Value> outputs);

}  // namespace gfuse

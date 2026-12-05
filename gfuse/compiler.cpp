#include "gfuse/compiler.hpp"

#include <algorithm>
#include <stdexcept>

namespace gfuse {
namespace {

std::size_t arity(Op op) {
  switch (op) {
    case Op::input:
    case Op::constant:
      return 0;
    case Op::add:
    case Op::sub:
    case Op::mul:
      return 2;
    case Op::fma:
      return 3;
  }
  throw std::invalid_argument("unknown operation");
}

}  // namespace

Program compile(const Dag& dag, std::span<const Value> outputs) {
  for (auto output : outputs) {
    if (output.id >= dag.nodes_.size()) {
      throw std::out_of_range("output refers to an unknown DAG value");
    }
  }

  std::vector<bool> visited(dag.nodes_.size());
  std::vector<Value> order;
  auto visit = [&](auto&& self, Value value) -> void {
    if (visited[value.id]) {
      return;
    }
    visited[value.id] = true;
    const auto& node = dag.nodes_[value.id];
    for (std::size_t i = 0; i < arity(node.op); ++i) {
      self(self, node.operands[i]);
    }
    order.push_back(value);
  };
  for (auto output : outputs) {
    visit(visit, output);
  }

  std::vector<std::size_t> uses(dag.nodes_.size());
  for (auto value : order) {
    const auto& node = dag.nodes_[value.id];
    for (std::size_t i = 0; i < arity(node.op); ++i) {
      ++uses[node.operands[i].id];
    }
  }
  for (auto output : outputs) {
    ++uses[output.id];
  }

  Program program;
  std::vector<std::size_t> registers(dag.nodes_.size());
  std::vector<std::size_t> free_registers;
  auto allocate = [&] {
    if (free_registers.empty()) {
      return program.register_count++;
    }
    auto reg = free_registers.back();
    free_registers.pop_back();
    return reg;
  };

  // Reserve every live-in before DFS can overwrite an input it reaches later.
  for (std::size_t id = 0; id < dag.nodes_.size(); ++id) {
    if (visited[id] && dag.nodes_[id].op == Op::input) {
      registers[id] = allocate();
      program.inputs.push_back({Value{id}, registers[id]});
    }
  }

  for (auto value : order) {
    const auto& node = dag.nodes_[value.id];
    if (node.op == Op::input) {
      continue;
    }
    Instruction instruction{node.op, 0, {}, node.immediate};
    for (std::size_t i = 0; i < arity(node.op); ++i) {
      auto source = node.operands[i];
      instruction.src[i] = registers[source.id];
      if (--uses[source.id] == 0) {
        free_registers.push_back(registers[source.id]);
      }
    }
    instruction.dst = registers[value.id] = allocate();
    program.instructions.push_back(instruction);
  }
  for (auto output : outputs) {
    program.outputs.push_back(registers[output.id]);
  }
  return program;
}

Value Dag::input() {
  return append(Op::input);
}
Value Dag::constant(float value) {
  return append(Op::constant, {}, value);
}
Value Dag::add(Value a, Value b) {
  return append(Op::add, {a, b});
}
Value Dag::sub(Value a, Value b) {
  return append(Op::sub, {a, b});
}
Value Dag::mul(Value a, Value b) {
  return append(Op::mul, {a, b});
}
Value Dag::fma(Value a, Value b, Value c) {
  return append(Op::fma, {a, b, c});
}

Value Dag::append(Op op, std::initializer_list<Value> operands, float immediate) {
  for (auto operand : operands) {
    if (operand.id >= nodes_.size()) {
      throw std::out_of_range("operand refers to an unknown DAG value");
    }
  }
  Node node{op, {}, immediate};
  std::copy(operands.begin(), operands.end(), node.operands.begin());
  nodes_.push_back(node);
  return Value{nodes_.size() - 1};
}

}  // namespace gfuse

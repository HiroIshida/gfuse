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
    case Op::max:
    case Op::le:
    case Op::lt:
    case Op::gt:
    case Op::logical_or:
      return 2;
    case Op::fma:
    case Op::fnma:
    case Op::select:
    case Op::select_zero_inf:
      return 3;
    case Op::abs:
    case Op::sqrt_hw:
    case Op::bit_step:
      return 1;
    default:
      throw std::invalid_argument("expected an arithmetic operation");
  }
}

}  // namespace

Program compile(const Dag& dag, std::span<const Value> outputs) {
  return dag.lower(outputs, Dag::ResultKind::values);
}

Program compile_any(const Dag& dag, std::span<const Value> ordered_conditions) {
  return dag.lower(ordered_conditions, Dag::ResultKind::any);
}

Program Dag::lower(std::span<const Value> roots, ResultKind result) const {
  // Validate the requested roots.
  for (auto output : roots) {
    if (output.id >= nodes_.size()) {
      throw std::out_of_range("output refers to an unknown DAG value");
    }
  }

  // Order nodes so operands come first (post-order DFS); unreachable nodes are dropped.
  // In `any` mode, a return check follows each root.
  struct Step {
    Op op;
    Value value;
  };
  std::vector<bool> visited(nodes_.size());
  std::vector<Step> order;
  auto visit = [&](auto&& self, Value value) -> void {
    if (visited[value.id]) {
      return;
    }
    visited[value.id] = true;
    const auto& node = nodes_[value.id];
    for (std::size_t i = 0; i < arity(node.op); ++i) {
      self(self, node.operands[i]);
    }
    order.push_back({node.op, value});
  };
  for (auto output : roots) {
    visit(visit, output);
    if (result == ResultKind::any) {
      order.push_back({Op::return_if, output});
    }
  }

  // Where each value is used, in order: the position in `order` of every operand occurrence. In
  // `values` mode, outputs get an extra use past the end so they are never freed.
  std::vector<std::vector<std::size_t>> use_positions(nodes_.size());
  for (std::size_t position = 0; position < order.size(); ++position) {
    auto [op, value] = order[position];
    if (op == Op::return_if) {
      use_positions[value.id].push_back(position);
      continue;
    }
    const auto& node = nodes_[value.id];
    for (std::size_t i = 0; i < arity(node.op); ++i) {
      use_positions[node.operands[i].id].push_back(position);
    }
  }
  if (result == ResultKind::values) {
    for (auto output : roots) {
      use_positions[output.id].push_back(order.size());
    }
  }
  std::vector<std::size_t> consumed(nodes_.size());

  std::vector<std::size_t> input_ids;
  for (std::size_t id = 0; id < nodes_.size(); ++id) {
    if (nodes_[id].op == Op::input) {
      input_ids.push_back(id);
    }
  }
  if (input_ids.size() > abi_register_arguments ||
      (result == ResultKind::values && roots.size() > abi_register_arguments)) {
    throw std::runtime_error("more than 32 inputs or outputs; stack passing is unsupported");
  }
  Program program;
  program.register_count = input_ids.size();

  // Register allocator. A value lives in a register, in a stack slot, or both. Arguments are
  // pinned to v0... When no register is free, the live value whose next use is furthest away is
  // evicted (stored first unless a copy already sits in a slot; values never change, so a copy
  // stays valid), and a value needed from its slot is reloaded just before the instruction.
  constexpr auto none = static_cast<std::size_t>(-1);
  std::vector<std::size_t> register_of(nodes_.size(), none);  // value -> register
  std::vector<std::size_t> slot_of(nodes_.size(), none);      // value -> spill slot
  std::vector<std::size_t> owner(abi_vgpr_count, none);       // register -> value
  std::vector<std::size_t> free_registers;
  std::vector<std::size_t> free_slots;
  // Untouched registers in the order they are taken: caller-saved first, since using a
  // callee-saved one costs a save and a restore. Arguments occupy the first v0..v_{n-1}.
  std::vector<std::size_t> fresh_registers;
  for (bool callee_saved : {false, true}) {
    for (auto reg = input_ids.size(); reg < abi_vgpr_count; ++reg) {
      if (is_callee_saved_vgpr(reg) == callee_saved) {
        fresh_registers.push_back(reg);
      }
    }
  }
  std::size_t next_fresh = 0;
  // Values the current instruction reads; they stay in registers while it is being set up.
  std::vector<std::size_t> pinned;
  auto next_use = [&](std::size_t id) { return use_positions[id][consumed[id]]; };
  auto allocate = [&] {
    if (!free_registers.empty()) {
      auto reg = free_registers.back();
      free_registers.pop_back();
      return reg;
    }
    if (next_fresh < fresh_registers.size()) {
      auto reg = fresh_registers[next_fresh++];
      program.register_count = std::max(program.register_count, reg + 1);
      if (is_callee_saved_vgpr(reg)) {
        program.saved_registers.push_back(reg);
      }
      return reg;
    }
    auto victim = none;
    for (std::size_t reg = 0; reg < abi_vgpr_count; ++reg) {
      auto id = owner[reg];
      if (id == none || std::find(pinned.begin(), pinned.end(), id) != pinned.end()) {
        continue;
      }
      if (victim == none || next_use(id) > next_use(owner[victim])) {
        victim = reg;
      }
    }
    if (victim == none) {
      throw std::runtime_error("an instruction needs more than 256 VGPRs");
    }
    auto id = owner[victim];
    if (slot_of[id] == none) {
      if (free_slots.empty()) {
        free_slots.push_back(program.spill_slots++);
      }
      slot_of[id] = free_slots.back();
      free_slots.pop_back();
      program.instructions.push_back({Op::spill, 0, {victim}, 0, slot_of[id]});
    }
    register_of[id] = none;
    owner[victim] = none;
    return victim;
  };
  // Make sure a value is in a register, reloading it from its slot if necessary.
  auto ensure_in_register = [&](std::size_t id) {
    if (register_of[id] == none) {
      auto reg = allocate();
      program.instructions.push_back({Op::reload, reg, {}, 0, slot_of[id]});
      register_of[id] = reg;
      owner[reg] = id;
    }
  };
  // Uses a value once. Operands are consumed before dst is allocated, so dst may reuse a source
  // register.
  auto consume = [&](std::size_t id) {
    auto reg = register_of[id];
    if (++consumed[id] == use_positions[id].size()) {
      free_registers.push_back(reg);
      owner[reg] = none;
      register_of[id] = none;
      if (slot_of[id] != none) {
        free_slots.push_back(slot_of[id]);
        slot_of[id] = none;
      }
    }
    return reg;
  };
  auto define = [&](std::size_t id) {
    auto reg = allocate();
    register_of[id] = reg;
    owner[reg] = id;
    return reg;
  };

  // Pin every argument to its register. Unused ones are free from the start; reserving the used
  // ones now keeps DFS from overwriting an input it reaches later.
  for (std::size_t i = input_ids.size(); i-- > 0;) {
    auto id = input_ids[i];
    program.inputs.push_back({Value{id}, i});
    if (visited[id]) {
      register_of[id] = i;
      owner[i] = id;
    } else {
      free_registers.push_back(i);
    }
  }
  std::reverse(program.inputs.begin(), program.inputs.end());

  // Emit instructions in order, assigning registers as we go.
  if (result == ResultKind::any) {
    program.instructions.push_back({Op::begin_any, 0});
  }
  for (auto [op, value] : order) {
    if (op == Op::return_if) {
      pinned = {value.id};
      ensure_in_register(value.id);
      program.instructions.push_back({Op::return_if, 0, {consume(value.id)}});
      continue;
    }
    const auto& node = nodes_[value.id];
    if (node.op == Op::input) {
      continue;
    }
    pinned.clear();
    for (std::size_t i = 0; i < arity(node.op); ++i) {
      pinned.push_back(node.operands[i].id);
    }
    for (auto id : pinned) {
      ensure_in_register(id);
    }
    Instruction instruction{node.op, 0, {}, node.immediate};
    for (std::size_t i = 0; i < arity(node.op); ++i) {
      instruction.src[i] = consume(node.operands[i].id);
    }
    instruction.dst = define(value.id);
    program.instructions.push_back(instruction);
  }
  // Report where each output ended up.
  pinned.clear();
  if (result == ResultKind::any) {
    auto output = allocate();
    program.instructions.push_back({Op::end_any, output});
    program.outputs.push_back(output);
  } else {
    for (auto output : roots) {
      pinned.push_back(output.id);
    }
    for (auto output : roots) {
      ensure_in_register(output.id);
      program.outputs.push_back(register_of[output.id]);
    }
  }
  std::sort(program.saved_registers.begin(), program.saved_registers.end());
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

Value Dag::max(Value a, Value b) {
  return append(Op::max, {a, b});
}
Value Dag::abs(Value value) {
  return append(Op::abs, {value});
}
Value Dag::less_equal(Value a, Value b) {
  return append(Op::le, {a, b});
}
Value Dag::logical_or(Value a, Value b) {
  return append(Op::logical_or, {a, b});
}

Value Dag::sqrt(Value value) {
  if (value.id >= nodes_.size()) {
    throw std::out_of_range("operand refers to an unknown DAG value");
  }
  // Hardware sqrt can be one ULP off, which changes collision tests at tangency.
  auto small = append(Op::lt, {value, constant(0x1p-96f)});
  auto x = append(Op::select, {small, mul(value, constant(0x1p32f)), value});
  auto estimate = append(Op::sqrt_hw, {x});
  auto below = append(Op::bit_step, {estimate}, -1);
  auto above = append(Op::bit_step, {estimate}, 1);
  auto low_error = append(Op::fnma, {below, estimate, x});
  auto high_error = append(Op::fnma, {above, estimate, x});
  auto zero = constant(0);
  auto result = append(Op::select, {less_equal(low_error, zero), below, estimate});
  result = append(Op::select, {append(Op::gt, {high_error, zero}), above, result});
  result = append(Op::select, {small, mul(result, constant(0x1p-16f)), result});
  return append(Op::select_zero_inf, {x, x, result});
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

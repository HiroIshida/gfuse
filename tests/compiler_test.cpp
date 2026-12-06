#include "gfuse/compiler.hpp"
#include "gfuse/assembler.hpp"
#include "gfuse/gfx1201.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

template <typename Exception, typename F>
void rejects(F function) {
  try {
    function();
  } catch (const Exception&) {
    return;
  }
  throw std::runtime_error("expected an exception");
}

std::vector<float> run(const gfuse::Program& program,
                       std::span<const float> inputs,
                       std::vector<gfuse::Op>* trace = nullptr) {
  require(inputs.size() == program.inputs.size(), "wrong input count");
  std::vector<float> registers(program.register_count);
  std::vector<float> slots(program.spill_slots);
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    registers.at(program.inputs[i].reg) = inputs[i];
  }
  for (const auto& instruction : program.instructions) {
    if (trace) {
      trace->push_back(instruction.op);
    }
    auto source = [&](std::size_t i) { return registers.at(instruction.src[i]); };
    float result;
    switch (instruction.op) {
      case gfuse::Op::spill:
        slots.at(instruction.slot) = source(0);
        continue;
      case gfuse::Op::reload:
        registers.at(instruction.dst) = slots.at(instruction.slot);
        continue;
      case gfuse::Op::begin_any:
        continue;
      case gfuse::Op::return_if:
        if (std::bit_cast<std::uint32_t>(source(0))) {
          return {std::bit_cast<float>(std::uint32_t{1})};
        }
        continue;
      case gfuse::Op::end_any:
        return {0.0f};
      case gfuse::Op::constant:
        result = instruction.immediate;
        break;
      case gfuse::Op::add:
        result = source(0) + source(1);
        break;
      case gfuse::Op::sub:
        result = source(0) - source(1);
        break;
      case gfuse::Op::mul:
        result = source(0) * source(1);
        break;
      case gfuse::Op::fma:
        result = std::fma(source(0), source(1), source(2));
        break;
      case gfuse::Op::fnma:
        result = std::fma(-source(0), source(1), source(2));
        break;
      case gfuse::Op::abs:
        result = std::abs(source(0));
        break;
      case gfuse::Op::max:
        result = std::fmax(source(0), source(1));
        break;
      case gfuse::Op::sqrt_hw:
        result = std::sqrt(source(0));
        break;
      case gfuse::Op::bit_step:
        result = std::bit_cast<float>(std::bit_cast<std::uint32_t>(source(0)) +
                                      static_cast<int>(instruction.immediate));
        break;
      case gfuse::Op::logical_or:
        result = std::bit_cast<float>(std::bit_cast<std::uint32_t>(source(0)) |
                                      std::bit_cast<std::uint32_t>(source(1)));
        break;
      case gfuse::Op::le:
      case gfuse::Op::lt:
      case gfuse::Op::gt: {
        bool predicate = instruction.op == gfuse::Op::le   ? source(0) <= source(1)
                         : instruction.op == gfuse::Op::lt ? source(0) < source(1)
                                                           : source(0) > source(1);
        result = std::bit_cast<float>(static_cast<std::uint32_t>(predicate));
        break;
      }
      case gfuse::Op::select:
        result = std::bit_cast<std::uint32_t>(source(0)) ? source(1) : source(2);
        break;
      case gfuse::Op::select_zero_inf:
        result = source(0) == 0 || source(0) == std::numeric_limits<float>::infinity() ? source(1)
                                                                                       : source(2);
        break;
      case gfuse::Op::input:
        throw std::runtime_error("input should not produce an instruction");
      default:
        throw std::runtime_error("unknown operation");
    }
    registers.at(instruction.dst) = result;
  }
  std::vector<float> outputs;
  for (auto reg : program.outputs) {
    outputs.push_back(registers.at(reg));
  }
  return outputs;
}

void dfs_and_live_inputs() {
  gfuse::Dag dag;
  auto x = dag.input(), y = dag.input(), z = dag.input();
  auto product = dag.mul(y, z);
  auto sum = dag.add(x, y);
  auto result = dag.sub(sum, product);
  dag.add(dag.input(), dag.constant(99));
  auto program = gfuse::compile(dag, std::array{result});

  require(program.instructions.size() == 3, "only reachable operations should be scheduled");
  require(program.instructions[0].op == gfuse::Op::add &&
              program.instructions[1].op == gfuse::Op::mul &&
              program.instructions[2].op == gfuse::Op::sub,
          "DFS should follow operands, not node creation order");
  require(program.inputs.size() == 4 && program.inputs[2].value == z && program.inputs[2].reg == 2,
          "every input is an argument at its declaration position");
  require(program.register_count == 4, "dead inputs should provide space for intermediates");
  require(run(program, std::array{2.0f, 3.0f, 5.0f, 7.0f}) == std::vector{-10.0f},
          "an input reached late in DFS must remain intact");
}

void shared_values_and_outputs() {
  gfuse::Dag dag;
  auto x = dag.input(), y = dag.input();
  auto sum = dag.add(x, y);
  auto square = dag.mul(sum, sum);
  auto result = dag.fma(square, sum, x);
  auto program = gfuse::compile(dag, std::array{sum, result, sum, y});

  require(program.instructions.size() == 3, "shared nodes should be evaluated once");
  require(program.register_count == 4, "outputs and shared values should stay live");
  require(run(program, std::array{2.0f, 3.0f}) == std::vector{5.0f, 127.0f, 5.0f, 3.0f},
          "multiple outputs should survive subsequent instructions");
}

void last_use_reuse() {
  gfuse::Dag dag;
  auto value = dag.input();
  for (int i = 0; i < 16; ++i) {
    value = dag.add(value, value);
  }
  auto program = gfuse::compile(dag, std::array{value});
  require(program.register_count == 1, "a chain should reuse one register");
  require(run(program, std::array{1.0f}) == std::vector{65536.0f},
          "repeated operands must be read before their register is reused");

  gfuse::Dag fma;
  auto x = fma.input();
  auto result = fma.fma(x, x, x);
  program = gfuse::compile(fma, std::array{result});
  require(program.register_count == 1 && run(program, std::array{2.0f}) == std::vector{6.0f},
          "all three FMA operands may share the destination register");
}

void constants_and_passthrough() {
  gfuse::Dag dag;
  auto input = dag.input();
  constexpr std::array<std::uint32_t, 4> bits{0x80000000, 0x7fc01234, 0x7f800000, 0x40490fdb};
  std::vector<gfuse::Value> outputs{input};
  for (auto value : bits) {
    outputs.push_back(dag.constant(std::bit_cast<float>(value)));
  }
  auto program = gfuse::compile(dag, outputs);
  auto result = run(program, std::array{7.0f});
  require(result[0] == 7, "a passthrough input should remain live");
  for (std::size_t i = 0; i < bits.size(); ++i) {
    require(std::bit_cast<std::uint32_t>(result[i + 1]) == bits[i],
            "constant payloads should retain their bits");
  }
  require(gfuse::emit_gfx1201(program).find("0x80000000") != std::string::npos,
          "assembly should preserve negative zero");

  program = gfuse::compile(dag, std::array{input});
  require(program.instructions.empty() && run(program, std::array{7.0f}) == std::vector{7.0f},
          "a passthrough needs no instructions");
  program = gfuse::compile(dag, {});
  require(program.register_count == 1 && program.inputs.size() == 1 &&
              program.instructions.empty() && gfuse::emit_gfx1201(program).empty(),
          "no outputs should require no work");
}

void invalid_values_and_register_limit() {
  gfuse::Dag dag;
  auto x = dag.input();
  rejects<std::out_of_range>([&] { dag.add(x, gfuse::Value{1}); });
  rejects<std::out_of_range>([&] { dag.sqrt(gfuse::Value{1}); });
  rejects<std::out_of_range>([&] { gfuse::compile(dag, std::array{gfuse::Value{1}}); });

  // Keep `count` constants live at once: each is read again after a running sum over all of them.
  auto pressure = [](int count) {
    gfuse::Dag dag;
    auto input = dag.input();
    std::vector<gfuse::Value> values;
    for (int i = 0; i < count; ++i) {
      values.push_back(dag.constant(static_cast<float>(i)));
    }
    auto first = input, second = input;
    for (auto value : values) {
      first = dag.add(first, value);
    }
    for (auto value : values) {
      second = dag.add(second, value);
    }
    return gfuse::compile(dag, std::array{first, second});
  };
  auto program = pressure(100);
  bool touches_callee_saved = false;
  for (const auto& instruction : program.instructions) {
    touches_callee_saved |= gfuse::is_callee_saved_vgpr(instruction.dst);
  }
  require(program.register_count > 100 && !touches_callee_saved,
          "registers should prefer the caller-saved VGPRs");
  require(program.saved_registers.empty() && program.stack_bytes() == 0,
          "a fragment that fits in the caller-saved VGPRs saves nothing");

  // Past the caller-saved VGPRs, callee-saved ones are used and reported for saving.
  auto large = pressure(200);
  require(!large.saved_registers.empty() &&
              std::is_sorted(large.saved_registers.begin(), large.saved_registers.end()) &&
              std::all_of(large.saved_registers.begin(), large.saved_registers.end(),
                          gfuse::is_callee_saved_vgpr) &&
              large.stack_bytes() == 4 * large.saved_registers.size(),
          "callee-saved registers in use should be listed in ascending order");
  std::vector<std::size_t> written;
  for (const auto& instruction : large.instructions) {
    if (gfuse::is_callee_saved_vgpr(instruction.dst)) {
      written.push_back(instruction.dst);
    }
  }
  std::sort(written.begin(), written.end());
  written.erase(std::unique(written.begin(), written.end()), written.end());
  require(written == large.saved_registers, "exactly the written callee-saved registers are saved");

  // The function stores each one on entry and reloads it, after the outputs are in v0.., before
  // returning.
  gfuse::amd::Assembler entry, exit;
  for (std::size_t i = 0; i < large.saved_registers.size(); ++i) {
    entry.scratch_store_b32(gfuse::amd::s32, gfuse::amd::VReg(large.saved_registers[i]),
                            static_cast<int>(4 * i));
  }
  entry.s_add_co_i32(gfuse::amd::s32, gfuse::amd::s32, static_cast<int>(large.stack_bytes()));
  exit.s_add_co_i32(gfuse::amd::s32, gfuse::amd::s32, -static_cast<int>(large.stack_bytes()));
  for (std::size_t i = 0; i < large.saved_registers.size(); ++i) {
    exit.scratch_load_b32(gfuse::amd::VReg(large.saved_registers[i]), gfuse::amd::s32,
                          static_cast<int>(4 * i));
  }
  exit.s_wait_loadcnt(0);
  exit.s_setpc_b64(gfuse::amd::s30);
  auto code = gfuse::encode_function_gfx1201(large);
  auto fragment = gfuse::encode_gfx1201(large);
  require(code.size() > entry.code().size() + exit.code().size() &&
              std::equal(entry.code().begin(), entry.code().end(), code.begin()) &&
              std::equal(exit.code().begin(), exit.code().end(), code.end() - exit.code().size()) &&
              std::equal(fragment.begin(), fragment.end(), code.begin() + entry.code().size()),
          "the function should save on entry and restore before return");

  require(large.spill_slots == 0, "200 live values fit in the registers without spilling");
  require(run(large, std::array{1.0f}) == std::vector(2, 1.0f + 199 * 200 / 2),
          "callee-saved registers should not change the result");
}

gfuse::Program spilled() {
  // Every constant is live until the sums at the end, so 300 of them cannot all be in registers.
  gfuse::Dag dag;
  auto input = dag.input();
  std::vector<gfuse::Value> values;
  for (int i = 0; i < 300; ++i) {
    values.push_back(dag.mul(input, dag.constant(static_cast<float>(i))));
  }
  auto total = values.back();
  for (auto it = values.rbegin() + 1; it != values.rend(); ++it) {
    total = dag.add(*it, total);
  }
  return gfuse::compile(dag, std::array{total, values[7], values[250]});
}

void spilling() {
  auto program = spilled();
  std::size_t spills = 0, reloads = 0;
  for (const auto& instruction : program.instructions) {
    spills += instruction.op == gfuse::Op::spill;
    reloads += instruction.op == gfuse::Op::reload;
  }
  require(spills > 0 && reloads > 0 && program.spill_slots > 0 && program.register_count == 256,
          "300 live values must spill");
  require(program.stack_bytes() == 4 * (program.saved_registers.size() + program.spill_slots),
          "the stack holds the saved registers and the spill slots");
  auto result = run(program, std::array{2.0f});
  require(result == std::vector{2.0f * (299 * 300 / 2), 14.0f, 500.0f},
          "spilled values should come back unchanged");

  // The function stores below s32 after the saves; the fragment stores from s32 itself.
  auto code = gfuse::encode_function_gfx1201(program);
  auto fragment = gfuse::encode_gfx1201(program);
  auto text = gfuse::emit_gfx1201(program);
  require(!code.empty() && code.size() > fragment.size() &&
              text.find("scratch_store_b32") != std::string::npos &&
              text.find("scratch_load_b32") != std::string::npos &&
              text.find("s_wait_loadcnt 0") != std::string::npos,
          "spills should be encoded with scratch accesses and waits");

  // Spilling also works with early returns; values are only evicted, never lost.
  gfuse::Dag wide;
  auto x = wide.input();
  std::vector<gfuse::Value> terms;
  for (int i = 0; i < 300; ++i) {
    terms.push_back(wide.add(x, wide.constant(static_cast<float>(i))));
  }
  auto sum = terms.back();
  for (auto it = terms.rbegin() + 1; it != terms.rend(); ++it) {
    sum = wide.add(*it, sum);
  }
  auto never = wide.less_equal(sum, wide.constant(-1));
  auto always = wide.less_equal(terms[3], sum);
  auto any = gfuse::compile_any(wide, std::array{never, always});
  require(run(any, std::array{1.0f}) == std::vector{std::bit_cast<float>(std::uint32_t{1})},
          "early returns should see spilled values");
}

void abi_arguments_and_returns() {
  require(!gfuse::is_callee_saved_vgpr(39) && gfuse::is_callee_saved_vgpr(40) &&
              gfuse::is_callee_saved_vgpr(47) && !gfuse::is_callee_saved_vgpr(48) &&
              gfuse::is_callee_saved_vgpr(56),
          "callee-saved VGPRs are 8 of every 16 from v40");

  // Unused leading arguments still occupy their registers.
  gfuse::Dag dag;
  auto a = dag.input(), b = dag.input();
  auto program = gfuse::compile(dag, std::array{b});
  require(program.inputs.size() == 2 && program.inputs[1].value == b &&
              program.inputs[1].reg == 1 && program.outputs == std::vector<std::size_t>{1} &&
              program.register_count == 2,
          "the second input must stay in v1");
  (void)a;

  std::vector<gfuse::Value> inputs;
  gfuse::Dag wide;
  for (int i = 0; i < 33; ++i) {
    inputs.push_back(wide.input());
  }
  rejects<std::runtime_error>([&] { gfuse::compile(wide, std::array{inputs[0]}); });
  gfuse::Dag narrow;
  auto x = narrow.input();
  rejects<std::runtime_error>([&] { gfuse::compile(narrow, std::vector(33, x)); });
}

void function_return_moves() {
  // Swap: outputs {y, x} need v0 <-> v1 through a spare register.
  gfuse::Dag dag;
  auto x = dag.input(), y = dag.input();
  auto program = gfuse::compile(dag, std::array{y, x});
  gfuse::amd::Assembler expected;
  expected.v_mov_b32(gfuse::amd::v2, gfuse::amd::v1);
  expected.v_mov_b32(gfuse::amd::v1, gfuse::amd::v0);
  expected.v_mov_b32(gfuse::amd::v0, gfuse::amd::v2);
  expected.s_setpc_b64(gfuse::amd::s30);
  require(gfuse::encode_function_gfx1201(program) == expected.code(),
          "a swap should be broken with one spare register and end with s_setpc_b64");

  // Fan-out and a passthrough in place need no cycle breaking.
  auto fan = gfuse::compile(dag, std::array{x, x, y});
  gfuse::amd::Assembler fan_expected;
  fan_expected.v_mov_b32(gfuse::amd::v2, gfuse::amd::v1);
  fan_expected.v_mov_b32(gfuse::amd::v1, gfuse::amd::v0);
  fan_expected.s_setpc_b64(gfuse::amd::s30);
  require(gfuse::encode_function_gfx1201(fan) == fan_expected.code(),
          "outputs reading the same source should be ordered by dependency");

  gfuse::amd::Assembler only_return;
  only_return.s_setpc_b64(gfuse::amd::s30);
  require(gfuse::encode_function_gfx1201(gfuse::compile(dag, {})) == only_return.code(),
          "an empty function still returns");
}

void collision_math() {
  gfuse::Dag dag;
  auto x = dag.input();
  auto root = dag.sqrt(x);
  auto distance = dag.max(dag.abs(x), dag.constant(0.5f));
  auto hit =
      dag.logical_or(dag.less_equal(x, dag.constant(0)), dag.less_equal(distance, dag.constant(1)));
  auto program = gfuse::compile(dag, std::array{root, hit});
  for (float value :
       {0.0f, -0.0f, 0x1p-149f, 0x1p-100f, 1.0f, 2.0f, std::numeric_limits<float>::max(),
        std::numeric_limits<float>::infinity(), -1.0f, std::numeric_limits<float>::quiet_NaN()}) {
    auto outputs = run(program, std::array{value});
    float expected = std::sqrt(value);
    require(std::isnan(expected) ? std::isnan(outputs[0])
                                 : std::bit_cast<std::uint32_t>(expected) ==
                                       std::bit_cast<std::uint32_t>(outputs[0]),
            "sqrt should preserve rounded values, signed zero, subnormals and infinity");
    auto predicate = value <= 0 || std::fmax(std::abs(value), 0.5f) <= 1;
    require(std::bit_cast<std::uint32_t>(outputs[1]) == static_cast<std::uint32_t>(predicate),
            "collision predicates should produce uint32 zero or one");
  }
}

void early_returns() {
  gfuse::Dag dag;
  auto x = dag.input(), y = dag.input();
  auto square = dag.mul(x, x);
  auto near = dag.less_equal(square, dag.constant(1));
  auto distance = dag.sqrt(dag.add(square, dag.mul(y, y)));
  auto within = dag.less_equal(distance, dag.constant(2));
  auto negative = dag.less_equal(y, dag.constant(0));
  auto program = gfuse::compile_any(dag, std::array{near, near, within, negative});
  for (auto xy : {std::array{0.0f, 4.0f}, std::array{1.5f, 0.5f}, std::array{3.0f, -4.0f},
                  std::array{3.0f, 4.0f}}) {
    std::vector<gfuse::Op> trace;
    auto result = run(program, xy, &trace);
    bool expected = xy[0] * xy[0] <= 1 || std::hypot(xy[0], xy[1]) <= 2 || xy[1] <= 0;
    require(std::bit_cast<std::uint32_t>(result[0]) == static_cast<std::uint32_t>(expected),
            "conditions must share live values across early-return boundaries");
    require((std::count(trace.begin(), trace.end(), gfuse::Op::sqrt_hw) == 0) == (xy[0] == 0),
            "later conditions must not run after an early return");
  }
  require(std::count_if(program.instructions.begin(), program.instructions.end(),
                        [](auto i) { return i.op == gfuse::Op::mul && i.src[0] == i.src[1]; }) == 2,
          "shared arithmetic should be computed once across conditions");

  program = gfuse::compile_any(dag, {});
  require(program.inputs.size() == 2 && run(program, std::array{1.0f, 2.0f}) == std::vector{0.0f},
          "an empty condition sequence must return false");
  auto predicate = gfuse::compile_any(dag, std::array{x});
  require(std::bit_cast<std::uint32_t>(
              run(predicate, std::array{std::bit_cast<float>(7u), 0.0f})[0]) == 1,
          "nonzero predicate bits should be normalized to one");
  rejects<std::out_of_range>([&] { gfuse::compile_any(dag, std::array{gfuse::Value{999}}); });

  gfuse::Dag chain;
  auto input = chain.input();
  std::vector<gfuse::Value> conditions;
  for (int i = 0; i < 64; ++i) {
    conditions.push_back(chain.less_equal(input, chain.constant(static_cast<float>(i))));
  }
  program = gfuse::compile_any(chain, conditions);
  require(program.register_count <= 3, "consumed predicates should not stay live until exit");
}

gfuse::Program arithmetic() {
  gfuse::Dag dag;
  auto x = dag.input(), y = dag.input(), z = dag.input();
  auto product = dag.mul(x, y);
  auto sum = dag.add(product, dag.constant(3.25f));
  auto result = dag.sub(dag.fma(sum, z, y), x);
  return gfuse::compile(dag, std::array{result});
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string_view(argv[1]) == "--assembly") {
      std::cout << ".text\n" << gfuse::emit_gfx1201(arithmetic()) << "s_endpgm\n";
      return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--spill-assembly") {
      std::cout << ".text\n" << gfuse::emit_gfx1201(spilled());
      return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--spill-binary") {
      auto code = gfuse::encode_gfx1201(spilled());
      std::cout.write(reinterpret_cast<const char*>(code.data()), code.size());
      return 0;
    }
    dfs_and_live_inputs();
    shared_values_and_outputs();
    last_use_reuse();
    constants_and_passthrough();
    invalid_values_and_register_limit();
    abi_arguments_and_returns();
    spilling();
    function_return_moves();
    collision_math();
    early_returns();
    require(run(arithmetic(), std::array{2.0f, 3.0f, 5.0f}) == std::vector{47.25f},
            "each supported arithmetic operation should execute correctly");
    std::cout << "gfuse tests passed\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

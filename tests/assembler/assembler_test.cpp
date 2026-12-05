#include "gfuse/assembler.hpp"
#include "gfuse/compiler.hpp"
#include "gfuse/gfx1201.hpp"
#include "tests/assembler/assembler_cases.hpp"

#include <array>
#include <iostream>
#include <string_view>
#include <type_traits>

namespace {
using namespace gfuse::amd;

void require(bool value, const char* message) {
  if (!value) {
    throw std::runtime_error(message);
  }
}

void bytes_and_registers() {
  static_assert(
      !std::is_invocable_v<decltype(&Assembler::v_add_f32), Assembler&, SReg, VReg, VReg>);
  static_assert(
      !std::is_invocable_v<decltype(&Assembler::v_add_f32), Assembler&, VReg, VReg, SReg>);
  Assembler a;
  a.v_add_f32(v6, v4, v5);
  require(a.code() == std::vector<std::uint8_t>{4, 11, 12, 6}, "add should encode gfx1201 bytes");
  auto snapshot = a.code();
  a.s_endpgm();
  require(a.code() == std::vector<std::uint8_t>{4, 11, 12, 6, 0, 0, 0xb0, 0xbf},
          "instructions should append to the code buffer");
  require(snapshot.size() == 4 && Assembler().code().empty(), "copied code should be independent");
  require(v255.index() == 255 && s105.index() == 105,
          "named registers should cover the full range");

  Assembler combined;
  std::vector<std::uint8_t> expected;
  for (const auto& test : assembler_tests::cases) {
    Assembler one;
    test.emit(one);
    require(!one.code().empty() && one.code().size() % 4 == 0, test.assembly);
    expected.insert(expected.end(), one.code().begin(), one.code().end());
    test.emit(combined);
  }
  require(combined.code() == expected, "encoding should not depend on preceding instructions");
}

void rejected_operands() {
  Assembler a;
  a.s_endpgm();
  auto before = a.code();
  auto rejects = [&](auto emit) {
    try {
      emit();
    } catch (const std::logic_error&) {
      require(a.code() == before, "rejected instructions must not leave partial bytes");
      return;
    }
    throw std::runtime_error("invalid operand was accepted");
  };
  rejects([] { VReg(256); });
  rejects([] { VReg(std::size_t{1} << 32); });
  rejects([] { SReg(108); });
  rejects([] { SReg(std::size_t{1} << 32); });
  rejects([&] { a.v_mov_b32(v0, std::int64_t{1} << 32); });
  rejects([&] { a.v_fma_f32(v4, 0x3eaaaaab, v5, 0x3eaaaaac); });
  rejects([&] { a.s_load_b128(s1, s0); });
  rejects([&] { a.s_load_b128(s104, s0); });
  rejects([&] { a.s_load_b128(s0, s0, 2); });
  rejects([&] { a.s_setpc_b64(s1); });
  rejects([&] { a.s_setpc_b64(s105); });
  rejects([&] { a.s_setpc_b64(null); });
  rejects([&] { a.s_cbranch_execz(32768); });
  rejects([&] { a.s_cbranch_execz(-32769); });
  rejects([&] { a.global_load_b64(v255, v0); });
  rejects([&] { a.global_store_b32(v255, v0); });
  rejects([&] { a.global_load_b32(v0, v2, 1 << 23); });
  rejects([&] { a.s_wait_loadcnt(1 << 16); });
  rejects([&] { a.s_wait_alu({.va_vcc = 2}); });
  rejects([&] { a.s_delay_alu(Dependency::VALU_DEP_1, Dependency::NONE, 8); });
  rejects([&] { a.vopd(v_dual_add_f32(v4, v6, v7), v_dual_mul_f32(v6, v8, v9)); });
  rejects([&] { a.vopd(v_dual_add_f32(v4, v6, v7), v_dual_mul_f32(v5, v10, v9)); });
}

void compiler_uses_assembler() {
  gfuse::Dag dag;
  auto x = dag.input(), y = dag.input();
  auto sum = dag.add(x, y);
  auto result = dag.fma(sum, sum, dag.constant(3.25f));
  auto program = gfuse::compile(dag, std::array{result});
  Assembler expected;
  expected.v_add_f32(v1, v0, v1);
  expected.v_mov_b32(v0, 3.25);
  expected.v_fma_f32(v0, v1, v1, v0);
  require(gfuse::encode_gfx1201(program) == expected.code(),
          "DAG compilation should use the same instruction encoding as the public assembler");
  require(gfuse::encode_gfx1201(gfuse::compile(dag, {})).empty(),
          "an empty DAG should emit no bytes");
}

gfuse::Program collision_program() {
  gfuse::Dag dag;
  auto x = dag.input(), y = dag.input();
  auto distance = dag.sqrt(dag.add(dag.mul(x, x), dag.mul(y, y)));
  auto hit = dag.less_equal(dag.max(distance, dag.abs(x)), dag.constant(1));
  return gfuse::compile(dag, std::array{dag.logical_or(hit, dag.less_equal(y, x))});
}

gfuse::Program branching_program() {
  gfuse::Dag dag;
  auto x = dag.input(), y = dag.input();
  auto square = dag.mul(x, x);
  auto first = dag.less_equal(square, dag.constant(1));
  auto second = dag.less_equal(dag.sqrt(dag.add(square, dag.mul(y, y))), dag.constant(3.25f));
  return gfuse::compile_any(dag, std::array{first, second});
}

void branch_range() {
  gfuse::Program program;
  program.register_count = 1;
  program.outputs = {0};
  program.instructions = {{gfuse::Op::begin_any, 0}, {gfuse::Op::return_if, 0, {0}}};
  program.instructions.insert(program.instructions.end(), 32768, {gfuse::Op::add, 0, {0, 0}});
  program.instructions.push_back({gfuse::Op::end_any, 0});
  try {
    gfuse::encode_gfx1201(program);
  } catch (const std::out_of_range&) {
    return;
  }
  throw std::runtime_error("an out-of-range branch must not silently wrap its displacement");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string_view(argv[1]) == "--assembly") {
      std::cout << ".text\n";
      for (const auto& test : assembler_tests::cases) {
        std::cout << test.assembly << '\n';
      }
      std::cout << gfuse::emit_gfx1201(collision_program());
      std::cout << gfuse::emit_gfx1201(branching_program());
      std::cout << gfuse::emit_gfx1201(branching_program());
      std::cout << gfuse::emit_gfx1201(gfuse::compile_any(gfuse::Dag{}, {}));
      return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--binary") {
      Assembler a;
      for (const auto& test : assembler_tests::cases) {
        test.emit(a);
      }
      std::cout.write(reinterpret_cast<const char*>(a.code().data()), a.code().size());
      for (const auto& program : {collision_program(), branching_program(), branching_program(),
                                  gfuse::compile_any(gfuse::Dag{}, {})}) {
        auto code = gfuse::encode_gfx1201(program);
        std::cout.write(reinterpret_cast<const char*>(code.data()), code.size());
      }
      return 0;
    }
    bytes_and_registers();
    rejected_operands();
    compiler_uses_assembler();
    branch_range();
    std::cout << "assembler tests passed\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

#include "gfuse/assembler.hpp"
#include "gfuse/compiler.hpp"
#include "gfuse/gfx1201.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/operators.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
using namespace nb::literals;

namespace {
void bind_amd(nb::module_& module);
}

NB_MODULE(_core, module) {
  using namespace gfuse;
  nb::class_<Value>(module, "Value")
      .def_ro("id", &Value::id)
      .def(nb::self == nb::self, nb::sig("def __eq__(self, other: object, /) -> bool"));
  nb::class_<Dag>(module, "Dag")
      .def(nb::init<>())
      .def("input", &Dag::input)
      .def("constant", &Dag::constant, "value"_a)
      .def("add", &Dag::add, "a"_a, "b"_a)
      .def("sub", &Dag::sub, "a"_a, "b"_a)
      .def("mul", &Dag::mul, "a"_a, "b"_a)
      .def("fma", &Dag::fma, "a"_a, "b"_a, "c"_a)
      .def("max", &Dag::max, "a"_a, "b"_a)
      .def("abs", &Dag::abs, "value"_a)
      .def("sqrt", &Dag::sqrt, "value"_a)
      .def("less_equal", &Dag::less_equal, "a"_a, "b"_a)
      .def("logical_or", &Dag::logical_or, "a"_a, "b"_a);
  nb::class_<Input>(module, "Input").def_ro("value", &Input::value).def_ro("reg", &Input::reg);
  nb::class_<Program>(module, "Program")
      .def_ro("register_count", &Program::register_count)
      .def_prop_ro("inputs", [](const Program& program) { return program.inputs; })
      .def_prop_ro("outputs", [](const Program& program) { return program.outputs; })
      .def_prop_ro("saved_registers",
                   [](const Program& program) { return program.saved_registers; })
      .def_ro("spill_slots", &Program::spill_slots)
      .def_prop_ro("stack_bytes", [](const Program& program) { return program.stack_bytes(); });
  module.def(
      "compile",
      [](const Dag& dag, const std::vector<Value>& outputs) { return compile(dag, outputs); },
      "dag"_a, "outputs"_a);
  module.def(
      "compile_any",
      [](const Dag& dag, const std::vector<Value>& conditions) {
        return compile_any(dag, conditions);
      },
      "dag"_a, "ordered_conditions"_a,
      "Evaluate conditions in order, yielding uint32 1 at the first nonzero bit pattern, else 0.");
  module.def("emit_gfx1201", &emit_gfx1201, "program"_a);
  module.def(
      "encode_gfx1201",
      [](const Program& program) {
        auto code = encode_gfx1201(program);
        return nb::bytes(code.data(), code.size());
      },
      "program"_a,
      "Encode a wave32 fragment. Clobbers VCC/SCC, and s4 for compile_any; preserves EXEC. "
      "The caller supplies the function ABI and return instruction.");
  module.def(
      "encode_function_gfx1201",
      [](const Program& program) {
        auto code = encode_function_gfx1201(program);
        return nb::bytes(code.data(), code.size());
      },
      "program"_a,
      "Encode a complete AMDGPU device function: arguments arrive in v0.. in dag.input() order, "
      "results return in v0.., and it returns through s[30:31]. Writes only caller-saved "
      "registers, VCC, SCC and s4.");

  auto amd = module.def_submodule("amd");
  bind_amd(amd);
}

namespace {

void bind_amd(nb::module_& module) {
  using namespace gfuse::amd;
  nb::class_<Negated>(module, "Negated");
  nb::class_<VReg>(module, "VReg")
      .def(nb::init<std::size_t>(), "index"_a)
      .def_prop_ro("index", &VReg::index)
      .def(-nb::self)
      .def(nb::self == nb::self, nb::sig("def __eq__(self, other: object, /) -> bool"));
  nb::class_<SReg>(module, "SReg")
      .def(nb::init<std::size_t>(), "index"_a)
      .def_prop_ro("index", &SReg::index)
      .def(-nb::self)
      .def(nb::self == nb::self, nb::sig("def __eq__(self, other: object, /) -> bool"));
  for (std::size_t i = 0; i < 256; ++i) {
    module.attr(("v" + std::to_string(i)).c_str()) = VReg(i);
  }
  for (std::size_t i = 0; i < 106; ++i) {
    module.attr(("s" + std::to_string(i)).c_str()) = SReg(i);
  }
  module.attr("vcc_lo") = vcc_lo;
  module.attr("vcc_hi") = vcc_hi;
  module.attr("ttmp9") = ttmp9;
  module.attr("null") = null;
  module.attr("exec_lo") = exec_lo;
  module.attr("exec_hi") = exec_hi;
  nb::enum_<Dependency>(module, "Dependency")
      .value("NONE", Dependency::NONE)
      .value("VALU_DEP_1", Dependency::VALU_DEP_1)
      .value("VALU_DEP_2", Dependency::VALU_DEP_2)
      .value("VALU_DEP_3", Dependency::VALU_DEP_3)
      .value("VALU_DEP_4", Dependency::VALU_DEP_4)
      .value("TRANS32_DEP_1", Dependency::TRANS32_DEP_1)
      .value("TRANS32_DEP_2", Dependency::TRANS32_DEP_2)
      .value("TRANS32_DEP_3", Dependency::TRANS32_DEP_3);
  nb::class_<DualInstruction>(module, "DualInstruction");
  module.def("v_dual_fmac_f32", &v_dual_fmac_f32, "dst"_a, "a"_a.noconvert(), "b"_a);
  module.def("v_dual_mul_f32", &v_dual_mul_f32, "dst"_a, "a"_a.noconvert(), "b"_a);
  module.def("v_dual_add_f32", &v_dual_add_f32, "dst"_a, "a"_a.noconvert(), "b"_a);
  module.def("v_dual_sub_f32", &v_dual_sub_f32, "dst"_a, "a"_a.noconvert(), "b"_a);
  module.def("v_dual_subrev_f32", &v_dual_subrev_f32, "dst"_a, "a"_a.noconvert(), "b"_a);
  module.def("v_dual_max_num_f32", &v_dual_max_num_f32, "dst"_a, "a"_a.noconvert(), "b"_a);

  constexpr AluWait wait;
  nb::class_<Assembler>(module, "Assembler")
      .def(nb::init<>())
      .def("code",
           [](const Assembler& assembler) {
             const auto& code = assembler.code();
             return nb::bytes(code.data(), code.size());
           })
      .def("v_mov_b32", &Assembler::v_mov_b32, "dst"_a, "a"_a.noconvert())
      .def("v_add_f32", &Assembler::v_add_f32, "dst"_a, "a"_a.noconvert(), "b"_a)
      .def("v_sub_f32", &Assembler::v_sub_f32, "dst"_a, "a"_a.noconvert(), "b"_a)
      .def("v_subrev_f32", &Assembler::v_subrev_f32, "dst"_a, "a"_a.noconvert(), "b"_a)
      .def("v_mul_f32", &Assembler::v_mul_f32, "dst"_a, "a"_a.noconvert(), "b"_a)
      .def("v_max_num_f32", &Assembler::v_max_num_f32, "dst"_a, "a"_a.noconvert(), "b"_a)
      .def("v_lshlrev_b32", &Assembler::v_lshlrev_b32, "dst"_a, "a"_a.noconvert(), "b"_a)
      .def("v_and_b32", &Assembler::v_and_b32, "dst"_a, "a"_a.noconvert(), "b"_a)
      .def("v_or_b32", &Assembler::v_or_b32, "dst"_a, "a"_a.noconvert(), "b"_a)
      .def("v_xor_b32", &Assembler::v_xor_b32, "dst"_a, "a"_a.noconvert(), "b"_a)
      .def("v_add_nc_u32", &Assembler::v_add_nc_u32, "dst"_a, "a"_a.noconvert(), "b"_a)
      .def("v_fmac_f32", &Assembler::v_fmac_f32, "dst"_a, "a"_a.noconvert(), "b"_a)
      .def("v_sqrt_f32", &Assembler::v_sqrt_f32, "dst"_a, "a"_a.noconvert())
      .def("v_fma_f32", &Assembler::v_fma_f32, "dst"_a, "a"_a.noconvert(), "b"_a.noconvert(),
           "c"_a.noconvert())
      .def("v_mul_lo_u32", &Assembler::v_mul_lo_u32, "dst"_a, "a"_a.noconvert(), "b"_a.noconvert())
      .def("v_cndmask_b32_e64", &Assembler::v_cndmask_b32_e64, "dst"_a, "a"_a.noconvert(),
           "b"_a.noconvert(), "condition"_a)
      .def("v_add_co_u32", &Assembler::v_add_co_u32, "dst"_a, "carry"_a, "a"_a.noconvert(),
           "b"_a.noconvert())
      .def("v_add_co_ci_u32_e64", &Assembler::v_add_co_ci_u32_e64, "dst"_a, "carry"_a,
           "a"_a.noconvert(), "b"_a.noconvert(), "carry_in"_a)
      .def("v_cmp_lt_f32", &Assembler::v_cmp_lt_f32, "dst"_a, "a"_a.noconvert(), "b"_a.noconvert())
      .def("v_cmp_eq_f32", &Assembler::v_cmp_eq_f32, "dst"_a, "a"_a.noconvert(), "b"_a.noconvert())
      .def("v_cmp_le_f32", &Assembler::v_cmp_le_f32, "dst"_a, "a"_a.noconvert(), "b"_a.noconvert())
      .def("v_cmp_gt_f32", &Assembler::v_cmp_gt_f32, "dst"_a, "a"_a.noconvert(), "b"_a.noconvert())
      .def("v_cmp_ge_f32", &Assembler::v_cmp_ge_f32, "dst"_a, "a"_a.noconvert(), "b"_a.noconvert())
      .def("v_cmp_ne_u32", &Assembler::v_cmp_ne_u32, "dst"_a, "a"_a.noconvert(), "b"_a.noconvert())
      .def("v_cmp_class_f32", &Assembler::v_cmp_class_f32, "dst"_a, "a"_a.noconvert(),
           "b"_a.noconvert())
      .def("s_lshl_b32", &Assembler::s_lshl_b32, "dst"_a, "a"_a.noconvert(), "b"_a.noconvert())
      .def("s_or_b32", &Assembler::s_or_b32, "dst"_a, "a"_a.noconvert(), "b"_a.noconvert())
      .def("s_mov_b32", &Assembler::s_mov_b32, "dst"_a, "a"_a.noconvert())
      .def("s_andn2_b32", &Assembler::s_andn2_b32, "dst"_a, "a"_a.noconvert(), "b"_a.noconvert())
      .def("s_cbranch_execz", &Assembler::s_cbranch_execz, "offset"_a)
      .def("s_load_b128", &Assembler::s_load_b128, "dst"_a, "base"_a, "offset"_a = 0)
      .def("global_load_b32", &Assembler::global_load_b32, "dst"_a, "address"_a, "offset"_a = 0)
      .def("global_load_b64", &Assembler::global_load_b64, "dst"_a, "address"_a, "offset"_a = 0)
      .def("global_load_b96", &Assembler::global_load_b96, "dst"_a, "address"_a, "offset"_a = 0)
      .def("global_load_b128", &Assembler::global_load_b128, "dst"_a, "address"_a, "offset"_a = 0)
      .def("global_store_b32", &Assembler::global_store_b32, "address"_a, "data"_a, "offset"_a = 0)
      .def("scratch_load_b32", &Assembler::scratch_load_b32, "dst"_a, "base"_a, "offset"_a = 0)
      .def("scratch_store_b32", &Assembler::scratch_store_b32, "base"_a, "data"_a, "offset"_a = 0)
      .def("s_add_co_i32", &Assembler::s_add_co_i32, "dst"_a, "a"_a.noconvert(), "b"_a.noconvert())
      .def("s_wait_storecnt", &Assembler::s_wait_storecnt, "count"_a)
      .def("s_wait_loadcnt", &Assembler::s_wait_loadcnt, "count"_a)
      .def("s_wait_kmcnt", &Assembler::s_wait_kmcnt, "count"_a)
      .def(
          "s_wait_alu",
          [](Assembler& assembler, unsigned sa_sdst, unsigned va_vcc, unsigned vm_vsrc,
             unsigned hold_cnt, unsigned va_ssrc, unsigned va_sdst, unsigned va_vdst) {
            assembler.s_wait_alu({sa_sdst, va_vcc, vm_vsrc, hold_cnt, va_ssrc, va_sdst, va_vdst});
          },
          nb::kw_only(), "sa_sdst"_a = wait.sa_sdst, "va_vcc"_a = wait.va_vcc,
          "vm_vsrc"_a = wait.vm_vsrc, "hold_cnt"_a = wait.hold_cnt, "va_ssrc"_a = wait.va_ssrc,
          "va_sdst"_a = wait.va_sdst, "va_vdst"_a = wait.va_vdst)
      .def("s_delay_alu", &Assembler::s_delay_alu, "first"_a, "second"_a = Dependency::NONE,
           "skip"_a = 0)
      .def("s_setpc_b64", &Assembler::s_setpc_b64, "address"_a)
      .def("s_endpgm", &Assembler::s_endpgm)
      .def("vopd", &Assembler::vopd, "x"_a, "y"_a);
}

}  // namespace

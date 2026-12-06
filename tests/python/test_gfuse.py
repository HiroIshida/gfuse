import importlib
import struct

import pytest

import gfuse
from gfuse import amd


def test_compile_and_input_output_mapping() -> None:
    dag = gfuse.Dag()
    x, y = dag.input(), dag.input()
    result = dag.add(x, y)
    program = gfuse.compile(dag, [result, result])
    del dag

    assert program.register_count == 2
    assert [(item.value, item.reg) for item in program.inputs] == [(x, 0), (y, 1)]
    assert program.outputs == [1, 1]
    assert "v_add_f32_e32 v1, v0, v1" in gfuse.emit_gfx1201(program)
    assembler = amd.Assembler()
    assembler.v_add_f32(amd.v1, amd.v0, amd.v1)
    assert gfuse.encode_gfx1201(program) == assembler.code()
    assert not hasattr(program, "instructions")
    assert not hasattr(gfuse, "Instruction")
    with pytest.raises(AttributeError):
        setattr(program, "register_count", 99)

    inputs, outputs = program.inputs, program.outputs
    inputs.clear()
    outputs[0] = 99
    assert len(program.inputs) == 2
    assert program.outputs == [1, 1]


def test_arithmetic_empty_and_passthrough() -> None:
    dag = gfuse.Dag()
    x, y = dag.input(), dag.input()
    result = dag.fma(dag.sub(x, y), dag.mul(x, y), dag.constant(3.25))
    program = gfuse.compile(dag, (result,))
    assembly = gfuse.emit_gfx1201(program)
    for mnemonic in ("v_sub_f32", "v_mul_f32", "v_fma_f32", "v_mov_b32"):
        assert mnemonic in assembly
    assert isinstance(gfuse.encode_gfx1201(program), bytes)

    passthrough = gfuse.compile(dag, [y])
    assert [(item.value, item.reg) for item in passthrough.inputs][1] == (y, 1)
    assert passthrough.outputs == [1]
    assert passthrough.register_count == 2
    assert gfuse.encode_gfx1201(passthrough) == b""
    empty = gfuse.compile(dag, [])
    assert empty.register_count == 2
    assert len(empty.inputs) == 2
    assert empty.outputs == []
    assert gfuse.encode_gfx1201(empty) == b""
    assert gfuse.emit_gfx1201(empty) == ""


@pytest.mark.parametrize("value", [0.0, -0.0, 3.25, float("inf"), float("nan")])
def test_float_constants(value: float) -> None:
    dag = gfuse.Dag()
    program = gfuse.compile(dag, [dag.constant(value)])
    assembler = amd.Assembler()
    assembler.v_mov_b32(amd.v0, struct.unpack("<I", struct.pack("<f", value))[0])
    assert gfuse.encode_gfx1201(program) == assembler.code()


def test_assembler_operands_and_owned_bytes() -> None:
    assert importlib.import_module("gfuse.amd") is amd
    assert amd.VReg(255) == amd.v255
    assert amd.SReg(105) == amd.s105
    assembler = amd.Assembler()
    assert assembler.code() == b""
    assembler.v_add_f32(amd.v6, amd.v4, amd.v5)
    assembler.v_mul_f32(amd.v7, 2.0, amd.v6)
    assembler.v_fma_f32(amd.v4, -amd.v5, amd.v6, amd.v7)
    snapshot = assembler.code()
    assembler.s_endpgm()
    assert snapshot == bytes.fromhex("04 0b 0c 06 f4 0c 0e 10 04 00 13 d6 05 0d 1e 24")
    assert assembler.code() == snapshot + bytes.fromhex("00 00 b0 bf")

    assembler = amd.Assembler()
    assembler.v_mov_b32(amd.v0, 1)
    integer = assembler.code()
    assembler = amd.Assembler()
    assembler.v_mov_b32(amd.v0, 1.0)
    assert assembler.code() != integer


def test_assembler_defaults_and_composite_operands() -> None:
    assembler = amd.Assembler()
    assembler.s_load_b128(amd.s0, amd.s0)
    assembler.global_load_b32(amd.v4, amd.v2)
    assembler.v_add_co_u32(amd.v2, amd.vcc_lo, amd.s0, amd.v1)
    assembler.vopd(
        amd.v_dual_add_f32(amd.v4, amd.v6, amd.v7),
        amd.v_dual_mul_f32(amd.v5, amd.v8, amd.v9),
    )
    assembler.s_wait_alu(va_vcc=0)
    assembler.s_delay_alu(amd.Dependency.VALU_DEP_1)
    assert assembler.code()[-8:] == bytes.fromhex("9d ff 88 bf 01 00 87 bf")
    assembler.s_setpc_b64(amd.s30)
    assert assembler.code()[-4:] == bytes.fromhex("1e 48 80 be")


def test_cpp_errors_propagate() -> None:
    dag = gfuse.Dag()
    with pytest.raises(IndexError, match="unknown DAG value"):
        gfuse.compile(gfuse.Dag(), [dag.input()])
    with pytest.raises(RuntimeError, match="32 inputs"):
        gfuse.compile(dag, [dag.input() for _ in range(33)])
    with pytest.raises(IndexError, match="VGPR"):
        amd.VReg(256)

    assembler = amd.Assembler()
    with pytest.raises(ValueError, match="literal"):
        assembler.v_fma_f32(amd.v0, 0x3EAAAAAB, amd.v1, 0x3EAAAAAC)
    with pytest.raises(TypeError):
        assembler.v_mov_b32(amd.v0, 1 << 100)
    with pytest.raises(TypeError):
        assembler.v_add_f32(amd.s0, amd.v0, amd.v1)  # type: ignore[arg-type]
    assert assembler.code() == b""


def test_sqrt_rejects_unknown_input_before_expanding() -> None:
    source = gfuse.Dag()
    dag = gfuse.Dag()
    with pytest.raises(IndexError, match="unknown DAG value"):
        dag.sqrt(source.input())
    assert dag.input().id == 0


def test_ordered_early_returns() -> None:
    dag = gfuse.Dag()
    x, y = dag.input(), dag.input()
    square = dag.mul(x, x)
    conditions = [
        dag.less_equal(square, dag.constant(1)),
        dag.less_equal(dag.sqrt(dag.add(square, dag.mul(y, y))), dag.constant(2)),
    ]
    program = gfuse.compile_any(dag, ordered_conditions=conditions)
    assert [item.value for item in program.inputs] == [x, y]
    assert len(program.outputs) == 1
    assembly = gfuse.emit_gfx1201(program)
    assert assembly.count("s_cbranch_execz") == 2
    assert assembly.index("s_cbranch_execz") < assembly.index("v_sqrt_f32")
    assert gfuse.encode_gfx1201(program)
    empty = gfuse.compile_any(dag, [])
    assert [item.reg for item in empty.inputs] == [0, 1]
    assert empty.outputs == [0]
    with pytest.raises(IndexError, match="unknown DAG value"):
        gfuse.compile_any(gfuse.Dag(), conditions)

    assembler = amd.Assembler()
    assembler.s_mov_b32(amd.s4, amd.exec_lo)
    assembler.s_andn2_b32(amd.exec_lo, amd.exec_lo, amd.vcc_lo)
    assembler.s_cbranch_execz(-1)
    assert assembler.code() == bytes.fromhex("7e 00 84 be 7e 6a 7e 91 ff ff a5 bf")


def test_function_follows_the_amdgpu_abi() -> None:
    dag = gfuse.Dag()
    x, y = dag.input(), dag.input()
    program = gfuse.compile(dag, [y, x])
    # Arguments arrive in v0/v1, results return in v0/v1, and the swap goes through a spare VGPR.
    expected = amd.Assembler()
    expected.v_mov_b32(amd.v2, amd.v1)
    expected.v_mov_b32(amd.v1, amd.v0)
    expected.v_mov_b32(amd.v0, amd.v2)
    expected.s_setpc_b64(amd.s30)
    assert gfuse.encode_function_gfx1201(program) == expected.code()

    # The function is the fragment plus a return.
    assert gfuse.encode_function_gfx1201(program).startswith(gfuse.encode_gfx1201(program))

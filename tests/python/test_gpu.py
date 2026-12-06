import ctypes as ct
import math
import struct
import subprocess
from pathlib import Path

import pytest

import gfuse
from gfuse import linalg


@pytest.fixture(scope="module")
def gpu_runner(tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest) -> ct.CDLL:
    if not request.config.getoption("--run-gpu"):
        pytest.skip("requires --run-gpu and a gfx1201 GPU")
    library = tmp_path_factory.mktemp("gpu") / "predicate.so"
    subprocess.run(
        [
            "/opt/rocm/bin/hipcc",
            "-O2",
            "-fgpu-rdc",
            "--offload-arch=gfx1201",
            "-shared",
            "-fPIC",
            str(Path(__file__).with_name("predicate.hip")),
            "-L/opt/rocm/lib",
            "-lhsa-runtime64",
            "-o",
            str(library),
        ],
        check=True,
    )
    runner = ct.CDLL(str(library))
    runner.run_predicate.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.POINTER(ct.c_float),
        ct.POINTER(ct.c_float),
        ct.POINTER(ct.c_uint32),
        ct.c_uint,
        ct.c_uint32,
        ct.c_size_t,
    ]
    runner.run_predicate.restype = ct.c_char_p
    return runner


def test_early_returns_on_gpu(gpu_runner: ct.CDLL) -> None:
    dag = gfuse.Dag()
    x, y = dag.input(), dag.input()
    square = dag.mul(x, x)
    first = dag.less_equal(square, dag.constant(1))
    second = dag.less_equal(dag.sqrt(dag.add(square, dag.mul(y, y))), dag.constant(2))
    third = dag.less_equal(y, dag.constant(0))
    conditions = [first, first, second, third]
    samples = [(0.0, 4.0), (1.5, 0.5), (3.0, -4.0), (3.0, 4.0), (float("nan"), 4.0)]
    # Homogeneous waves exercise the taken branch; mixed waves keep later stages active.
    for selected in [conditions, []]:
        program = gfuse.compile_any(dag, selected)
        code = gfuse.encode_function_gfx1201(program)
        for pattern in [[sample] for sample in samples] + [samples]:
            count = 131
            pairs = [pattern[i % len(pattern)] for i in range(count)]
            xs = (ct.c_float * count)(*(a for a, _ in pairs))
            ys = (ct.c_float * count)(*(b for _, b in pairs))
            output = (ct.c_uint32 * count)()
            for mask in [0xFFFFFFFF, 0xAAAAAAAA, 0x80000001, 0]:
                error = gpu_runner.run_predicate(
                    ct.create_string_buffer(code),
                    len(code),
                    xs,
                    ys,
                    output,
                    count,
                    mask,
                    program.stack_bytes,
                )
                assert error is None, error
                expected = [
                    10 + int(bool(selected) and (a * a <= 1 or math.hypot(a, b) <= 2 or b <= 0))
                    if mask & (1 << (i % 32))
                    else 0x12340000 + i
                    for i, (a, b) in enumerate(pairs)
                ]
                assert list(output) == expected, (pattern, mask, bool(selected))


def test_linalg_rotation_order_and_matrix_convention(gpu_runner: ct.CDLL) -> None:
    dag = gfuse.Dag()
    cosine, sine = dag.input(), dag.input()
    zero, half = dag.constant(0), dag.constant(math.sqrt(0.5))
    q = linalg.quaternion_mul(dag, (half, zero, zero, half), (zero, zero, sine, cosine))
    v = (dag.constant(1), dag.constant(2), dag.constant(3))
    outputs = (
        *linalg.quaternion_rotate(dag, q, v),
        *linalg.matvec(dag, linalg.quaternion_matrix(dag, q), v),
        *linalg.cross(dag, v, (dag.constant(4), dag.constant(5), dag.constant(6))),
    )
    angles = [-2.7, -math.pi / 2, 0, 0.4, math.pi / 2, math.pi]
    expected = []
    for angle in angles:
        rotated = (math.cos(angle) - 2 * math.sin(angle), -3, math.sin(angle) + 2 * math.cos(angle))
        expected.append((*rotated, *rotated, -3, 6, -3))
    count = len(angles)
    xs = (ct.c_float * count)(*(math.cos(angle / 2) for angle in angles))
    ys = (ct.c_float * count)(*(math.sin(angle / 2) for angle in angles))
    result = (ct.c_uint32 * count)()
    for component, value in enumerate(outputs):
        program = gfuse.compile(dag, [value])
        code = gfuse.encode_function_gfx1201(program)
        error = gpu_runner.run_predicate(
            ct.create_string_buffer(code),
            len(code),
            xs,
            ys,
            result,
            count,
            0xFFFFFFFF,
            program.stack_bytes,
        )
        assert error is None, error
        # The shared harness returns the raw v0 bits plus a post-call sentinel.
        actual = [
            struct.unpack("<f", struct.pack("<I", (bits - 10) & 0xFFFFFFFF))[0] for bits in result
        ]
        assert actual == pytest.approx([row[component] for row in expected], abs=4e-6)


@pytest.mark.parametrize("term_count", [200, 300, 600])
def test_register_pressure_on_gpu(gpu_runner: ct.CDLL, term_count: int) -> None:
    # Every term stays live until the right-nested sum unwinds. 200 terms need more than the 144
    # caller-saved VGPRs, so callee-saved ones are saved and restored; more than 256 spill to the
    # stack. The kernel keeps values across the call and checks that they survive.
    dag = gfuse.Dag()
    x, y = dag.input(), dag.input()
    terms = [dag.fma(x, dag.constant(float(k)), y) for k in range(term_count)]
    total = terms[-1]
    for term in reversed(terms[:-1]):
        total = dag.add(term, total)
    program = gfuse.compile(dag, [total])
    assert program.saved_registers
    assert (program.spill_slots > 0) == (term_count > 256)
    assert program.stack_bytes == 4 * (len(program.saved_registers) + program.spill_slots)
    code = gfuse.encode_function_gfx1201(program)

    samples = [(1.0, 2.0), (-3.0, 5.0), (0.0, 7.0), (2.0, -1.0)]
    count = 131
    pairs = [samples[i % len(samples)] for i in range(count)]
    xs = (ct.c_float * count)(*(a for a, _ in pairs))
    ys = (ct.c_float * count)(*(b for _, b in pairs))
    output = (ct.c_uint32 * count)()
    error = gpu_runner.run_predicate(
        ct.create_string_buffer(code),
        len(code),
        xs,
        ys,
        output,
        count,
        0xFFFFFFFF,
        program.stack_bytes,
    )
    assert error is None, error
    for i, (a, b) in enumerate(pairs):
        total_value = sum(a * k + b for k in range(term_count))  # exact: small integers
        bits = struct.unpack("<I", struct.pack("<f", total_value))[0]
        assert output[i] == bits + 10, (i, hex(output[i]))

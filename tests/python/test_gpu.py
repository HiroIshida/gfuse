import ctypes as ct
import math
import subprocess
from pathlib import Path

import pytest

import gfuse
from gfuse import amd


def test_early_returns_on_gpu(tmp_path: Path, request: pytest.FixtureRequest) -> None:
    if not request.config.getoption("--run-gpu"):
        pytest.skip("requires --run-gpu and a gfx1201 GPU")
    library = tmp_path / "predicate.so"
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
    ]
    runner.run_predicate.restype = ct.c_char_p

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
        assert program.register_count < 32
        epilogue = amd.Assembler()
        epilogue.v_mov_b32(amd.v0, amd.VReg(program.outputs[0]))
        epilogue.s_setpc_b64(amd.s30)
        code = gfuse.encode_gfx1201(program) + epilogue.code()
        for pattern in [[sample] for sample in samples] + [samples]:
            count = 131
            pairs = [pattern[i % len(pattern)] for i in range(count)]
            xs = (ct.c_float * count)(*(a for a, _ in pairs))
            ys = (ct.c_float * count)(*(b for _, b in pairs))
            output = (ct.c_uint32 * count)()
            for mask in [0xFFFFFFFF, 0xAAAAAAAA, 0x80000001, 0]:
                error = runner.run_predicate(
                    ct.create_string_buffer(code), len(code), xs, ys, output, count, mask
                )
                assert error is None, error
                expected = [
                    10 + int(bool(selected) and (a * a <= 1 or math.hypot(a, b) <= 2 or b <= 0))
                    if mask & (1 << (i % 32))
                    else 0x12340000 + i
                    for i, (a, b) in enumerate(pairs)
                ]
                assert list(output) == expected, (pattern, mask, bool(selected))

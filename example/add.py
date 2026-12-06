"""Run with `uv run python example/add.py` on gfx1201 with ROCm installed."""

import ctypes as ct
import subprocess
import tempfile
from pathlib import Path

import gfuse


def main() -> None:
    dag = gfuse.Dag()
    x, y = dag.input(), dag.input()
    program = gfuse.compile(dag, [dag.add(x, y)])

    # A complete `float(float, float)` device function: inputs in v0/v1, result in v0, and a
    # return through s30:s31, as HIP's own calling convention does.
    code = gfuse.encode_function_gfx1201(program)

    with tempfile.TemporaryDirectory(prefix="gfuse-add-") as directory:
        library = build(Path(directory))
        runner = ct.CDLL(str(library))
        runner.run_add.argtypes = [
            ct.c_void_p,
            ct.c_size_t,
            ct.c_float,
            ct.c_float,
            ct.POINTER(ct.c_float),
        ]
        runner.run_add.restype = ct.c_char_p
        g = ct.c_float()
        error = runner.run_add(ct.create_string_buffer(code), len(code), 1.5, 2.25, ct.byref(g))
        if error:
            raise RuntimeError(error.decode())
        assert g.value == 3.75
        print(f"1.5 + 2.25 = {g.value}")


def build(directory: Path) -> Path:
    library = directory / "runner.so"
    subprocess.run(
        [
            "/opt/rocm/bin/hipcc",
            "-O2",
            "-fgpu-rdc",
            "--offload-arch=gfx1201",
            "-shared",
            "-fPIC",
            str(Path(__file__).with_name("add.hip")),
            "-L/opt/rocm/lib",
            "-lhsa-runtime64",
            "-o",
            str(library),
        ],
        check=True,
    )
    return library


if __name__ == "__main__":
    main()

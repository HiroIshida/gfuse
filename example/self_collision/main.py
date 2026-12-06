"""Run with `uv run python example/self_collision/main.py` on gfx1201 with ROCm."""

import ctypes as ct
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from leaf import compile_leaf

import gfuse


def main() -> None:
    # The caller and the callee only share the AMDGPU function ABI, so they build independently.
    with tempfile.TemporaryDirectory(prefix="gfuse-self-collision-") as directory:
        with ThreadPoolExecutor() as pool:
            building = pool.submit(build, Path(directory))
            code = gfuse.encode_function_gfx1201(compile_leaf())
            runner = ct.CDLL(str(building.result()))
        configurations = [(0, 0, 0, -1.5, 0), (0, 1, 0, -3, 0)]
        inputs = (ct.c_float * (5 * len(configurations)))(*(x for q in configurations for x in q))
        results = (ct.c_uint32 * len(configurations))()
        runner.run.argtypes = [
            ct.c_void_p,
            ct.c_size_t,
            ct.c_void_p,
            ct.c_uint,
            ct.POINTER(ct.c_uint32),
        ]
        runner.run.restype = ct.c_char_p
        error = runner.run(ct.create_string_buffer(code), len(code), inputs, len(results), results)
        if error:
            raise RuntimeError(error.decode())
    for q, hit in zip(configurations, results):
        print(f"{q}: collision={bool(hit)}")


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
            f"-I{Path(__file__).resolve().parents[1]}",
            str(Path(__file__).with_name("runner.hip")),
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

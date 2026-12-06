"""Run with `uv run python example/self_collision/main.py` on gfx1201 with ROCm."""

import ctypes as ct
import subprocess
import tempfile
from pathlib import Path

from leaf import compile_leaf

import gfuse
from gfuse import amd


def main() -> None:
    program = compile_leaf()
    epilogue = amd.Assembler()
    epilogue.v_mov_b32(amd.v0, amd.VReg(program.outputs[0]))
    epilogue.s_setpc_b64(amd.s30)
    code = gfuse.encode_gfx1201(program) + epilogue.code()

    configurations = [(0, 0, 0, -1.5, 0), (0, 1, 0, -3, 0)]
    inputs = (ct.c_float * (5 * len(configurations)))(*(x for q in configurations for x in q))
    results = (ct.c_uint32 * len(configurations))()
    with tempfile.TemporaryDirectory(prefix="gfuse-self-collision-") as directory:
        runner = ct.CDLL(str(build(Path(directory), program)))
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


def build(directory: Path, program: gfuse.Program) -> Path:
    # Declare clobbers because the generated leaf does not save ABI-preserved registers.
    moves = [f"v_mov_b32 v{item.reg}, %{i + 2}" for i, item in enumerate(program.inputs)]
    moves.extend(["s_swappc_b64 s[30:31], %1", "v_mov_b32 %0, v0"])
    operands = ['"s"(address)', *(f'"v"(cached[{item.value.id}])' for item in program.inputs)]
    clobbers = ["s4", "s30", "s31", "vcc", "scc", "memory"]
    clobbers.extend(f"v{i}" for i in range(program.register_count))
    replacements = {
        "ASSEMBLY": "\n".join(f'"{line}\\n"' for line in moves),
        "OPERANDS": ", ".join(operands),
        "CLOBBERS": ", ".join(f'"{register}"' for register in clobbers),
    }
    source = Path(__file__).with_name("runner.hip.in").read_text()
    for key, value in replacements.items():
        source = source.replace("TPL_" + key, value)
    (directory / "runner.hip").write_text(source)
    library = directory / "runner.so"
    subprocess.run(
        [
            "/opt/rocm/bin/hipcc",
            "-O2",
            "--offload-arch=gfx1201",
            "-shared",
            "-fPIC",
            f"-I{Path(__file__).resolve().parents[1]}",
            str(directory / "runner.hip"),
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

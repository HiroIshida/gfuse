| Upstream repository | License | Local files | Porting method |
| --- | --- | --- | --- |
| [GPUOpen-Tools/isa_spec_manager](https://github.com/GPUOpen-Tools/isa_spec_manager) | MIT (AMD ISA XML) | `gfuse/assembler.cpp`, `gfuse/registers.hpp`, `example/add.hip` | Carry over gfx1201 opcode fields and operand encodings from the RDNA4 encoder prototype; use the documented `s_setpc_b64` encoding and `s_icache_inv` behavior. |
| [herumi/xbyak](https://github.com/herumi/xbyak) | BSD-3-Clause | `gfuse/assembler.hpp`, `gfuse/registers.hpp` | Adopt mnemonic methods and named register operands as the API style; no source code copied. |
| [wjakob/nanobind](https://github.com/wjakob/nanobind) | BSD-3-Clause | `CMakeLists.txt`, `pyproject.toml` | Adapt the documented CMake/scikit-build-core packaging setup for the existing C++ library. |
| [ROCm/llvm-project](https://github.com/ROCm/llvm-project) | Apache-2.0 WITH LLVM-exception | `gfuse/compiler.cpp`, `example/add.py` | Carry over `lowerFSQRTF32` scaling and adjacent-float correction through the tenkai prototype; use the documented AMDHSA device function ABI. |
| [ROCm/rocm-systems](https://github.com/ROCm/rocm-systems/tree/develop/projects/rocr-runtime) | NCSA (ROCr runtime) | `example/add.hip` | Use the documented executable-memory allocation, pointer ownership, and synchronous copy APIs; no source code copied. |

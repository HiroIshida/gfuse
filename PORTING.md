| Upstream repository | License | Local files | Porting method |
| --- | --- | --- | --- |
| [GPUOpen-Tools/isa_spec_manager](https://github.com/GPUOpen-Tools/isa_spec_manager) | MIT (AMD ISA XML) | `gfuse/assembler.cpp`, `gfuse/registers.hpp` | Carry over gfx1201 opcode fields and operand encodings from the RDNA4 encoder prototype. |
| [herumi/xbyak](https://github.com/herumi/xbyak) | BSD-3-Clause | `gfuse/assembler.hpp`, `gfuse/registers.hpp` | Adopt mnemonic methods and named register operands as the API style; no source code copied. |
| [wjakob/nanobind](https://github.com/wjakob/nanobind) | BSD-3-Clause | `CMakeLists.txt`, `pyproject.toml` | Adapt the documented CMake/scikit-build-core packaging setup for the existing C++ library. |

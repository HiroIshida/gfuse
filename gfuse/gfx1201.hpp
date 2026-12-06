#pragma once

#include "gfuse/compiler.hpp"

#include <cstdint>
#include <string>

namespace gfuse {

// Wave32 fragments; the caller supplies ready inputs and the kernel ABI.
// Clobbers VCC/SCC, and s4 for compile_any. EXEC is restored before the output
// is written. No return instruction or ABI register saves are emitted (the callee-saved registers
// the fragment writes are in Program::saved_registers); use encode_function_gfx1201 for a
// callable function.
std::string emit_gfx1201(const Program& program);
std::vector<std::uint8_t> encode_gfx1201(const Program& program);

// encode_gfx1201 plus a return: outputs move to v0.., then `s_setpc_b64 s[30:31]`. The result
// is a complete AMDGPU device function (see the ABI notes in compiler.hpp) that any caller can
// invoke through a function pointer, e.g. `uint32_t (*)(float, float)`. Callee-saved VGPRs it
// writes are saved to the stack at s32 on entry and restored before return, which needs
// Program::stack_bytes() of per-lane scratch beyond what the caller already uses. It also
// clobbers VCC, SCC and s4, and restores EXEC.
std::vector<std::uint8_t> encode_function_gfx1201(const Program& program);

}  // namespace gfuse

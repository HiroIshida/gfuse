#pragma once

#include "gfuse/compiler.hpp"

#include <cstdint>
#include <string>

namespace gfuse {

// Wave32 fragments; the caller supplies ready inputs and the kernel ABI.
// Clobbers VCC/SCC, and s4 for compile_any. EXEC is restored before the output
// is written. No return instruction or ABI register saves are emitted.
std::string emit_gfx1201(const Program& program);
std::vector<std::uint8_t> encode_gfx1201(const Program& program);

}  // namespace gfuse

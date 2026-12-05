#pragma once

#include "gfuse/compiler.hpp"

#include <string>

namespace gfuse {

// Emits an FP32 instruction fragment. The caller supplies ready inputs and the
// kernel ABI.
std::string emit_gfx1201(const Program& program);

}  // namespace gfuse

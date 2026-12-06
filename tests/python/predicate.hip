#include "../../example/jit.hpp"

#include <cstdint>

namespace {

using Predicate = std::uint32_t (*)(float, float);

__global__ void evaluate(const float* x,
                         const float* y,
                         std::uint32_t* output,
                         unsigned count,
                         std::uint32_t mask,
                         Predicate predicate) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  asm volatile("s_icache_inv" ::: "memory");
  // The JIT-compiled callee is invisible to hipcc's register accounting; see self_collision.
  asm volatile("" ::: "v255");
  std::uint32_t result = 0x12340000u + i;
  // Values that must survive the call. The asm keeps hipcc from rematerializing them, so they sit
  // in registers (callee-saved ones, typically) across the call that may be a JIT function.
  std::uint32_t keep[16];
  for (int k = 0; k < 16; ++k) {
    asm volatile("v_mov_b32 %0, %1" : "=v"(keep[k]) : "v"(i * 16 + k));
  }
  if (mask & (1u << (threadIdx.x % 32))) {
    result = predicate(x[i], y[i]);
    result += 10;
  }
  for (int k = 0; k < 16; ++k) {
    if (keep[k] != i * 16 + k) {
      result = 0xdead0000u + k;
    }
  }
  output[i] = result;
}

}  // namespace

extern "C" const char* run_predicate(const void* bytes,
                                     std::size_t size,
                                     const float* x,
                                     const float* y,
                                     std::uint32_t* output,
                                     unsigned count,
                                     std::uint32_t mask,
                                     std::size_t stack_bytes) {
  jit::Resources resources;
  JIT_CHECK(hipSetDevice(0));
  // The kernel's own scratch size is fixed at compile time and knows nothing about the JIT
  // function, so the stack it needs on top is requested at run time.
  if (stack_bytes != 0) {
    JIT_CHECK(hipDeviceSetLimit(hipLimitStackSize, stack_bytes));
  }
  JIT_CHECK(hipMalloc(&resources.output, count * 3 * sizeof(float)));
  auto device_x = static_cast<float*>(resources.output);
  auto device_y = device_x + count;
  auto device_output = reinterpret_cast<std::uint32_t*>(device_y + count);
  JIT_CHECK(hipMemcpy(device_x, x, count * sizeof(float), hipMemcpyHostToDevice));
  JIT_CHECK(hipMemcpy(device_y, y, count * sizeof(float), hipMemcpyHostToDevice));
  if (auto message = jit::upload(resources, bytes, size)) {
    return message;
  }
  evaluate<<<(count + 63) / 64, 64>>>(device_x, device_y, device_output, count, mask,
                                      reinterpret_cast<Predicate>(resources.code));
  JIT_CHECK(hipGetLastError());
  JIT_CHECK(hipMemcpy(output, device_output, count * sizeof(std::uint32_t), hipMemcpyDeviceToHost));
  return nullptr;
}

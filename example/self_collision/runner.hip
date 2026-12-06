#include "jit.hpp"

#include <cstdint>

namespace {

// The generated code is a plain AMDGPU device function: cos/sin of five half-angles in,
// a 0/1 collision flag out. hipcc calls it with the standard ABI, so nothing here depends on
// how it was compiled.
using Leaf =
    std::uint32_t (*)(float, float, float, float, float, float, float, float, float, float);

__global__ void collide(const float* configurations,
                        unsigned count,
                        Leaf leaf,
                        std::uint32_t* output) {
  unsigned sample = blockIdx.x * blockDim.x + threadIdx.x;
  if (sample >= count) {
    return;
  }
  asm volatile("s_icache_inv" ::: "memory");
  // hipcc sizes this kernel's VGPR allocation from the functions it can see, and the JIT-compiled
  // leaf is not one of them. The leaf may write any VGPR (callee-saved ones after saving them), so
  // reserve all of them; otherwise writes beyond the kernel's own registers are silently dropped.
  asm volatile("" ::: "v255");
  const float* q = configurations + sample * 5;
  float cached[10];
  for (int i = 0; i < 5; ++i) {
    cached[2 * i] = __cosf(q[i] * 0.5f);
    cached[2 * i + 1] = __sinf(q[i] * 0.5f);
  }
  output[sample] = leaf(cached[0], cached[1], cached[2], cached[3], cached[4], cached[5], cached[6],
                        cached[7], cached[8], cached[9]);
}

}  // namespace

extern "C" const char* run(const void* bytes,
                           std::size_t size,
                           const float* configurations,
                           unsigned count,
                           std::uint32_t* output) {
  jit::Resources resources;
  JIT_CHECK(hipSetDevice(0));
  const auto input_size = count * 5 * sizeof(float);
  const auto output_size = count * sizeof(std::uint32_t);
  JIT_CHECK(hipMalloc(&resources.output, input_size + output_size));
  auto device_q = static_cast<float*>(resources.output);
  auto device_output = reinterpret_cast<std::uint32_t*>(device_q + count * 5);
  JIT_CHECK(hipMemcpy(device_q, configurations, input_size, hipMemcpyHostToDevice));
  if (auto message = jit::upload(resources, bytes, size)) {
    return message;
  }
  collide<<<(count + 63) / 64, 64>>>(device_q, count, reinterpret_cast<Leaf>(resources.code),
                                     device_output);
  JIT_CHECK(hipGetLastError());
  JIT_CHECK(hipMemcpy(output, device_output, output_size, hipMemcpyDeviceToHost));
  return nullptr;
}

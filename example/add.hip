#include "jit.hpp"

namespace {

using Add = float (*)(float, float);

__global__ void add_kernel(float x, float y, float* g, Add add) {
  // Code is uploaded outside the loader, so invalidate this WGP's instruction cache.
  asm volatile("s_icache_inv" ::: "memory");
  *g = add(x, y);
}

}  // namespace

extern "C" const char* run_add(const void* bytes,
                               std::size_t size,
                               float x,
                               float y,
                               float* result) {
  jit::Resources resources;
  JIT_CHECK(hipSetDevice(0));
  JIT_CHECK(hipMalloc(&resources.output, sizeof(float)));
  if (auto message = jit::upload(resources, bytes, size)) {
    return message;
  }
  auto add = reinterpret_cast<Add>(resources.code);
  add_kernel<<<1, 1>>>(x, y, static_cast<float*>(resources.output), add);
  JIT_CHECK(hipGetLastError());
  JIT_CHECK(hipMemcpy(result, resources.output, sizeof(float), hipMemcpyDeviceToHost));
  return nullptr;
}

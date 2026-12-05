#include <hip/hip_runtime.h>
#include <hsa/hsa_ext_amd.h>

namespace {

using Add = float (*)(float, float);

__global__ void add_kernel(float x, float y, float* g, Add add) {
  // Code is uploaded outside the loader, so invalidate this WGP's instruction cache.
  asm volatile("s_icache_inv" ::: "memory");
  *g = add(x, y);
}

struct Resources {
  void* code = nullptr;
  float* output = nullptr;

  ~Resources() {
    if (output) {
      (void)hipFree(output);
    }
    if (code) {
      (void)hsa_amd_memory_pool_free(code);
    }
  }
};

const char* error(hipError_t status) {
  return status == hipSuccess ? nullptr : hipGetErrorString(status);
}

const char* error(hsa_status_t status) {
  const char* message = nullptr;
  if (status != HSA_STATUS_SUCCESS) {
    (void)hsa_status_string(status, &message);
  }
  return message;
}

#define CHECK(expression)                   \
  do {                                      \
    if (auto message = error(expression)) { \
      return message;                       \
    }                                       \
  } while (false)

hsa_status_t find_pool(hsa_amd_memory_pool_t pool, void* data) {
  bool allowed;
  auto status =
      hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &allowed);
  if (status != HSA_STATUS_SUCCESS || !allowed) {
    return status;
  }
  *static_cast<hsa_amd_memory_pool_t*>(data) = pool;
  return HSA_STATUS_INFO_BREAK;
}

}  // namespace

extern "C" const char* run_add(const void* bytes,
                               std::size_t size,
                               float x,
                               float y,
                               float* result) {
  Resources resources;
  CHECK(hipSetDevice(0));
  CHECK(hipMalloc(&resources.output, sizeof(float)));

  // Use the same GPU as the HIP allocation, including when HIP_VISIBLE_DEVICES is set.
  hsa_amd_pointer_info_t info{};
  info.size = sizeof(info);
  CHECK(hsa_amd_pointer_info(resources.output, &info, nullptr, nullptr, nullptr));
  hsa_amd_memory_pool_t pool{};
  auto status = hsa_amd_agent_iterate_memory_pools(info.agentOwner, find_pool, &pool);
  if (status != HSA_STATUS_INFO_BREAK) {
    return status == HSA_STATUS_SUCCESS ? "No allocatable GPU memory pool" : error(status);
  }

  CHECK(hsa_amd_memory_pool_allocate(pool, size, HSA_AMD_MEMORY_POOL_EXECUTABLE_FLAG,
                                     &resources.code));
  CHECK(hsa_memory_copy(resources.code, bytes, size));
  auto add = reinterpret_cast<Add>(resources.code);
  add_kernel<<<1, 1>>>(x, y, resources.output, add);
  CHECK(hipGetLastError());
  CHECK(hipMemcpy(result, resources.output, sizeof(float), hipMemcpyDeviceToHost));
  return nullptr;
}

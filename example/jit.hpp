#pragma once

#include <hip/hip_runtime.h>
#include <hsa/hsa_ext_amd.h>

#include <cstdint>
#include <cstring>
#include <vector>

namespace jit {

struct Resources {
  void* code = nullptr;
  void* output = nullptr;

  ~Resources() {
    if (output) {
      (void)hipFree(output);
    }
    if (code) {
      (void)hsa_amd_memory_pool_free(code);
    }
  }
};

inline const char* error(hipError_t status) {
  return status == hipSuccess ? nullptr : hipGetErrorString(status);
}

inline const char* error(hsa_status_t status) {
  const char* message = nullptr;
  if (status != HSA_STATUS_SUCCESS) {
    (void)hsa_status_string(status, &message);
  }
  return message;
}

#define JIT_CHECK(expression)                    \
  do {                                           \
    if (auto message = jit::error(expression)) { \
      return message;                            \
    }                                            \
  } while (false)

inline hsa_status_t find_pool(hsa_amd_memory_pool_t pool, void* data) {
  bool allowed;
  auto status =
      hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &allowed);
  if (status != HSA_STATUS_SUCCESS || !allowed) {
    return status;
  }
  *static_cast<hsa_amd_memory_pool_t*>(data) = pool;
  return HSA_STATUS_INFO_BREAK;
}

inline const char* upload(Resources& resources, const void* bytes, std::size_t size) {
  // Use the same GPU as the HIP allocation, including when HIP_VISIBLE_DEVICES is set.
  hsa_amd_pointer_info_t info{};
  info.size = sizeof(info);
  JIT_CHECK(hsa_amd_pointer_info(resources.output, &info, nullptr, nullptr, nullptr));
  hsa_amd_memory_pool_t pool{};
  auto status = hsa_amd_agent_iterate_memory_pools(info.agentOwner, find_pool, &pool);
  if (status != HSA_STATUS_INFO_BREAK) {
    return status == HSA_STATUS_SUCCESS ? "No allocatable GPU memory pool" : error(status);
  }

  // The instruction prefetcher runs ahead of the program counter, so the ISA requires 256 bytes
  // of s_code_end after the last instruction; without them a program ending near a page
  // boundary can fault on the unmapped page that follows.
  constexpr std::size_t padding = 256;
  constexpr std::uint32_t s_code_end = 0xbf9f0000;
  std::vector<std::uint8_t> padded(size + padding);
  std::memcpy(padded.data(), bytes, size);
  for (std::size_t offset = size; offset < padded.size(); offset += sizeof(s_code_end)) {
    std::memcpy(padded.data() + offset, &s_code_end, sizeof(s_code_end));
  }
  JIT_CHECK(hsa_amd_memory_pool_allocate(pool, padded.size(), HSA_AMD_MEMORY_POOL_EXECUTABLE_FLAG,
                                         &resources.code));
  JIT_CHECK(hsa_memory_copy(resources.code, padded.data(), padded.size()));
  return nullptr;
}

}  // namespace jit

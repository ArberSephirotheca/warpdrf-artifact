#include <cuda_runtime.h>

namespace {

constexpr int kWarpSize = 32;
constexpr int kExtent = 4;

__device__ __forceinline__ int warpCount() {
  return __popc(__ballot_sync(__activemask(), true));
}

} // namespace

extern "C" __global__ void kernel_plain(int *result) {
  const int lane = threadIdx.x;
  const int bound = lane < 16 ? 2 : 4;

  for (int outer = 0; outer < bound; ++outer) {
    for (int inner = 0; inner < bound; ++inner) {
      const int index = (outer * kExtent + inner) * kWarpSize + lane;
      result[index] = warpCount();
    }
  }
}

extern "C" __global__ void kernel_volatile(int *result) {
  const int lane = threadIdx.x;
  const int bound = lane < 16 ? 2 : 4;

  for (int outer = 0; outer < bound; ++outer) {
    for (volatile int inner = 0; inner < bound; ++inner) {
      const int index = (outer * kExtent + inner) * kWarpSize + lane;
      result[index] = warpCount();
    }
  }
}

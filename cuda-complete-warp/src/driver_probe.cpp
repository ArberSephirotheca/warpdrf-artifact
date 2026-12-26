#include <cuda.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

constexpr int kWarpSize = 32;
constexpr int kExtent = 4;
constexpr int kOutputSize = kExtent * kExtent * kWarpSize;
constexpr unsigned int kSentinel = 0xffffffffU;

[[noreturn]] void fail(const char *message) {
  std::fprintf(stderr, "%s\n", message);
  std::exit(EXIT_FAILURE);
}

[[noreturn]] void failCuda(CUresult status, const char *operation) {
  const char *name = nullptr;
  const char *description = nullptr;
  cuGetErrorName(status, &name);
  cuGetErrorString(status, &description);
  std::fprintf(stderr, "%s: %s (%s)\n", operation,
               name == nullptr ? "unknown CUDA error" : name,
               description == nullptr ? "no description" : description);
  std::exit(EXIT_FAILURE);
}

void checkCuda(CUresult status, const char *operation) {
  if (status != CUDA_SUCCESS)
    failCuda(status, operation);
}

std::vector<char> readFile(const char *path, bool nullTerminate) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input)
    fail((std::string("cannot open ") + path).c_str());

  const std::streamsize size = input.tellg();
  input.seekg(0, std::ios::beg);
  std::vector<char> contents(static_cast<size_t>(size) +
                             (nullTerminate ? 1 : 0));
  if (!input.read(contents.data(), size))
    fail((std::string("cannot read ") + path).c_str());
  if (nullTerminate)
    contents.back() = '\0';
  return contents;
}

void writeFile(const char *path, const void *data, size_t size) {
  std::ofstream output(path, std::ios::binary);
  if (!output || !output.write(static_cast<const char *>(data), size))
    fail((std::string("cannot write ") + path).c_str());
}

int outputIndex(int outer, int inner, int lane) {
  return (outer * kExtent + inner) * kWarpSize + lane;
}

bool isWritten(int outer, int inner, int lane) {
  const int bound = lane < 16 ? 2 : 4;
  return outer < bound && inner < bound;
}

int expectedValue(int outer, int inner, int lane) {
  if (!isWritten(outer, inner, lane))
    return -1;
  return outer < 2 && inner < 2 ? 32 : 16;
}

std::uint64_t hashOutput(const std::vector<int> &output) {
  std::uint64_t hash = 1469598103934665603ULL;
  for (int value : output) {
    hash ^= static_cast<std::uint32_t>(value);
    hash *= 1099511628211ULL;
  }
  return hash;
}

struct Observation {
  int mismatches = 0;
  int unexpectedWrites = 0;
  std::uint64_t hash = 0;
};

Observation runKernel(CUmodule module, const char *kernelName,
                      const char *mode, int run, const char *csvPath) {
  CUfunction function = nullptr;
  CUdeviceptr deviceOutput = 0;
  checkCuda(cuModuleGetFunction(&function, module, kernelName),
            "cuModuleGetFunction");
  checkCuda(cuMemAlloc(&deviceOutput, kOutputSize * sizeof(int)), "cuMemAlloc");
  checkCuda(cuMemsetD32(deviceOutput, kSentinel, kOutputSize), "cuMemsetD32");

  void *arguments[] = {&deviceOutput};
  checkCuda(cuLaunchKernel(function, 1, 1, 1, kWarpSize, 1, 1, 0, nullptr,
                           arguments, nullptr),
            "cuLaunchKernel");
  checkCuda(cuCtxSynchronize(), "cuCtxSynchronize");

  std::vector<int> output(kOutputSize);
  checkCuda(cuMemcpyDtoH(output.data(), deviceOutput,
                         output.size() * sizeof(int)),
            "cuMemcpyDtoH");
  checkCuda(cuMemFree(deviceOutput), "cuMemFree");

  Observation observation;
  observation.hash = hashOutput(output);

  std::ofstream csv;
  if (csvPath != nullptr) {
    csv.open(csvPath);
    if (!csv)
      fail((std::string("cannot write ") + csvPath).c_str());
    csv << "mode,kernel,run,outer,inner,lane,written,expected,observed,match\n";
  }

  for (int outer = 0; outer < kExtent; ++outer) {
    for (int inner = 0; inner < kExtent; ++inner) {
      for (int lane = 0; lane < kWarpSize; ++lane) {
        const bool written = isWritten(outer, inner, lane);
        const int expected = expectedValue(outer, inner, lane);
        const int actual = output[outputIndex(outer, inner, lane)];
        const bool matches = actual == expected;

        if (written && !matches)
          ++observation.mismatches;
        if (!written && !matches)
          ++observation.unexpectedWrites;

        if (csvPath != nullptr) {
          csv << mode << ',' << kernelName << ',' << run << ',' << outer << ','
              << inner << ',' << lane << ',' << (written ? "true" : "false")
              << ',' << expected << ',' << actual << ','
              << (matches ? "true" : "false") << '\n';
        }
      }
    }
  }

  return observation;
}

CUmodule loadPtxDirect(const std::vector<char> &ptx) {
  CUmodule module = nullptr;
  checkCuda(cuModuleLoadDataEx(&module, ptx.data(), 0, nullptr, nullptr),
            "cuModuleLoadDataEx");
  return module;
}

CUmodule linkPtx(const std::vector<char> &ptx, const char *outputPath) {
  CUlinkState linkState = nullptr;
  checkCuda(cuLinkCreate(0, nullptr, nullptr, &linkState), "cuLinkCreate");
  checkCuda(cuLinkAddData(linkState, CU_JIT_INPUT_PTX,
                          const_cast<char *>(ptx.data()), ptx.size(),
                          "complete_warp.ptx", 0, nullptr, nullptr),
            "cuLinkAddData");

  void *linkedImage = nullptr;
  size_t linkedImageSize = 0;
  checkCuda(cuLinkComplete(linkState, &linkedImage, &linkedImageSize),
            "cuLinkComplete");
  writeFile(outputPath, linkedImage, linkedImageSize);

  CUmodule module = nullptr;
  checkCuda(cuModuleLoadData(&module, linkedImage), "cuModuleLoadData(linked)");
  checkCuda(cuLinkDestroy(linkState), "cuLinkDestroy");
  return module;
}

CUmodule loadCubin(const std::vector<char> &cubin) {
  CUmodule module = nullptr;
  checkCuda(cuModuleLoadData(&module, cubin.data()), "cuModuleLoadData(cubin)");
  return module;
}

void printUsage(const char *program) {
  std::fprintf(
      stderr,
      "usage:\n"
      "  %s direct-ptx INPUT.ptx KERNEL REPEATS EXPECTED_MISMATCHES CSV\n"
      "  %s link-ptx INPUT.ptx OUTPUT.cubin KERNEL REPEATS "
      "EXPECTED_MISMATCHES CSV\n"
      "  %s load-cubin INPUT.cubin KERNEL REPEATS EXPECTED_MISMATCHES CSV\n",
      program, program, program);
}

} // namespace

int main(int argc, char **argv) {
  const bool linkMode = argc == 8 && std::strcmp(argv[1], "link-ptx") == 0;
  const bool directMode = argc == 7 && std::strcmp(argv[1], "direct-ptx") == 0;
  const bool cubinMode = argc == 7 && std::strcmp(argv[1], "load-cubin") == 0;
  if (!linkMode && !directMode && !cubinMode) {
    printUsage(argv[0]);
    return EXIT_FAILURE;
  }

  const char *mode = argv[1];
  const char *inputPath = argv[2];
  const char *outputCubin = linkMode ? argv[3] : nullptr;
  const int argumentOffset = linkMode ? 1 : 0;
  const char *kernelName = argv[3 + argumentOffset];
  const int repeats = std::stoi(argv[4 + argumentOffset]);
  const int expectedMismatches = std::stoi(argv[5 + argumentOffset]);
  const char *csvPath = argv[6 + argumentOffset];
  if (repeats < 1)
    fail("REPEATS must be positive");

  checkCuda(cuInit(0), "cuInit");
  CUdevice device = 0;
  CUcontext context = nullptr;
  checkCuda(cuDeviceGet(&device, 0), "cuDeviceGet");
  checkCuda(cuDevicePrimaryCtxRetain(&context, device),
            "cuDevicePrimaryCtxRetain");
  checkCuda(cuCtxSetCurrent(context), "cuCtxSetCurrent");

  char deviceName[256] = {};
  int major = 0;
  int minor = 0;
  int driverVersion = 0;
  checkCuda(cuDeviceGetName(deviceName, sizeof(deviceName), device),
            "cuDeviceGetName");
  checkCuda(cuDeviceGetAttribute(&major,
                                 CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                                 device),
            "cuDeviceGetAttribute(major)");
  checkCuda(cuDeviceGetAttribute(&minor,
                                 CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                                 device),
            "cuDeviceGetAttribute(minor)");
  checkCuda(cuDriverGetVersion(&driverVersion), "cuDriverGetVersion");
  std::printf("device=%s compute=%d.%d driver=%d mode=%s input=%s kernel=%s\n",
              deviceName, major, minor, driverVersion, mode, inputPath,
              kernelName);

  CUmodule module = nullptr;
  if (directMode) {
    module = loadPtxDirect(readFile(inputPath, true));
  } else if (linkMode) {
    module = linkPtx(readFile(inputPath, true), outputCubin);
  } else {
    module = loadCubin(readFile(inputPath, false));
  }

  Observation first;
  bool stable = true;
  for (int run = 0; run < repeats; ++run) {
    const Observation current =
        runKernel(module, kernelName, mode, run, run == 0 ? csvPath : nullptr);
    if (run == 0) {
      first = current;
    } else if (current.mismatches != first.mismatches ||
               current.unexpectedWrites != first.unexpectedWrites ||
               current.hash != first.hash) {
      stable = false;
    }
    std::printf(
        "RUN run=%d mismatches=%d unexpected_writes=%d hash=%016llx\n", run,
        current.mismatches, current.unexpectedWrites,
        static_cast<unsigned long long>(current.hash));
  }

  std::printf("SUMMARY mode=%s kernel=%s repeats=%d mismatches=%d "
              "unexpected_writes=%d hash=%016llx stable=%s\n",
              mode, kernelName, repeats, first.mismatches,
              first.unexpectedWrites,
              static_cast<unsigned long long>(first.hash),
              stable ? "yes" : "no");

  checkCuda(cuModuleUnload(module), "cuModuleUnload");
  checkCuda(cuDevicePrimaryCtxRelease(device), "cuDevicePrimaryCtxRelease");

  if (!stable || first.unexpectedWrites != 0 ||
      first.mismatches != expectedMismatches) {
    std::fprintf(stderr,
                 "validation failed: expected mismatches=%d, observed=%d, "
                 "unexpected_writes=%d, stable=%s\n",
                 expectedMismatches, first.mismatches, first.unexpectedWrites,
                 stable ? "yes" : "no");
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

#!/bin/bash
# build_amber.sh DIR [android]   Build Amber, the runner for the Vulkan tests, in the new folder DIR.
#
# Needs git, Python 3, CMake, Ninja, and a C++ compiler; `android` needs ANDROID_NDK_HOME (tested: 26.2).
# The patch adds the device feature shaderMaximalReconvergence, which the backend vulkan-maximal requests.
set -euo pipefail
patch="$(cd "$(dirname "$0")" && pwd)/amber-maximal-reconvergence.patch"
mkdir "$1"
cd "$1"
dir="$PWD"
git clone -q https://github.com/google/amber.git src
git -C src checkout -q 3ae4ee2
git -C src apply "$patch"
(cd src && python3 tools/git-sync-deps)
if [ "${2:-}" = android ]; then
  (cd src && python3 tools/update_build_version.py . samples/ third_party/ && python3 tools/update_vk_wrappers.py . .)
  "$ANDROID_NDK_HOME/ndk-build" -C src/samples NDK_PROJECT_PATH=. NDK_LIBS_OUT="$dir/libs" NDK_APP_OUT="$dir/app" \
    APP_ABI=arm64-v8a APP_CFLAGS="-I$dir/src/third_party/vulkan-headers/include" -j4
  echo "built $dir/libs/arm64-v8a/amber_ndk"
else
  cmake -S src -B build -GNinja -DCMAKE_BUILD_TYPE=Release -DAMBER_SKIP_TESTS=ON \
    -DVulkan_INCLUDE_DIR="$dir/src/third_party/vulkan-headers/include"
  ninja -C build amber
  echo "built $dir/build/amber"
fi

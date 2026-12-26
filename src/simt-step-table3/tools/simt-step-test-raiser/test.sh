#!/bin/bash
# test.sh [TEST] [glsl-amber|cuda|hip|msl] [VULKAN_DEVICE|none]
# Raise tests/TEST.mlir (default: all tests) and run the result on this machine.
# `none` only raises. AMBER is the path of the Amber program (default: amber on PATH).

cmake --build build -t simt-step-test-raiser || exit 1

files=${1:-*}
lang=${2:-glsl-amber}
device=${3:-0}
case $lang in
    glsl-amber) ext=amber ;;
    cuda) ext=cu ;;
    hip) ext=hip ;;
    msl) ext=mm ;;
    *) echo "unknown language: $lang" >&2; exit 1 ;;
esac
tmp=$(mktemp -d)

for testfile in tools/simt-step-test-raiser/tests/$files.mlir; do
    echo "----- $testfile -----"
    name=${testfile%.mlir}
    outfile=$tmp/$(basename "$name").$ext
    yamlflag=()
    if [ -f "$name.yaml" ]; then yamlflag=(--buffer-init-yaml "$name.yaml"); fi
    ./build/tools/simt-step-test-raiser/simt-step-test-raiser "$testfile" "--mlir-to-$lang" \
        ${yamlflag[@]+"${yamlflag[@]}"} --no-wrapper --no-f64 -o "$outfile" || continue
    if [ "$device" == none ]; then continue; fi
    case $lang in
        glsl-amber) "${AMBER:-amber}" -D "$device" "$outfile" ;;
        cuda) nvcc -w "$outfile" -o "$tmp/a.out" && "$tmp/a.out" ;;
        hip) hipcc -w "$outfile" -o "$tmp/a.out" && "$tmp/a.out" ;;
        msl) xcrun clang++ -std=c++17 -x objective-c++ "$outfile" -framework Metal -framework Foundation -o "$tmp/a.out" && "$tmp/a.out" ;;
    esac || echo "Output in: $outfile"
done

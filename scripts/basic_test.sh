#!/bin/bash
# The basic test. It runs in the container, needs no GPU, and takes about 2 minutes.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)

echo "== 1. The checker on the kernel of Figure 1 and on a kernel without an alarm"
checker/check.py --match mm_ids_helper --out "$tmp/ids.json"
checker/check.py --match argmax --out "$tmp/argmax.json"

echo "== 2. The generator: the first 50 tests of each suite must have the recorded SHA-256"
for source in simt-step-table3 simt-step; do
  /opt/$source/tools/simt-step-fuzz/check_suites.sh
done

echo "== 3. The raisers: 5 tests of each configuration for each backend"
for backend in metal cuda vulkan; do
  conformance/raise.py table3 $backend "$tmp" --tests 5
  conformance/raise.py exits $backend "$tmp" --tests 5
done
conformance/raise.py exits vulkan-maximal "$tmp" --tests 5

echo
echo "PASS: the basic test is complete"

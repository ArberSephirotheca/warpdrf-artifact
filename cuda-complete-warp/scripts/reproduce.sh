#!/usr/bin/env bash
set -euo pipefail

artifact_root=$(cd -- "$(dirname -- "$0")/.." && pwd)
cuda_root=${CUDA_ROOT:-/usr/local/cuda-13.0}
repeats=${REPEATS:-100}

nvcc="$cuda_root/bin/nvcc"
ptxas="$cuda_root/bin/ptxas"
nvdisasm="$cuda_root/bin/nvdisasm"
probe="$artifact_root/build/driver_probe"

for tool in "$nvcc" "$ptxas" "$nvdisasm"; do
  if [[ ! -x "$tool" ]]; then
    echo "missing executable: $tool" >&2
    exit 1
  fi
done

mkdir -p "$artifact_root/build" "$artifact_root/results" \
  "$artifact_root/ptx" "$artifact_root/cubin" "$artifact_root/sass"
cd "$artifact_root"

source_file="$artifact_root/src/complete_warp.cu"
driver_file="$artifact_root/src/driver_probe.cpp"

"$nvcc" -std=c++17 "$driver_file" -lcuda -o "$probe"
"$nvcc" -std=c++17 -ptx -arch=compute_75 "$source_file" \
  -o "$artifact_root/ptx/complete-warp.compute75.ptx"
"$nvcc" -std=c++17 -ptx -arch=compute_110 "$source_file" \
  -o "$artifact_root/ptx/complete-warp.compute110.ptx"

sed 's/^\.target sm_75/.target sm_110/' \
  "$artifact_root/ptx/complete-warp.compute75.ptx" \
  > "$artifact_root/ptx/complete-warp.compute75-body.target-sm110.ptx"
sed 's/^\.target sm_110/.target sm_75/' \
  "$artifact_root/ptx/complete-warp.compute110.ptx" \
  > "$artifact_root/ptx/complete-warp.compute110-body.target-sm75.ptx"

sed '/^\.target /d' "$artifact_root/ptx/complete-warp.compute75.ptx" \
  > "$artifact_root/build/compute75.body"
sed '/^\.target /d' \
  "$artifact_root/ptx/complete-warp.compute75-body.target-sm110.ptx" \
  > "$artifact_root/build/compute75-retarget.body"
cmp "$artifact_root/build/compute75.body" \
  "$artifact_root/build/compute75-retarget.body"

sed '/^\.target /d' "$artifact_root/ptx/complete-warp.compute110.ptx" \
  > "$artifact_root/build/compute110.body"
sed '/^\.target /d' \
  "$artifact_root/ptx/complete-warp.compute110-body.target-sm75.ptx" \
  > "$artifact_root/build/compute110-retarget.body"
cmp "$artifact_root/build/compute110.body" \
  "$artifact_root/build/compute110-retarget.body"

diff -u --label complete-warp.compute75.ptx \
  --label complete-warp.compute75-body.target-sm110.ptx \
  "$artifact_root/ptx/complete-warp.compute75.ptx" \
  "$artifact_root/ptx/complete-warp.compute75-body.target-sm110.ptx" \
  > "$artifact_root/results/compute75-retarget.diff" || [[ $? -eq 1 ]]
diff -u --label complete-warp.compute110.ptx \
  --label complete-warp.compute110-body.target-sm75.ptx \
  "$artifact_root/ptx/complete-warp.compute110.ptx" \
  "$artifact_root/ptx/complete-warp.compute110-body.target-sm75.ptx" \
  > "$artifact_root/results/compute110-retarget.diff" || [[ $? -eq 1 ]]

{
  echo "captured_at=$(date --iso-8601=seconds)"
  echo "cuda_root=$cuda_root"
  echo "repeats=$repeats"
  uname -a
  nvidia-smi -L
  nvidia-smi --query-gpu=name,compute_cap,driver_version \
    --format=csv,noheader
  "$nvcc" --version
  "$ptxas" --version
  if [[ -r /etc/nv_tegra_release ]]; then
    cat /etc/nv_tegra_release
  fi
} > "$artifact_root/results/environment.txt" 2>&1

printf 'case,ptx,mode,kernel,repeats,expected_mismatches,summary\n' \
  > "$artifact_root/results/replay-results.csv"
printf 'case,textually_identical\n' \
  > "$artifact_root/results/sass-comparison.csv"

run_case() {
  local case_name=$1
  local ptx_file=$2
  local mode=$3
  local kernel=$4
  local expected_mismatches=$5
  local cubin_file=$6
  local base="$case_name.$mode.$kernel"
  local log="$artifact_root/results/$base.log"
  local csv="$artifact_root/results/$base.csv"

  if [[ "$mode" == direct-ptx ]]; then
    "$probe" direct-ptx "$ptx_file" "$kernel" "$repeats" \
      "$expected_mismatches" "$csv" > "$log"
  elif [[ "$mode" == link-ptx ]]; then
    "$probe" link-ptx "$ptx_file" "$cubin_file" "$kernel" "$repeats" \
      "$expected_mismatches" "$csv" > "$log"
  elif [[ "$mode" == load-cubin ]]; then
    "$probe" load-cubin "$cubin_file" "$kernel" "$repeats" \
      "$expected_mismatches" "$csv" > "$log"
  else
    echo "unknown mode: $mode" >&2
    exit 1
  fi

  local summary
  summary=$(tail -n 1 "$log")
  printf '%s,%s,%s,%s,%s,%s,"%s"\n' "$case_name" \
    "$(basename "$ptx_file")" "$mode" "$kernel" "$repeats" \
    "$expected_mismatches" "$summary" \
    >> "$artifact_root/results/replay-results.csv"
}

build_and_run_case() {
  local case_name=$1
  local ptx_file=$2
  local plain_mismatches=$3
  local offline_cubin="$artifact_root/cubin/$case_name.offline-sm110.cubin"
  local linked_cubin="$artifact_root/cubin/$case_name.driver-link.cubin"

  "$ptxas" -arch=sm_110 "$ptx_file" -o "$offline_cubin"

  run_case "$case_name" "$ptx_file" direct-ptx kernel_plain \
    "$plain_mismatches" "$offline_cubin"
  run_case "$case_name" "$ptx_file" direct-ptx kernel_volatile 0 \
    "$offline_cubin"
  run_case "$case_name" "$ptx_file" link-ptx kernel_plain \
    "$plain_mismatches" "$linked_cubin"
  run_case "$case_name" "$ptx_file" link-ptx kernel_volatile 0 \
    "$linked_cubin"
  run_case "$case_name" "$ptx_file" load-cubin kernel_plain \
    "$plain_mismatches" "$offline_cubin"
  run_case "$case_name" "$ptx_file" load-cubin kernel_volatile 0 \
    "$offline_cubin"

  "$nvdisasm" -c "$offline_cubin" \
    > "$artifact_root/sass/$case_name.offline-sm110.sass"
  "$nvdisasm" -c "$linked_cubin" \
    > "$artifact_root/sass/$case_name.driver-link.sass"
  diff -u --label "$case_name.offline-sm110.sass" \
    --label "$case_name.driver-link.sass" \
    "$artifact_root/sass/$case_name.offline-sm110.sass" \
    "$artifact_root/sass/$case_name.driver-link.sass" \
    > "$artifact_root/results/$case_name.sass.diff" || true
  if cmp -s "$artifact_root/sass/$case_name.offline-sm110.sass" \
      "$artifact_root/sass/$case_name.driver-link.sass"; then
    printf "%s,yes\n" "$case_name" \
      >> "$artifact_root/results/sass-comparison.csv"
  else
    printf "%s,no\n" "$case_name" \
      >> "$artifact_root/results/sass-comparison.csv"
  fi
}

build_and_run_case native-compute75 \
  "$artifact_root/ptx/complete-warp.compute75.ptx" 128
build_and_run_case native-compute110 \
  "$artifact_root/ptx/complete-warp.compute110.ptx" 0
build_and_run_case compute75-body-target-sm110 \
  "$artifact_root/ptx/complete-warp.compute75-body.target-sm110.ptx" 128
build_and_run_case compute110-body-target-sm75 \
  "$artifact_root/ptx/complete-warp.compute110-body.target-sm75.ptx" 0

printf 'virtual_target,ptx_activemask,ptx_ballot,sass_bssy,sass_bsync,sass_warpsync\n' \
  > "$artifact_root/results/code-shape.csv"

record_shape() {
  local target=$1
  local ptx_file=$2
  local sass_file=$3
  local activemask ballot bssy bsync warpsync
  activemask=$(awk '
    /^\.visible \.entry kernel_plain/ { active = 1 }
    /^\.visible \.entry kernel_volatile/ { active = 0 }
    active && /activemask/ { count++ }
    END { print count + 0 }
  ' "$ptx_file")
  ballot=$(awk '
    /^\.visible \.entry kernel_plain/ { active = 1 }
    /^\.visible \.entry kernel_volatile/ { active = 0 }
    active && /vote\.sync\.ballot/ { count++ }
    END { print count + 0 }
  ' "$ptx_file")
  bssy=$(awk '
    /^\.text\.kernel_plain:/ { active = 1 }
    active && / BSSY / { count++ }
    END { print count + 0 }
  ' "$sass_file")
  bsync=$(awk '
    /^\.text\.kernel_plain:/ { active = 1 }
    active && / BSYNC / { count++ }
    END { print count + 0 }
  ' "$sass_file")
  warpsync=$(awk '
    /^\.text\.kernel_plain:/ { active = 1 }
    active && / WARPSYNC/ { count++ }
    END { print count + 0 }
  ' "$sass_file")
  printf "%s,%s,%s,%s,%s,%s\n" "$target" "$activemask" "$ballot" \
    "$bssy" "$bsync" "$warpsync" \
    >> "$artifact_root/results/code-shape.csv"
}

record_shape compute_75 "$artifact_root/ptx/complete-warp.compute75.ptx" \
  "$artifact_root/sass/native-compute75.offline-sm110.sass"
record_shape compute_110 "$artifact_root/ptx/complete-warp.compute110.ptx" \
  "$artifact_root/sass/native-compute110.offline-sm110.sass"

expected_shape=$(cat <<'EOF'
virtual_target,ptx_activemask,ptx_ballot,sass_bssy,sass_bsync,sass_warpsync
compute_75,6,6,8,8,6
compute_110,1,1,1,1,1
EOF
)
actual_shape=$(cat "$artifact_root/results/code-shape.csv")
if [[ "$actual_shape" != "$expected_shape" ]]; then
  echo "unexpected code-shape counts:" >&2
  printf '%s\n' "$actual_shape" >&2
  exit 1
fi

find README.md src scripts ptx cubin sass results -type f -print0 \
  | sort -z | xargs -0 sha256sum > SHA256SUMS

echo "PASS: complete-warp native and replay controls"
echo "results: $artifact_root/results/replay-results.csv"

# Complete-warp CUDA reconvergence experiment

This artifact reproduces the participant-count experiment displayed in
Section 4.4 (Figure 5) of the paper. It launches exactly one 32-thread warp. Lanes 0--15
execute two iterations of each nested loop and lanes 16--31 execute four.
Every lane reaches the four source coordinates `(0,0)`, `(0,1)`, `(1,0)`, and
`(1,1)`.

The maximal-reconvergence reference result is 32 at those four coordinates and
16 at coordinates reached only by lanes 16--31. Each lane writes a distinct
`result[outer][inner][lane]` element, so the test contains no conflicting
ordinary memory accesses.

## Reproduce

The recorded experiment uses CUDA Toolkit 13.0.88 on NVIDIA Thor. Run:

```sh
cd artifact/cuda-complete-warp
CUDA_ROOT=/usr/local/cuda-13.0 REPEATS=100 scripts/reproduce.sh
```

The script:

1. compiles the same source to `compute_75` and `compute_110` PTX;
2. makes two controls that change only the PTX `.target` directive;
3. runs every PTX body through direct Driver API JIT loading, explicit
   driver-link JIT, and standalone `ptxas`;
4. repeats every kernel/path combination 100 times;
5. records all 512 output slots from the first run of every combination;
6. archives PTX, cubins, SASS, environment information, diffs, and checksums;
7. verifies the expected mismatch totals and code-shape counts.

`scripts/reproduce.sh` exits nonzero if a result changes across repetitions,
an unwritten output slot is modified, a mismatch count differs from the
recorded expectation, or the native code-shape counts change.

## Recorded result

For the plain kernel, the `compute_75` PTX body produces 128 mismatching stored
elements. At each of the four shared coordinates, all lanes record 16 rather
than the reference value 32. The `compute_110` PTX body produces no mismatch.
The volatile-inner-loop kernel produces no mismatch under either target.

The replay controls show that the result follows the PTX body in this tested
pipeline. Changing only the `compute_75` PTX `.target` label to `sm_110` leaves
the 128 mismatches unchanged; changing only the `compute_110` label to `sm_75`
leaves its zero-mismatch result unchanged. Direct Driver API loading, explicit
driver-link JIT, and standalone `ptxas` also preserve the result for each PTX
body. All 24 kernel/body/path combinations were stable across 100 repetitions.
See `results/replay-results.csv` for the complete matrix and the per-case CSV
files for raw outputs.

The native code-shape counts are in `results/code-shape.csv`. Full generated
PTX is under `ptx/`; offline and driver-linked cubins are under `cubin/`; and
their `nvdisasm -c` output is under `sass/`.

The offline and driver-linked SASS files are not textually identical. Their
exact differences are preserved in `results/*.sass.diff`, and
`results/sass-comparison.csv` records this fact. The artifact therefore does
not support the historical claim of byte-identical SASS. It supports the
narrower conclusion that these final-path SASS differences do not change the
participant-count result for the tested PTX bodies.

## Interpretation boundary

The lane-dependent loop bound is non-uniform, so this experiment characterizes
participant grouping outside the uniform-control premise of WarpDRF. It is not
a portable-contract violation.

The historical 69-mismatch result is not part of this artifact. That result
used a different 64-thread kernel whose second warp had only 31 participating
lanes.

# WarpDRF artifact

This package supports the paper "WarpDRF: The Unwritten Contract of GPU Warp Programming". It has four parts:

| Folder | Content |
| --- | --- |
| `checker/` | the 95 llama.cpp kernels, their launch facts, and the scripts for Tables 4 and 5 |
| `conformance/` | the test suites, the raise and run scripts, and recorded device results for Section 4 |
| `cuda-complete-warp/` | the experiment of Section 4.4 (Figure 5) |
| `src/` | the sources: WarpDRF-Faial, its CUDA translator, SIMT-Step (generator, interpreter, raisers), and the Rocq proofs |

The archived version of this package is on Zenodo: https://doi.org/10.5281/zenodo.25777592

## Requirements

- Docker with BuildKit on an x86-64 or arm64 machine (we tested both), with 10 GB of free disk space. On an x86-64 machine, the build of the main image needs 5.3 GB at its peak, and the build of the proofs image needs 3.0 GB. Give Docker 4 GB of memory for one compile job, and 2 GB more for each additional job.
- For the device tests only: a GPU. Any of these is sufficient: a Mac, an NVIDIA GPU with CUDA, or a GPU with Vulkan.

The checker, the proofs, and the basic test need no GPU.

## Build and basic test

The build takes about 30 minutes with 2 jobs on an Apple M1, and about 16 minutes with 4 jobs on an x86-64 machine of GitHub. The basic test takes 2 minutes.

```sh
git clone https://github.com/ArberSephirotheca/warpdrf-artifact
cd warpdrf-artifact
docker build -t warpdrf .            # add --build-arg JOBS=8 on a machine with 16 GB of memory for Docker
docker run --rm warpdrf              # the basic test; the last line is "PASS: the basic test is complete"
```

## Claims and commands

| Paper | Command | Needs | Time |
| --- | --- | --- | --- |
| Table 4: 65 of 95 kernels pass, 29 have a memory alarm, 1 has both alarms | [A](#a-tables-4-and-5) | container | 2 minutes |
| Table 5: 70 alarms and their causes | [A](#a-tables-4-and-5) | container | seconds |
| Theorem 3.2: SSO supports WarpDRF; Spec does not (Section 3.3) | [B](#b-the-proofs) | container | 30 seconds |
| Table 3: participation on 16 device and backend pairs | [C](#c-table-3) | GPU | 15 minutes on an Apple M1 |
| Figure 5: two CUDA builds of one kernel form different groups | [D](#d-figure-5) | Jetson Thor | not measured |
| Full-warp programs behave the same on all tested systems | [E](#e-the-later-suites) | GPU | 15 minutes on an Apple M1 |

### A. Tables 4 and 5

```sh
mkdir -p out
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/out:/out" warpdrf bash -c \
  "checker/check.py --out /out/results.json && checker/classify.py --results /out/results.json --output /out/table5"
```

`check.py` runs the checker on each kernel and prints Table 4 next to the values of the paper. It fails if a verdict of one of the 95 kernels differs from the paper. `classify.py` groups the alarms by source location, joins them with the manual review in `checker/classifications.json`, and prints Table 5.

The run writes the complete map from alarms to source locations and causes to `out/table5/`. Read `supplementary.md`, or `findings.csv`, which has one row for each alarm. Our recorded copy of both files is in `checker/recorded/`. The numbers in internal names such as `@AccessState797` can differ. The kernels are the unchanged sources of llama.cpp commit `42fc243` in `checker/llama.cpp`; `checker/kernels.json` has the command line of each kernel.

The 18 kernels that the paper calls buggy have these causes. `checker/recorded/supplementary.md` gives the cause, the validation, the repair, and the affected kernels of each one, and `findings.csv` gives the source lines.

| Source file | Kernels | Class | Cause |
| --- | ---: | --- | --- |
| `mmid.cu` | 1 | confirmed | A shuffle is between a shared write and a shared read, but it does not order shared memory. Reported in llama.cpp issue [28376](https://github.com/ggml-org/llama.cpp/issues/28376), fixed by [28475](https://github.com/ggml-org/llama.cpp/pull/28475). Two equal input IDs also make two threads write one entry (input-conditional). |
| `mmvf.cu` | 4 | confirmed | All threads of a warp write one shared slot. |
| `norm.cu` | 1 | confirmed | A second reduction writes the shared buffer while another warp still reads it. |
| `topk-moe.cu` | 12 | input-conditional | A NaN makes the threads of a warp select different experts and write one entry. |

To check another CUDA kernel, mount its folder and run `faial-drf --subgroup-size 32 --all-dims FILE.cu`.

### B. The proofs

```sh
docker build -t warpdrf-proofs --target proofs .
docker run --rm warpdrf-proofs
```

The script compiles the proofs and prints three theorems. After each theorem, the line `Closed under the global context` says that it uses no axioms:

- `delayed_agreement`: Theorem 3.2, SSO with delayed visibility, for both configurations.
- `sso_agreement`: the same for SSO with immediate visibility.
- `warpdrf_fails_under_spec`: Spec does not give the guarantee (Figure 4).

`src/warpdrf-proofs/src/Warp/README.md` explains the model and relates it to the paper. The folders `Approx`, `Core`, `Drf`, `Expr`, and `U` belong to the earlier Faial proofs. One lemma there (`Core/TClos.v`, `inv_app`) is not proven; the theorems above do not use it.

### C. Table 3

First translate the suites in the container, then run them on the machine with the GPU. The run script needs only Python 3.

```sh
mkdir -p out
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/out:/out" warpdrf conformance/raise.py table3 BACKEND /out      # metal, cuda, or vulkan
python3 conformance/run.py out/table3-metal-w32 metal                                    # a Mac
python3 conformance/run.py out/table3-cuda-w32 cuda --nvcc="-arch=sm_89"                 # an NVIDIA GPU; -arch must fit it
python3 conformance/run.py out/table3-vulkan-w32 vulkan --amber AMBER --device 0         # a Vulkan GPU
```

- The last line gives the mismatches for the columns of Table 3. `full-warp` is the column "CUDA".
- `--tests 500` for `raise.py` makes a short run (85 s on an Apple M1).
- `--width 16` or `--width 64` selects the warp size of the device. NVIDIA and Apple GPUs use 32, which is the default.
- `conformance/build_amber.sh DIR` builds Amber. `conformance/build_amber.sh DIR android` builds it for a phone; push `amber_ndk` to a folder of the phone and use `--adb FOLDER` in place of `--amber`.
- `vulkaninfo --summary` lists the numbers for `--device`. The default is the first device, which can be the GPU of the processor.
- For the row with `-Xcicc=-O0`, use `--nvcc="-arch=sm_89 -Xcicc=-O0"`.

What to expect: the column `full-warp` has no mismatch on any device. The other columns depend on the device, the driver, and the compiler version, so an exact number of the paper needs the same versions.

The rows for HIP and DirectX have no batch script. The raiser translates single tests for them: `simt-step-test-raiser TEST.mlir --mlir-to-hip` and `--mlir-to-hlsl-directx`.

### D. Figure 5

See `cuda-complete-warp/README.md`. The script needs CUDA 13.0 and a Jetson Thor. The recorded output of all 24 combinations is in `cuda-complete-warp/results/`. The script overwrites it, so work on a copy.

### E. The later suites

After the submission of the paper we made stronger suites. Each test launches one complete warp of the device, and about 90% of the tests have a loop that threads leave in different iterations.

```sh
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/out:/out" warpdrf conformance/raise.py exits BACKEND /out --width 32
python3 conformance/run.py out/exits-metal-w32 metal
```

The backends are `metal`, `cuda`, `vulkan`, and `vulkan-maximal`. The last one declares the SPIR-V mode `MaximallyReconvergesKHR`, needs a device with `VK_KHR_shader_maximal_reconvergence`, and needs Amber from `build_amber.sh`, which adds this feature.

Recorded mismatches of 10,000 tests, December 2026. `conformance/results/` has the result of each test.

| Device, backend, warp size | Full-warp | SMR | FMR |
| --- | ---: | ---: | ---: |
| Intel Arc A770, Vulkan, 32, with and without the mode | 0 | 0 | 0 |
| Intel UHD 770, Vulkan, 32, with and without the mode | 0 | 0 | 0 |
| Mali-G715, Vulkan with the mode, 16 | 0 | 0 | 0 |
| Mali-G715, Vulkan without the mode, 16 | 0 (+1) | 3,831 (+1) | 5,127 |
| PowerVR DXT-48-1536, Vulkan with the mode, 32 | 0 | 2 (+147) | 22 (+186) |
| PowerVR DXT-48-1536, Vulkan without the mode, 32 | 0 | 2,319 | 3,130 (+1) |
| Jetson Thor, Vulkan, 32, with and without the mode | 0 | 0 | 5,818 |
| NVIDIA RTX 4070, Vulkan, 32, with and without the mode | 0 | 2 | 5,818 |
| Jetson Thor, CUDA (nvcc 13.3.73), 32 | 0 | 3,136 | 4,450 |
| NVIDIA RTX 4070, CUDA (nvcc 13.2.86), 32 | 0 | 2,948 | 4,252 |
| NVIDIA RTX 4070, CUDA with `-Xcicc=-O0`, 32 | 0 | 1,719 | 2,886 |
| Apple M1 and M4 Pro, Metal, 32 | 0 | 3,871 | 5,207 |

`(+n)`: n tests without a result, because the driver rejects the shader or its compiler does not finish.

## Differences from the paper

- **Launch size of Table 3.** The suites of Table 3 launch 4 threads for each test. Section 4.1 and Table 2 say that each test launches one complete warp. Only the later suites do that.
- **Metal.** Metal has no mismatch in the suites of Table 3. In the later suites it fails 3,871 SMR tests, all with a loop that threads leave in different iterations. So Metal does not support SMR in general, which Section 4.3 says.
- **SPIR-V mode.** The suites of Table 3 do not declare `MaximallyReconvergesKHR`. The later suites run with and without it.
- **Devices.** The later suites ran on 8 of the 16 pairs of Table 3, on the Mali-G715, and on the Jetson Thor with Vulkan. The Apple M4 of Table 3 is an M4 Pro.
- **Checker version.** The package has the version that made Tables 4 and 5. Later versions in the public repository have more soundness fixes and stricter rules, and they give different alarms on these kernels.

## Regenerate the suites

`conformance/suites/` has the suites as archives. The generator is deterministic. The basic test compares the first 50 tests of each suite with recorded digests. To make a complete suite again (about 5 minutes for each suite):

```sh
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/out:/out" -e OUT_ROOT=/out -e SUBGROUP_WIDTH=32 warpdrf /opt/simt-step/tools/simt-step-fuzz/generate_suites.sh
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/out:/out" -e OUT_ROOT=/out warpdrf /opt/simt-step-table3/tools/simt-step-fuzz/generate_suites.sh
```

## Sources and licences

| Folder | Version | Licence |
| --- | --- | --- |
| `src/faial-subgroup` | github.com/ArberSephirotheca/faial-subgroup, commit `84901975` | MIT |
| `src/c-to-json` | github.com/ArberSephirotheca/c-to-json, a local version of July 2026 with JSON output | MIT |
| `src/simt-step` | github.com/ArberSephirotheca/SIMT-Step, commit `ad0aa6fab`, for the later suites | MIT |
| `src/simt-step-table3` | the same repository, commit `39f60881f`, for the suites of Table 3 | MIT |
| `src/warpdrf-proofs` | github.com/ArberSephirotheca/warpDRF-core, commit `f2ce804` | MIT; the earlier Faial proofs in it were first published under the Unlicense |
| `checker/llama.cpp` | llama.cpp, commit `42fc243`, the folder `ggml` without the other backends | MIT |

All other files of this package have the MIT licence in `LICENSE`.

The copies of public commits differ from the commits only in local paths in documents, in two helper scripts of SIMT-Step, in the licence notices of SIMT-Step and the proofs, and in one removed output file of WarpDRF-Faial.

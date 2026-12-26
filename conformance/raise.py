#!/usr/bin/env python3
"""Translate the conformance tests to the code of one GPU backend. Runs in the container.

  raise.py {table3,exits} {metal,cuda,vulkan,vulkan-maximal} OUT [--width W] [--tests N] [--jobs N]

table3           the suites of Table 3: 4 threads for each test, no loop that threads leave early
exits            the later suites: one complete warp of W threads, loops that threads leave early
vulkan-maximal   declares the SPIR-V mode MaximallyReconvergesKHR (only for the suites `exits`)

Writes OUT/<suites>-<backend>-w<W>/{full-warp,SMR,FMR}/. The configuration `full-warp` is the
column "CUDA" of Table 3. The raiser runs the interpreter, so each output file contains the
expected counts. Metal and CUDA put 20 tests into one file, each in its own namespace."""
import argparse, concurrent.futures, os, pathlib, subprocess, sys, tarfile, tempfile

HERE = pathlib.Path(__file__).resolve().parent
CONFIGS = {"full-warp": "fuzz-tests_uniform", "SMR": "fuzz-tests-switch-no-subgroup", "FMR": "fuzz-tests-switch-subgroup"}
PER_FILE = 20
DRIVER = """
struct Entry { int id; int (*run)(); };
static const Entry entries[] = {%s};
int main(int argc, char **argv) {
  for (const Entry &e : entries) {
    bool wanted = argc == 1;
    for (int i = 1; i < argc; ++i) wanted |= atoi(argv[i]) == e.id;
    if (!wanted) continue;
    fprintf(stderr, "BEGIN %%d\\n", e.id); fflush(stderr);
    int code = e.run();
    fprintf(stderr, "END %%d %%d\\n", e.id, code); fflush(stderr);
  }
  return 0;
}
"""
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("suites", choices=["table3", "exits"])
ap.add_argument("backend", choices=["metal", "cuda", "vulkan", "vulkan-maximal"])
ap.add_argument("out", type=pathlib.Path)
ap.add_argument("--width", type=int, default=32, choices=[16, 32, 64], help="warp size of the device (default: 32)")
ap.add_argument("--tests", type=int, default=10000, help="only the first N tests of each suite")
ap.add_argument("--jobs", type=int, default=os.cpu_count())
args = ap.parse_args()
if args.suites == "table3" and args.backend == "vulkan-maximal":
    sys.exit("the suites of Table 3 do not declare the mode; use the backend `vulkan`")

SOURCE = "simt-step-table3" if args.suites == "table3" else "simt-step"
RAISER = os.environ.get("RAISER", f"/opt/{SOURCE}/build/tools/simt-step-test-raiser/simt-step-test-raiser")
FLAGS = {"metal": ["--mlir-to-msl"], "cuda": ["--mlir-to-cuda"], "vulkan": ["--mlir-to-glsl-amber"],
         "vulkan-maximal": ["--mlir-to-glsl-amber", "--maximal-reconvergence"]}[args.backend]
FLAGS += ["--no-wrapper", "--no-f64"]
if args.suites == "table3":
    FLAGS.append(f"--subgroup-width={args.width}")
number = lambda path: int(path.name.split("_")[1])


def translate(test):
    r = subprocess.run([RAISER, str(test), *FLAGS, f"--buffer-init-yaml={test.with_suffix('.yaml')}"], capture_output=True, text=True, timeout=300)
    if r.returncode or not r.stdout:
        raise SystemExit(f"the raiser failed: {test}: {r.stderr[-300:]}")
    return r.stdout


def amber(tests, out):
    for test in tests:
        (out / f"{test.stem}.amber").write_text(translate(test))


def batch(tests, out):
    """Put the tests in one file. Only `main` changes: it becomes `run` in the namespace of the test."""
    metal = args.backend == "metal"
    starts = ["static const char *kShaderSource"] if metal else ["\n__device__ ", "\n__global__ "]
    main = "int main() {" if metal else "int main(){"
    common, parts = set(), []
    for test in tests:
        text = translate(test)
        cut = min(text.index(s) for s in starts if s in text)
        assert text.count(main) == 1, test
        common.add(text[:cut])
        parts.append(f"namespace t{number(test)} {{\n{text[cut:].replace(main, 'static ' + main.replace('main', 'run'))}\n}}\n")
    assert len(common) == 1, "the common code differs"
    extra = "#include <cstdlib>\n" if metal else "#include <cstdlib>\n#undef assert\n#define assert(c) do { if (!(c)) return 1; } while (0)\n"
    entries = ", ".join(f"{{{number(t)}, t{number(t)}::run}}" for t in tests)
    name = f"b{number(tests[0]):05}.{'mm' if metal else 'cu'}"
    (out / name).write_text(common.pop() + extra + "".join(parts) + DRIVER % entries)


for config, suite in CONFIGS.items():
    out = args.out / f"{args.suites}-{args.backend}-w{args.width}" / config
    if out.exists():
        sys.exit(f"{out} already exists; remove it first")
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = suite if args.suites == "table3" else f"{suite}-w{args.width}"
        with tarfile.open(HERE / "suites" / f"{folder}.tar.xz") as tar:
            tar.extractall(tmp, filter="data")
        tests = sorted(pathlib.Path(tmp, folder).glob("*.mlir"), key=number)[:args.tests]
        groups = [tests[i:i + PER_FILE] for i in range(0, len(tests), PER_FILE)]
        write = amber if args.backend.startswith("vulkan") else batch
        with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(lambda g: write(g, out), groups))
    print(f"{config}: {len(tests)} tests -> {out}", flush=True)

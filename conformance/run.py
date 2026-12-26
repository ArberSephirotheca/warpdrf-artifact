#!/usr/bin/env python3
"""Run the output of raise.py on a GPU. Runs on the machine with the GPU and needs only Python 3.8.

  run.py DIR metal                                   macOS with the Xcode command line tools
  run.py DIR cuda --nvcc="-arch=sm_89"               Linux with nvcc and an NVIDIA GPU
  run.py DIR vulkan --amber PATH [--device N]        Vulkan through Amber (build_amber.sh)
  run.py DIR vulkan --adb REMOTE_DIR                 an Android phone; REMOTE_DIR has amber_ndk

A test passes if every thread count agrees with the interpreter. Each test that does not
pass runs a second time alone in its own process. Writes DIR/<configuration>/results.csv
(test, result, detail, and the same for the second run), and prints one row of Table 3."""
import argparse, collections, concurrent.futures, csv, os, pathlib, re, shlex, subprocess, sys, tempfile, threading, time

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("dir", type=pathlib.Path)
ap.add_argument("backend", choices=["metal", "cuda", "vulkan"])
ap.add_argument("--nvcc", default="", metavar="OPTIONS", help="options for nvcc; -arch must fit the GPU")
ap.add_argument("--amber", default="amber")
ap.add_argument("--device", help="number of the Vulkan device (default: the first)")
ap.add_argument("--adb", metavar="REMOTE_DIR", help="run on the phone that adb shows; pushes the tests to REMOTE_DIR")
ap.add_argument("--compile-jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
ap.add_argument("--run-jobs", type=int, default=2)
ap.add_argument("--configurations", default="full-warp,SMR,FMR")
args = ap.parse_args()
LIMIT = 20  # seconds without a result before a test counts as a timeout


# Metal and CUDA: compile a file of 20 tests and run it.
def build(source, exe):
    cc = (["clang++", "-std=c++17", "-O0", "-x", "objective-c++", str(source), "-framework", "Metal", "-framework", "Foundation"]
          if args.backend == "metal" else ["nvcc", *shlex.split(args.nvcc), "-w", str(source)])
    r = subprocess.run([*cc, "-o", str(exe)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
    if r.returncode:
        raise SystemExit(f"cannot compile {source}:\n{r.stderr[-1500:]}")


def launch(exe, tests):
    """Return {test: (result, detail)}. A test is missing if the process ended before it."""
    p = subprocess.Popen([str(exe), *map(str, tests)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace")
    last, killed = [time.time()], []

    def watch():
        while p.poll() is None:
            if time.time() - last[0] > LIMIT:
                killed.append(True)
                p.kill()
                return
            time.sleep(0.2)
    threading.Thread(target=watch, daemon=True).start()
    done, current, text = {}, None, []
    for line in p.stderr:
        last[0] = time.time()
        if line.startswith("BEGIN "):
            current, text = int(line.split()[1]), []
        elif line.startswith("END "):
            detail = " ".join(text)[:160]
            wrong = "mismatch" if re.search(r"expected=\S+ actual=", detail) else "error"
            done[current] = ("pass", "") if line.split()[2] == "0" else (wrong, detail)
            current = None
        else:
            text.append(line.strip())
    p.wait()
    if current is not None:
        done[current] = ("timeout" if killed else "crash", f"exit {p.returncode} " + " ".join(text)[:140])
    return done


def run_file(source, tmp):
    exe = pathlib.Path(tmp, source.stem)
    build(source, exe)
    tests = [int(x) for x in re.findall(r"\{(\d+), t\d+::run\}", source.read_text())]
    with GPU:
        first, todo = {}, tests
        while todo:
            got = launch(exe, todo) or {todo[0]: ("crash", "no output")}
            first.update(got)
            todo = [t for t in todo if t not in first]
        rows = [(t, *first[t], *(launch(exe, [t]).get(t, ("crash", "no output")) if first[t][0] != "pass" else ("", ""))) for t in tests]
    exe.unlink()
    return rows


# Vulkan: run 50 Amber files in one process.
def amber(files, limit):
    """Return {file: (result, detail)}, or None if Amber did not report every file."""
    names = [f.name for f in files]
    if args.adb:
        cmd = ["adb", "shell", f"cd {args.adb}/tests && timeout {limit} ../amber_ndk -d -t vulkan1.1 {' '.join(names)} 2>&1"]
    else:
        cmd = [args.amber, *(["-D", args.device] if args.device else []), "-d", "-t", "vulkan1.1", *names]
    try:
        out = subprocess.run(cmd, cwd=files[0].parent, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                             timeout=limit + (20 if args.adb else 0)).stdout
    except subprocess.TimeoutExpired:
        return None
    failed = {}
    for line in out.splitlines():
        name, colon, detail = line.partition(": ")
        if colon and name in names:
            failed[name] = ("mismatch" if "Buffers have different values" in detail else "error", detail[:160])
    m = re.search(r"Summary: (\d+) pass, (\d+) fail", out)
    if not m or int(m[1]) + int(m[2]) != len(names) or int(m[2]) != len(failed):
        return None
    return {f: failed.get(f.name, ("pass", "")) for f in files}


def run_amber(files):
    alone = lambda f: (amber([f], LIMIT) or {f: ("timeout or crash", "")})[f]
    first = amber(files, 60) or {f: alone(f) for f in files}
    return [(int(f.name.split("_")[1]), *first[f], *(alone(f) if first[f][0] != "pass" else ("", ""))) for f in files]


GPU = threading.Semaphore(args.run_jobs)
row = []
for config in args.configurations.split(","):
    folder, start, rows = args.dir / config, time.time(), []
    if args.backend == "vulkan":
        files = sorted(folder.glob("*.amber"), key=lambda f: int(f.name.split("_")[1]))
        jobs, work, groups = args.run_jobs, run_amber, [files[i:i + 50] for i in range(0, len(files), 50)]
        if args.adb and files:
            subprocess.run(["adb", "shell", f"rm -rf {args.adb}/tests"], check=True)
            subprocess.run(["adb", "push", str(folder), f"{args.adb}/tests"], check=True, stdout=subprocess.DEVNULL)
    else:
        groups = sorted([*folder.glob("b*.mm"), *folder.glob("b*.cu")])
        jobs, work = args.compile_jobs, lambda f: run_file(f, tmp)
    if not groups:
        sys.exit(f"no tests in {folder}; run raise.py first")
    with tempfile.TemporaryDirectory() as tmp, concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        for n, result in enumerate(pool.map(work, groups), 1):
            rows += result
            if n % 25 == 0:
                print(f"  {config}: {len(rows)} tests, {time.time() - start:.0f} s", flush=True)
    with open(folder / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test", "result", "detail", "alone", "detail_alone"])
        w.writerows(rows)
    # A wrong count is a mismatch. For a crash or a timeout, the run in its own process decides.
    final = collections.Counter(r[1] if r[1] in ("pass", "mismatch") else r[3] for r in rows)
    other = sum(n for result, n in final.items() if result not in ("pass", "mismatch"))
    row.append(f"{final['mismatch']:,}/{len(rows):,}" + (f" (+{other:,} without a result)" if other else ""))
    print(f"{config}: {dict(final)}, {time.time() - start:.0f} s", flush=True)
print(f"\nmismatches  {args.dir.name}\n  " + "  |  ".join(f"{c} {r}" for c, r in zip(args.configurations.split(","), row)))

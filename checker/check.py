#!/usr/bin/env python3
"""Run WarpDRF-Faial on the 95 llama.cpp kernels and print Table 4 of the paper.

  check.py [--jobs N] [--match TEXT] [--out results.json]

kernels.json has the command line of each kernel (launch facts included) and the
verdict of the paper. The exit code is 1 if a verdict differs from the paper."""
import argparse, collections, concurrent.futures, json, os, pathlib, subprocess, sys, time

HERE = pathlib.Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--faial", default="faial-drf", help="the checker (default: faial-drf on PATH)")
ap.add_argument("--jobs", type=int, default=os.cpu_count())
ap.add_argument("--match", default="", help="run only the kernels whose name contains this text")
ap.add_argument("--timeout", type=int, default=300, help="seconds for each kernel")
ap.add_argument("--out", type=pathlib.Path, default=HERE / "results.json")
args = ap.parse_args()


def run(kernel):
    start = time.time()
    try:
        p = subprocess.run([args.faial, *kernel["args"]], cwd=HERE / "llama.cpp", capture_output=True, text=True, timeout=args.timeout)
        out, err, code = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired:
        out, err, code = "", "timeout", None
    try:
        [result] = json.loads(out)["kernels"]
        verdict = result["mem_drf"], result["subgroup_uniformity"]
    except (ValueError, KeyError):
        verdict = ("no verdict", "no verdict")
    return dict(id=kernel["id"], file=kernel["file"], stdout=out, stderr=err, exit_code=code, timed_out=code is None,
                elapsed_s=round(time.time() - start, 2), verdict=verdict)


kernels = [k for k in json.loads((HERE / "kernels.json").read_text()) if args.match in k["id"]]
if not kernels:
    sys.exit(f"no kernel matches {args.match!r}")
start, rows = time.time(), []
with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
    for n, row in enumerate(pool.map(run, kernels), 1):
        rows.append(row)
        print(f"[{n}/{len(kernels)}] memory={row['verdict'][0]:10} participation={row['verdict'][1]:18} {row['elapsed_s']:6.1f} s  {row['id']}", flush=True)
args.out.write_text(json.dumps(rows, indent=1))

count = collections.Counter(row["verdict"] for row in rows)
paper = collections.Counter((k["paper"]["memory"], k["paper"]["participation"]) for k in kernels)
print(f"\nTable 4: kernels for each verdict (paper in parentheses), {time.time() - start:.0f} s")
print(f"{'':28}{'participation passes':>24}{'participation alarm':>24}")
for memory, name in (("drf", "memory passes"), ("not_drf", "memory alarm")):
    cells = [f"{count[memory, p]} ({paper[memory, p]})" for p in ("drf", "undefined_behavior")]
    print(f"{name:28}{cells[0]:>24}{cells[1]:>24}")
wrong = [r["id"] for r, k in zip(rows, kernels) if r["verdict"] != (k["paper"]["memory"], k["paper"]["participation"])]
for name in wrong:
    print("DIFFERENT FROM THE PAPER:", name)
print("PASS: every verdict agrees with the paper" if not wrong else f"FAIL: {len(wrong)} verdicts differ")
sys.exit(bool(wrong))

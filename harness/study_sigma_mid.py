"""Speed and accuracy of intermediate upsampling factors for ND types 1/2.

The default policy (nd._resolve_upsampfac) chooses between sigma=2.0 and
sigma=1.25. FINUFFT 2.6 picks sigma from a cost model over 1.25 to 2.0,
and a spot check on an M5 Max found sigma=1.5 at the accuracy of sigma=2
in 1.5 to 1.7x less time on 256^3 at eps 1e-5 and 1e-6, where the policy
keeps 2.0. This script measures the whole table so a rule can be written:

  3D: N in {64, 128, 256}, density rho in {0.01, 0.06, 0.3, 1} (points per
      cell of the sigma=2 grid, M = rho * 8 N^3, capped at M_MAX),
  2D: N in {1024, 2048, 4096}, rho in {0.06, 0.3, 1},
  eps in {1e-3, 1e-4, 1e-5, 1e-6}, types 1 and 2,
  sigma in {1.25, 1.5, 1.75, 2.0} plus the policy's own choice.

Per row: kernel width, median execute time of 5 (after a GPU clock
warm-up and two untimed runs), rel-L2 against CPU FINUFFT fp64 at
eps=1e-10 (the exact oracle for the single-precision transforms). Writes
results/study_sigma_mid.json and prints a table. A subset of the table can
be selected on the command line, for example

    .venv/bin/python harness/study_sigma_mid.py --dim 2 --n 256,512 \
        --rho 0.01,0.1,0.6 --sigma 1.25,1.5,2.0 --eps 1e-4,1e-5 \
        --out results/study_sigma_mid_2d.json

    .venv/bin/python harness/study_sigma_mid.py [--quick]
"""

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import finufft as cpu
import mlx.core as mx

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import mlx_nufft.nd as nd                                  # noqa: E402
from mlx_nufft.nd import Type1PlanND, Type2PlanND          # noqa: E402

SIGMAS = (1.25, 1.5, 1.75, 2.0)
EPS = (1e-3, 1e-4, 1e-5, 1e-6)
CASES_3D = {64: (0.01, 0.06, 0.3, 1.0), 128: (0.01, 0.06, 0.3, 1.0),
            256: (0.01, 0.06, 0.3, 1.0)}
CASES_2D = {1024: (0.06, 0.3, 1.0), 2048: (0.06, 0.3, 1.0),
            4096: (0.06, 0.3, 1.0)}
M_MAX = 8_000_000
M_MIN = 20_000
OUT = pathlib.Path(__file__).resolve().parents[1] / "results" / "study_sigma_mid.json"


def _floats(text):
    return tuple(float(v) for v in text.split(","))


ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--dim", type=int, help="2 or 3 (default: both tables)")
ap.add_argument("--n", help="comma-separated grid sizes N (N^dim modes)")
ap.add_argument("--rho", help="comma-separated densities")
ap.add_argument("--sigma", help="comma-separated upsampling factors")
ap.add_argument("--eps", help="comma-separated tolerances")
ap.add_argument("--out", help="JSON output path")
ap.add_argument("--mmax", type=int, help="largest point count to run")
ap.add_argument("--report", nargs="+", metavar="JSON",
                help="print a markdown table from result files instead of running")
ARGS = ap.parse_args()
if ARGS.quick:
    CASES_3D = {64: (0.06,), 128: (0.06,)}
    CASES_2D = {1024: (0.3,)}
    EPS = (1e-3, 1e-5)
if ARGS.dim is not None or ARGS.n or ARGS.rho:
    rhos = _floats(ARGS.rho) if ARGS.rho else None
    ns = [int(v) for v in ARGS.n.split(",")] if ARGS.n else None
    for dim, cases in ((3, CASES_3D), (2, CASES_2D)):
        if ARGS.dim is not None and dim != ARGS.dim:
            cases.clear()
            continue
        keys = ns if ns else list(cases)
        new = {N: (rhos if rhos else cases.get(N, (0.06,))) for N in keys}
        cases.clear()
        cases.update(new)
if ARGS.sigma:
    SIGMAS = _floats(ARGS.sigma)
if ARGS.eps:
    EPS = _floats(ARGS.eps)
if ARGS.out:
    OUT = pathlib.Path(ARGS.out).resolve()
if ARGS.mmax:
    M_MAX = ARGS.mmax
CPU1 = {2: cpu.nufft2d1, 3: cpu.nufft3d1}
CPU2 = {2: cpu.nufft2d2, 3: cpu.nufft3d2}


def warm_gpu():
    a = mx.ones((2048, 2048))
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 0.1:
        mx.eval(a @ a)


def med_ms(f, n=5):
    warm_gpu()
    f(); f()
    ts = []
    for _ in range(n):
        mx.synchronize()
        t0 = time.perf_counter()
        f()
        mx.synchronize()
        ts.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(ts)), 1e3 * float(np.min(ts))


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    rng = np.random.default_rng(7)
    rows = []
    cases = [(3, N, rho) for N, rhos in CASES_3D.items() for rho in rhos] + \
            [(2, N, rho) for N, rhos in CASES_2D.items() for rho in rhos]
    for dim, N, rho in cases:
        M = int(rho * 2 ** dim * N ** dim)
        if M > M_MAX or M < M_MIN:
            print(f"skip {dim}D {N}^{dim} rho={rho}: M={M:.2e}", flush=True)
            continue
        shape = (N,) * dim
        x = tuple(rng.uniform(-np.pi, np.pi, M) for _ in range(dim))
        xf = tuple(v.astype(np.float32) for v in x)
        c = (rng.standard_normal(M) + 1j * rng.standard_normal(M)).astype(np.complex64)
        f = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
        t0 = time.perf_counter()
        ref1 = CPU1[dim](*x, c.astype(np.complex128), shape, eps=1e-10, isign=1)
        ref2 = CPU2[dim](*x, f.astype(np.complex128), eps=1e-10, isign=-1)
        print(f"== {dim}D {N}^{dim} M={M:.2e} rho={rho} (references {time.perf_counter()-t0:.0f} s)", flush=True)
        for eps in EPS:
            for typ, Cls, data, ref in ((1, Type1PlanND, c, ref1), (2, Type2PlanND, f, ref2)):
                auto, _ = nd._resolve_upsampfac(None, dim, typ, eps, shape, P=M)
                line = []
                for s in SIGMAS:
                    try:
                        p = Cls(xf, shape, eps=eps, upsampfac=s)
                        out = p.execute(data)
                        err = rel(out, ref)
                        t_med, t_min = med_ms(lambda: p.execute(data))
                        rows.append(dict(dim=dim, N=N, M=M, rho=rho, eps=eps, type=typ,
                                         sigma=s, w=int(p.w), ms=t_med, ms_min=t_min,
                                         err=err, auto=auto))
                        line.append(f"s={s}: {t_med:7.2f} ms w={p.w} err {err:.1e}")
                        del p, out
                    except Exception as e:           # noqa: BLE001
                        rows.append(dict(dim=dim, N=N, M=M, rho=rho, eps=eps, type=typ,
                                         sigma=s, error=f"{type(e).__name__}: {e}", auto=auto))
                        line.append(f"s={s}: FAILED {type(e).__name__}")
                    mx.clear_cache()
                print(f"  eps={eps:g} type{typ} auto={auto}: " + " | ".join(line), flush=True)
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text(json.dumps(dict(machine=mx.device_info().get("device_name", "?"),
                                       mlx=mx.__version__, rows=rows), indent=1))
    print(f"wrote {OUT}")


def report(paths):
    """Markdown table: per case, the sigma=2 time and, per other sigma, the
    speedup over it and the error ratio; the last column is the shipped
    policy's choice for the case (nd._resolve_upsampfac with P=M)."""
    rows, meta = [], {}
    for path in paths:
        d = json.loads(pathlib.Path(path).read_text())
        meta = d
        rows += [r for r in d["rows"] if "ms" in r]
    sigmas = sorted({r["sigma"] for r in rows} - {2.0})
    key = lambda r: (r["dim"], r["N"], r["rho"], r["eps"], r["type"])   # noqa: E731
    cases = sorted({key(r) for r in rows}, key=lambda k: (k[0], k[1], k[2], -k[3], k[4]))
    print(f"machine: {meta.get('machine')}, mlx {meta.get('mlx')}; rel-L2 against "
          "CPU FINUFFT fp64; x = sigma=2 time / this sigma's time, e = this "
          "sigma's error / sigma=2's.\n")
    head = "| dim | N | rho | eps | type | sigma=2 ms | " + " | ".join(
        f"sigma={s}: x, e" for s in sigmas) + " | policy |"
    print(head)
    print("|" + "---|" * (6 + len(sigmas) + 1))
    for k in cases:
        sub = {r["sigma"]: r for r in rows if key(r) == k}
        if 2.0 not in sub:
            continue
        b = sub[2.0]
        cells = []
        for s in sigmas:
            r = sub.get(s)
            cells.append("" if r is None else
                         f"{b['ms'] / r['ms']:.2f}, {r['err'] / b['err']:.2f}")
        pol, _ = nd._resolve_upsampfac(None, k[0], k[4], k[3], (k[1],) * k[0],
                                       P=b["M"])
        print(f"| {k[0]}D | {k[1]} | {k[2]:g} | {k[3]:.0e} | {k[4]} | "
              f"{b['ms']:.2f} | " + " | ".join(cells) + f" | {pol} |")


if __name__ == "__main__":
    if ARGS.report:
        report(ARGS.report)
    else:
        main()

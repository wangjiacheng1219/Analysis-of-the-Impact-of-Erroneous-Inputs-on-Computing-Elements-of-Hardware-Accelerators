# Fault-injection input generator for RedMulE / redmule_ce (FP16 GEMM: Z = Y + X*W).
# Based on golden-model/FP16/scripts/gemm.py (Yvan Tortorella, ETH Zurich & University of Bologna, Apache-2.0).
#
# Structure
#   samplers.py : WHICH values X, W, Y take          (pluggable; default "golden" = torch.rand, as in gemm.py)
#   this file   : everything else, fixed
#       - bit-true reference: bittrue_fma, accumulation order, FP16 conversion  (identical to gemm.py)
#       - output files: txt/*.txt, inc/*.h, golden.h, tensor_dim.h, net_parameters.h (same formats as gemm.py)
#       - NEW: --ops_csv  per-FMA feature log for conditional-AVF analysis
#       - NEW: --ops_only independent (x, w, y) triplets for the single-CE harness
#       - NEW: testbench files of gen_samples.py (--out/--meta/--tail): samples.txt "xxxx wwww yyyy zzzz"
#              read by tb_my_ce.sv, samples_meta.csv, samples_tail.npz. One sample = one FMA step of one
#              dot product (K = n_size, y = partial sum before the step, starting from Y).
#
# Differences from gemm.py (all deliberate):
#   - output directories are created if missing; existing files are NOT deleted
#   - golden.h pads the low half-word to 4 hex digits (gemm.py drops leading zeros -> wrong word if < 0x1000)
#   - --seed (optional; without it the run is unseeded, exactly like gemm.py)
#
# Example (same as `make gemm M=16 N=16 K=16`, plus the feature log):
#   python3 gemm_fi.py --m_size 16 --n_size 16 --k_size 16 --inc_dir inc --txt_dir txt --ops_csv ops.csv
import argparse
import ast
import csv
import importlib.util
import math
import os
from fractions import Fraction

import numpy as np

import samplers as S


# ----------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------
def to_numpy(t):
    """torch tensor or array-like -> numpy (keeps the sampled precision, normally float32)."""
    if hasattr(t, "detach"):
        t = t.detach().cpu().numpy()
    return np.asarray(t)

def hex16(v):
    return format(int(np.float16(v).view(np.uint16)), "x")

def fp_class(v):
    v = float(v)
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return "inf"
    if v == 0.0:
        return "zero"
    return "sub" if abs(v) < np.finfo(np.float16).tiny else "norm"   # tiny = smallest normal FP16


def exp2floor(v):
    v = float(v)
    if v == 0.0 or not math.isfinite(v):
        return None
    return math.frexp(v)[1] - 1


# ----------------------------------------------------------------------------------------------
# Bit-true reference (identical to gemm.py)
# ----------------------------------------------------------------------------------------------
def bittrue_fma(a, x, b):
    # Simulate FP16 FMA with intermediate rounding
    a_fp32 = np.float16(a).astype(np.float64)
    x_fp32 = np.float16(x).astype(np.float64)
    b_fp32 = np.float16(b).astype(np.float64)
    result = a_fp32 * x_fp32 + b_fp32
    return np.float16(result).astype(np.float64)


def fma_features(x, w, y, z):
    """Data features of one FMA step z = x*w + y (operands already FP16)."""
    x, w, y, z = float(x), float(w), float(y), float(z)
    p = x * w  # exact in float64
    ex, ew, ey, ez, ep = (exp2floor(v) for v in (x, w, y, z, p))
    d = ep - ey if (ep is not None and ey is not None) else None
    eff_sub = int(p != 0 and y != 0 and (p < 0) != (y < 0))
    tops = [e for e in (ep, ey) if e is not None]
    norm_shift = (max(tops) - ez) if (tops and ez is not None) else None
    if all(math.isfinite(v) for v in (x, w, y, z)):
        exact = int(Fraction(z) == Fraction(x) * Fraction(w) + Fraction(y))  # FP16 result has no rounding error
    else:
        exact = ""
    return dict(cls_x=fp_class(x), cls_w=fp_class(w), cls_y=fp_class(y), cls_z=fp_class(z),
                ex=ex, ew=ew, ey=ey, ep=ep, ez=ez, d=d, eff_sub=eff_sub,
                norm_shift=norm_shift, exact=exact)


def op_row(m, n, k, x, w, y, z):
    r = dict(m=m, n=n, k=k, x_hex=hex16(x), w_hex=hex16(w), y_hex=hex16(y), z_hex=hex16(z),
             x=float(np.float16(x)), w=float(np.float16(w)), y=float(np.float16(y)), z=float(z))
    r.update(fma_features(np.float16(x), np.float16(w), np.float16(y), z))
    return r


# ----------------------------------------------------------------------------------------------
# Output writers (formats of gemm.py)
# ----------------------------------------------------------------------------------------------
def tensor_to_string(M):
    # dump_utils.tensor_to_string: str(tensor.item()) + 'f', row-major
    return ", ".join(f"{np.asarray(v).item()}f" for v in np.asarray(M).ravel())


def write_txt(path, M):
    with open(path, "w") as f:
        for row in M:
            for v in row:
                f.write(hex16(v) + " ")
            f.write("\n")


def write_h(path, name, M):
    rows, cols = M.shape
    with open(path, "w") as f:
        f.write(" /* Header file generated by RedMulE Golden Model */\n")
        f.write(f"uint16_t {name} [{rows * cols}] = {{\n")
        for i in range(rows):
            for j in range(cols):
                last = (i == rows - 1 and j == cols - 1)
                f.write("0x" + hex16(M[i][j]) + (" " if last else ", "))
            f.write("\n")
        f.write("};")


def write_golden(path, Z):
    flat = np.asarray(Z, dtype=np.float16).ravel()
    with open(path, "w") as f:
        f.write(" /* Header file generated by RedMulE Golden Model */\n")
        f.write(f"uint32_t golden [{int(flat.size / 2)}] = {{\n")
        i = 0
        while i < flat.size - 1:
            f.write("0x" + hex16(flat[i + 1]) + hex16(flat[i]).zfill(4) + ",\n")
            i += 2
        if flat.size % 2 != 0:
            f.write("0x0000" + hex16(flat[i]).zfill(4) + ",\n")
        f.write("};")


def write_tensor_dim(path, M, N, K):
    with open(path, "w") as f:
        f.write(" /* Header file generated by RedMulE Golden Model */\n")
        f.write("#ifndef __TENSOR_DIM__\n#define __TENSOR_DIM__\n\n")
        f.write(f"#define M_SIZE  {M} \n#define N_SIZE  {N} \n#define K_SIZE  {K}\n")
        f.write("#define SRC_FMT FP16\n#define DST_FMT FP16\n#define FPFORMAT 16\n")
        f.write("uint8_t gemm_ops = GEMM; \n\n#endif\n")


CSV_FIELDS = ["m", "n", "k", "x_hex", "w_hex", "y_hex", "z_hex", "x", "w", "y", "z",
              "cls_x", "cls_w", "cls_y", "cls_z", "ex", "ew", "ey", "ep", "ez",
              "d", "eff_sub", "norm_shift", "exact"]


def write_ops_csv(path, rows):
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: ("" if r[k] is None else r[k]) for k in CSV_FIELDS})


def bits16(v):
    return int(np.float16(v).view(np.uint16))


def write_tb_samples(dots, args):
    """Write samples.txt / samples_meta.csv / samples_tail.npz in the formats of gen_samples.py.
    dots: list of dict(y0=FP16, steps=[(x, w, y_before, z_after), ...])."""
    rng = np.random.default_rng(None if args.seed is None else [args.seed, 2])  # own stream, sampler untouched
    if args.all_steps:
        picks = [(d, k) for d in range(len(dots)) for k in range(len(dots[d]["steps"]))]
    else:
        n = len(dots) if args.n_samples <= 0 else min(args.n_samples, len(dots))
        chosen = np.sort(rng.choice(len(dots), size=n, replace=False)) if n < len(dots) else np.arange(n)
        picks = [(int(d), int(rng.integers(len(dots[d]["steps"])))) for d in chosen]

    tail_x, tail_w, offset = [], [], [0]
    with open(args.out, "w") as f_txt, open(args.meta, "w", newline="") as f_csv:
        meta = csv.writer(f_csv)
        meta.writerow(["sample_id", "K", "k", "x", "w", "y", "z_ref",
                       "x_val", "w_val", "y_val", "z_val",
                       "z_final", "z_final_val", "exact_final_val"])
        for sid, (d, k) in enumerate(picks):
            steps = dots[d]["steps"]
            x, w, y, z = steps[k]
            for (xj, wj, _, _) in steps[k + 1:]:
                tail_x.append(bits16(xj)); tail_w.append(bits16(wj))
            offset.append(len(tail_x))
            zf = steps[-1][3]
            exact = Fraction(float(dots[d]["y0"])) + sum(Fraction(float(a)) * Fraction(float(b))
                                                         for a, b, _, _ in steps)
            xb, wb, yb, zb, zfb = (bits16(v) for v in (x, w, y, z, zf))
            f_txt.write(f"{xb:04x} {wb:04x} {yb:04x} {zb:04x}\n")
            meta.writerow([sid, len(steps), k, f"{xb:04x}", f"{wb:04x}", f"{yb:04x}", f"{zb:04x}",
                           float(x), float(w), float(y), float(z),
                           f"{zfb:04x}", float(zf), float(exact)])
    np.savez_compressed(args.tail, x=np.array(tail_x, dtype=np.uint16),
                        w=np.array(tail_w, dtype=np.uint16), offset=np.array(offset, dtype=np.int64))
    print(f"wrote {len(picks)} samples to {args.out}, {args.meta} and {args.tail}")


def summarize(rows):
    n = len(rows)
    if not n:
        return
    frac = lambda pred: sum(1 for r in rows if pred(r)) / n
    print(f"\n== coverage over {n} FMA steps ==")
    print(f"x==0 {frac(lambda r: r['cls_x'] == 'zero'):.1%} | w==0 {frac(lambda r: r['cls_w'] == 'zero'):.1%} | "
          f"subnormal operand {frac(lambda r: 'sub' in (r['cls_x'], r['cls_w'], r['cls_y'])):.1%} | "
          f"inf/nan result {frac(lambda r: r['cls_z'] in ('inf', 'nan')):.1%}")
    print(f"effective subtraction {frac(lambda r: r['eff_sub'] == 1):.1%} | exact result {frac(lambda r: r['exact'] == 1):.1%}")
    ds = [r['d'] for r in rows if r['d'] is not None]
    if ds:
        bins = [(-99, -12), (-11, -6), (-5, -2), (-1, 1), (2, 5), (6, 11), (12, 99)]
        print("d = e_p - e_y: " + "  ".join(f"[{lo},{hi}] {sum(lo <= d <= hi for d in ds) / n:.1%}" for lo, hi in bins))
    ns = [r['norm_shift'] for r in rows if r['norm_shift'] is not None]
    if ns:
        print(f"normalisation shift >=2 (cancellation) {sum(s >= 2 for s in ns) / n:.1%}")


# ----------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------
def parse_param(s):
    if "=" not in s:
        raise argparse.ArgumentTypeError(f"--sampler_param expects key=value, got '{s}'")
    k, v = s.split("=", 1)
    try:
        v = ast.literal_eval(v)
    except (ValueError, SyntaxError):
        pass  # keep as string
    return k, v


def load_sampler_module(path):
    spec = importlib.util.spec_from_file_location(os.path.splitext(os.path.basename(path))[0], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # its @register_sampler decorators add to samplers.SAMPLERS


def main():
    ap = argparse.ArgumentParser("RedMulE FP16 GEMM fault-injection input generator")
    ap.add_argument("--m_size", type=int, default=3)
    ap.add_argument("--n_size", type=int, default=3)
    ap.add_argument("--k_size", type=int, default=3)
    ap.add_argument("--file_name", type=str, default="net_parameters.h")
    ap.add_argument("--inc_dir", type=str, default=None)
    ap.add_argument("--txt_dir", type=str, default=None)
    # sampling interface
    ap.add_argument("--sampler", type=str, default="golden", help="input sampler (default: golden = torch.rand, as gemm.py)")
    ap.add_argument("--sampler_param", type=parse_param, action="append", default=[], metavar="KEY=VALUE",
                    help="parameter forwarded to the sampler (repeatable)")
    ap.add_argument("--sampler_module", type=str, action="append", default=[],
                    help="extra .py file defining samplers with @register_sampler (repeatable)")
    ap.add_argument("--list_samplers", action="store_true")
    ap.add_argument("--seed", type=int, default=None, help="optional; unseeded if omitted (as gemm.py)")
    # analysis outputs
    ap.add_argument("--ops_csv", type=str, default=None, help="per-FMA feature log")
    ap.add_argument("--ops_only", type=int, default=0, help="N independent (x,w,y) triplets instead of matrices")
    # testbench files (same names/defaults as gen_samples.py)
    ap.add_argument("--out", default="samples.txt")
    ap.add_argument("--meta", default="samples_meta.csv")
    ap.add_argument("--tail", default="samples_tail.npz")
    ap.add_argument("--n_samples", type=int, default=0,
                    help="samples, one per dot product; 0 = one for every dot product (M*K)")
    ap.add_argument("--all_steps", action="store_true", help="export every FMA step of every dot product")
    args = ap.parse_args()

    for path in args.sampler_module:
        load_sampler_module(path)
    if args.list_samplers:
        for name, cls in sorted(S.SAMPLERS.items()):
            print(f"{name:12s} {(cls.__doc__ or '').strip().splitlines()[0]}")
        return

    sampler = S.build_sampler(args.sampler, seed=args.seed, **dict(args.sampler_param))
    print(f"sampler: {sampler.describe()}")
    rows = []
    dots = []   # dot products for the testbench files

    if args.ops_only > 0:
        # ---------------------------------------------------------------- triplets (single CE)
        x, w, y = (to_numpy(t).reshape(-1) for t in sampler.sample_ops(args.ops_only))
        for i in range(args.ops_only):
            z = bittrue_fma(x[i], w[i], y[i])
            rows.append(op_row(i, 0, 0, x[i], w[i], y[i], z))
            dots.append(dict(y0=np.float16(y[i]),
                             steps=[(np.float16(x[i]), np.float16(w[i]), np.float16(y[i]), z)]))  # K = 1
        if args.txt_dir:
            os.makedirs(args.txt_dir, exist_ok=True)
            for fname, col in (("x_input", "x_hex"), ("w_input", "w_hex"), ("y_input", "y_hex"), ("z_output", "z_hex")):
                with open(os.path.join(args.txt_dir, fname + ".txt"), "w") as f:
                    f.write("\n".join(r[col] for r in rows) + "\n")
    else:
        # ---------------------------------------------------------------- matrices (as gemm.py)
        M, N, K = args.m_size, args.n_size, args.k_size
        X, W, Y = (to_numpy(t) for t in sampler.sample_gemm(M, N, K))
        assert X.shape == (M, N) and W.shape == (N, K) and Y.shape == (M, K), "sampler returned wrong shapes"

        # Same loop as matrix_multiply_with_bittrue_fma in gemm.py (inner dimension = n_size)
        Z = np.zeros((M, K), dtype=np.float64)
        for m in range(M):
            for k in range(K):
                acc = Y[m, k].astype(np.float64)  # Start with Y as accumulator
                steps = []
                for n in range(N):
                    z = bittrue_fma(X[m, n], W[n, k], acc)
                    rows.append(op_row(m, n, k, X[m, n], W[n, k], acc, z))
                    steps.append((np.float16(X[m, n]), np.float16(W[n, k]), np.float16(acc), z))
                    acc = z
                Z[m, k] = acc
                dots.append(dict(y0=np.float16(Y[m, k]), steps=steps))
        Z = Z.astype(np.float16)

        with open(args.file_name, "w") as f:
            f.write("fp16 X[IN_CH*MID_CH] = {" + tensor_to_string(X) + "};\n")
            f.write("fp16 W[MID_CH*OUT_CH] = {" + tensor_to_string(W) + "};\n")
            f.write("fp16 Y[MID_CH*OUT_CH] = {" + tensor_to_string(Y) + "};\n")
            f.write("fp16 Z[IN_CH*OUT_CH] = {" + tensor_to_string(Z) + "};\n")
        if args.txt_dir:
            os.makedirs(args.txt_dir, exist_ok=True)
            for fname, T in (("x_input", X), ("w_input", W), ("y_input", Y), ("z_output", Z)):
                write_txt(os.path.join(args.txt_dir, fname + ".txt"), T)
        if args.inc_dir:
            os.makedirs(args.inc_dir, exist_ok=True)
            for fname, var, T in (("x_input", "x_inp", X), ("w_input", "w_inp", W),
                                  ("y_input", "y_inp", Y), ("z_output", "z_oup", Z)):
                write_h(os.path.join(args.inc_dir, fname + ".h"), var, T)
            write_golden(os.path.join(args.inc_dir, "golden.h"), Z)
            write_tensor_dim(os.path.join(args.inc_dir, "tensor_dim.h"), M, N, K)

    if args.ops_csv:
        write_ops_csv(args.ops_csv, rows)
    write_tb_samples(dots, args)
    summarize(rows)


if __name__ == "__main__":
    main()

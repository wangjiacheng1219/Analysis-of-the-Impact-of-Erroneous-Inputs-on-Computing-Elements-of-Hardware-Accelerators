"""Post-process the raw testbench output into one analysis table.

  fi_results.csv  (raw, written by tb_my_ce.sv, never modified)
  samples.txt / samples_meta.csv  (inputs of the run)
        |
        v
  fi_results_full.csv = raw columns
                      + error metrics computed from z_ref / z_fault   (FP16 via numpy, like the golden model)
                      + sample context: x, w, y, K, k, z_final ...   (from samples_meta.csv)
                      + data features: d, eff_sub, norm_shift, exact (same definitions as gemm_fi.py)
                      + model_ok: for faults on the operands x/w/y, z_fault predicted by the golden FMA

Usage (notebook)
  from fi_postprocess import postprocess
  df = postprocess("../fi_results.csv", "../samples_meta.csv")      # returns a DataFrame

Usage (terminal)
  python3 fault_analysis/fi_postprocess.py
  python3 fault_analysis/fi_postprocess.py --results fi_results.csv --meta samples_meta.csv --out fi_results_full.csv
Column names of the raw file can be changed with --col_* if the testbench uses different ones.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gemm_fi import bittrue_fma, fma_features  # same FMA and feature definitions as the generator


def hex_to_u16(col):
    return col.astype(str).str.strip().apply(lambda h: int(h, 16)).to_numpy(np.uint16)


def fp16_metrics(ref_u16, fault_u16):
    xor = ref_u16 ^ fault_u16
    rv = ref_u16.view(np.float16).astype(np.float64)
    fv = fault_u16.view(np.float16).astype(np.float64)

    def order(b):  # FP16 bit pattern -> integer on a monotone scale (distance = ulps)
        mag = (b & 0x7FFF).astype(np.int64)
        return np.where(b & 0x8000, -mag, mag)

    with np.errstate(invalid="ignore", divide="ignore"):
        abs_err = np.abs(fv - rv)
        scaled = abs_err / np.where(rv != 0, np.abs(rv), np.nan)
    return pd.DataFrame({
        "output_xor": [f"{v:04x}" for v in xor],
        "hamming_distance": [bin(int(v)).count("1") for v in xor],
        "sign_changed": (xor & 0x8000) != 0,
        "exponent_changed": (xor & 0x7C00) != 0,
        "fraction_changed": (xor & 0x03FF) != 0,
        "abs_error": abs_err,
        "scaled_error": scaled,          # abs_error / |z_ref|
        "ulp_distance": np.abs(order(fault_u16) - order(ref_u16)),
        "output_changed": xor != 0,
    })


def postprocess(results="fi_results.csv", meta="samples_meta.csv", out=None,
                col_sample="sample_id", col_target="operand", col_bit="bit_idx",
                col_ref="z_ref", col_fault="z_fault", verbose=True):
    """Build the analysis table and return it as a DataFrame (also written to `out` if given)."""
    a = argparse.Namespace(results=results, meta=meta, out=out, col_sample=col_sample, col_target=col_target,
                           col_bit=col_bit, col_ref=col_ref, col_fault=col_fault)

    raw = pd.read_csv(a.results, dtype={a.col_ref: str, a.col_fault: str})
    meta = pd.read_csv(a.meta, dtype={c: str for c in ("x", "w", "y", "z_ref", "z_final")})
    for c in (a.col_sample, a.col_target, a.col_bit, a.col_ref, a.col_fault):
        if c not in raw.columns:
            raise ValueError(f"column '{c}' not in {a.results}; columns are {list(raw.columns)} "
                             f"(pass col_*=... / --col_* to rename)")

    # 1) metrics from the two output words; drop old metric columns written by the TB, if any
    metrics = fp16_metrics(hex_to_u16(raw[a.col_ref]), hex_to_u16(raw[a.col_fault]))
    full = pd.concat([raw.drop(columns=[c for c in metrics.columns if c in raw.columns]), metrics], axis=1)

    # 2) sample context + data features (one row per sample, joined on sample_id)
    f16 = lambda h: np.uint16(int(h, 16)).view(np.float16)
    feats = pd.DataFrame([fma_features(f16(r.x), f16(r.w), f16(r.y), float(f16(r.z_ref)))
                          for r in meta.itertuples()])
    ctx = pd.concat([meta[["sample_id", "K", "k", "x", "w", "y", "x_val", "w_val", "y_val",
                           "z_final", "z_final_val", "exact_final_val"]].rename(
                        columns={"x": "x_hex", "w": "w_hex", "y": "y_hex"}), feats], axis=1)
    full = full.merge(ctx, how="left", left_on=a.col_sample, right_on="sample_id",
                      suffixes=("", "_sample"))

    # sanity: z_ref of the TB must equal the golden z of that sample
    zr = meta.set_index("sample_id")["z_ref"].str.lower()
    tb_ref = full[a.col_ref].str.strip().str.lower()
    mism = (tb_ref != full[a.col_sample].map(zr)).sum()

    # 3) operand faults: predict z_fault with the golden FMA (no simulation needed for these)
    def predict(r):
        if r[a.col_target] not in ("x", "w", "y"):
            return None
        v = {"x": int(r.x_hex, 16), "w": int(r.w_hex, 16), "y": int(r.y_hex, 16)}
        v[r[a.col_target]] ^= 1 << int(r[a.col_bit])
        f = lambda b: np.uint16(b).view(np.float16)
        z = bittrue_fma(f(v["x"]), f(v["w"]), f(v["y"]))
        return f"{int(np.float16(z).view(np.uint16)):04x}"
    pred = full.apply(predict, axis=1)
    full["z_fault_model"] = pred
    full["model_ok"] = np.where(pred.isna(), None, pred == full[a.col_fault].str.strip().str.lower())

    if a.out:
        full.to_csv(a.out, index=False)
    if verbose:
        n_op = pred.notna().sum()
        n_bad = (full["model_ok"] == False).sum()  # noqa: E712
        print(f"{len(full)} injections, {len(full.columns)} columns" + (f" -> {a.out}" if a.out else ""))
        print(f"z_ref vs samples_meta mismatches: {mism}  {'(ok)' if mism == 0 else '<- results and samples do not match!'}")
        print(f"operand faults checked against golden FMA: {n_op}, disagreeing: {n_bad}")
        print(f"Out_changed rate overall: {full['output_changed'].mean():.1%}")
    return full


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="fi_results.csv")
    ap.add_argument("--meta", default="samples_meta.csv")
    ap.add_argument("--out", default="fi_results_full.csv")
    ap.add_argument("--col_sample", default="sample_id")
    ap.add_argument("--col_target", default="operand", help="injected operand / register name")
    ap.add_argument("--col_bit", default="bit_idx")
    ap.add_argument("--col_ref", default="z_ref")
    ap.add_argument("--col_fault", default="z_fault")
    a = ap.parse_args()
    try:
        postprocess(**vars(a))
    except ValueError as e:
        sys.exit(str(e))

if __name__ == "__main__":
    main()
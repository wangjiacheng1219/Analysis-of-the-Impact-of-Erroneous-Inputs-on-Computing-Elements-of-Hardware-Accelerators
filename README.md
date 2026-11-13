# Fault injection on the RedMulE Computing Element – preliminary report

This folder contains the first version of a fault-injection flow for one **Computing
Element (CE)** of RedMulE, the FP16 matrix-multiplication engine of the PULP cluster.
In a GEMM each CE performs one fused multiply-add per cycle,

    z = round_FP16(x · w + y),

and the goal of this first stage is to measure how single-bit faults on the CE inputs
x, w and y propagate to the output z, and *why* some of them are masked.

## Folder structure

```
src/
  tb_my_ce.sv                  QuestaSim testbench: injects the faults into one redmule_ce
fault_analysis/
  samplers.py                  how the input values x, w, y are chosen
  gemm_fi.py                   generates the test inputs and the bit-true FP16 reference
  fi_postprocess.py            turns the raw testbench output into an analysis table
  RedMulE_Fault_Analysis.ipynb notebook with the analysis and the observations
data/
  fi_results_preliminary_4scenarios.csv   first campaign: 4 hand-picked scenarios
  fi_results.csv                          second campaign: 1000 random samples
  samples_meta.csv                        inputs and reference values of the second campaign
requirements.txt               Python packages used for the analysis
```

## Flow

```
samplers.py ─┐
             ├─> gemm_fi.py ──> samples.txt + samples_meta.csv
                                     │
                                     v
                     tb_my_ce.sv (QuestaSim, RTL of the CE)
                                     │
                                     v
                              fi_results.csv  (raw: z_ref, z_fault, status, ...)
                                     │
                                     v
            fi_postprocess.py ──> analysis table ──> RedMulE_Fault_Analysis.ipynb
```

### `samplers.py`
Defines how X, W and Y are drawn. The only sampler used so far, `golden`, is identical
to the original RedMulE golden model (`golden-model/FP16/scripts/gemm.py`):
`torch.rand`, i.e. uniform values in [0, 1), rounded to FP16. New input distributions
(e.g. real TinyML weights and activations) can be added as further samplers without
changing the rest of the flow.

### `gemm_fi.py`
Generates the inputs and the expected outputs. It keeps the reference model of the
golden model unchanged (FMA computed exactly in float64, rounded once to FP16, same
accumulation order) and writes:
- `samples.txt` – one test per line, `xxxx wwww yyyy zzzz` (hex), read by the testbench;
- `samples_meta.csv` – the same values in decimal plus data features of each FMA
  (exponents, exponent difference, effective subtraction, exactness of the result).

With the same seed, its matrix outputs are byte-identical to the original `gemm.py`.

### `tb_my_ce.sv`
Instantiates one `redmule_ce` in GEMM mode (FP16, FMADD, round-to-nearest-even). For
every sample it runs the fault-free operation and then flips each of the 48 input bits
(x, w, y × 16 bits) one at a time, recording the output `z_fault` and the FPU status flags.

### `fi_postprocess.py`
All derived metrics are computed here, in Python, rather than in the testbench, so that
they use the same FP16 arithmetic as the reference model and can be changed without
re-running the simulation. It adds: output XOR and Hamming distance, sign/exponent/
fraction changes, absolute and relative error, ulp distance, the sample context, and two
consistency checks (see below). It can be used from the notebook:
`postprocess("../data/fi_results.csv", "../data/samples_meta.csv")`.

## Experiments

| Campaign | File | Inputs | Injections |
|---|---|---|---|
| Preliminary | `fi_results_preliminary_4scenarios.csv` | 4 scenarios (Normal 2·3+1, Negative, Zero, Cancellation) | 4 × 48 = 192 |
| Golden inputs | `fi_results.csv` | 1000 independent (x, w, y), U[0,1) as in the golden model | 1000 × 48 = 48 000 |

**Validation.** For faults on the operands, the faulty output can be predicted exactly by
re-running the golden FMA with the flipped input. All 48 000 RTL results agree with this
prediction (0 mismatches), and the reference outputs recorded by the testbench match
`samples_meta.csv` for every sample. Testbench, RTL and reference model are therefore
consistent.

## Preliminary observations

1. **Zero-operand masking.** If x = 0, a flip in w does not change z (x·w stays 0), unless
   the flip turns w into ∞ or NaN. In real CNNs about half of the activations are zero after
   ReLU, so this effect is frequent in practice.
2. **Rounding masking.** A flip is masked when the change Δ it causes in the exact result is
   below half an ulp of z. For mantissa bit k of y this gives `k < e_z − e_y − 1`
   (e = binary exponent); for x and w, Δ is additionally scaled by the other factor.
   The rule predicts exactly the masked bits of the preliminary scenarios (e.g. bits 0–1 of
   y for 2·3+1 = 7, bits 0–11 of x when x = 0 and z = 1).
3. **Few faults are masked with the golden inputs.** Only 3 856 of the 48 000 injections
   (≈ 8 %) leave z unchanged; about 90 % of them are in mantissa bits 0–3. With U[0,1) inputs
   the product and the result have similar magnitude, so almost every input bit matters.
   The few masked higher bits occur when x·w is much smaller than y.
4. **Exponent MSB flips are catastrophic.** For any |v| < 2 the exponent MSB (bit 14) is 0;
   flipping it multiplies the operand by 2^16 (e.g. z = 0.707 becomes 19 648).
5. **Status flags.** The FMA status flags (NV, DZ, OF, UF, NX) are propagated up to the
   RedMulE scheduler but never read, so a fault that changes only the flags is masked at
   system level. They are recorded only as a diagnostic (e.g. NX shows that the fault
   reached the rounding stage).

## Limitations of this first stage

- Inputs follow the golden model (all positive, no zeros), so effective subtraction,
  cancellation and zero masking are almost never exercised in the second campaign.
- Only the CE **inputs** are injected; internal FMA registers are not yet included.
- Single-bit transient flips, RTL level, one isolated CE (no propagation along the array).

## Next steps

1. Realistic TinyML inputs (e.g. MLPerf Tiny ResNet-8 weights and activations, real partial
   sums) through a new sampler.
2. Output classification by severity (masked / 1 ulp / moderate / large / Inf-NaN) instead of a
   single "changed / unchanged".
3. Injection into the internal FMA pipeline registers (aligned 37-bit sum, exponents, sticky,
   special-case flags) and comparison with the input faults.
4. Longer term: data-dependent ranking of critical bits and low-cost selective protection.

**Open questions:** RTL or gate-level injection? Bit-flip only, or also stuck-at / multi-bit?
Is error in ulps sufficient, or is network-level accuracy needed?

## Using the files

The simulation results are already included in `data/`, so the analysis can be reviewed
without running the RTL.

- **Analysis:** open `fault_analysis/RedMulE_Fault_Analysis.ipynb` (environment below).
- **Inputs:** `python3 fault_analysis/gemm_fi.py --seed 1 --ops_only 1000` regenerates the
  samples of the second campaign.
- **Testbench:** `src/tb_my_ce.sv` is my testbench for a single `redmule_ce`. It needs the
  RedMulE RTL and its simulation setup; for compiling and running it, please refer to the
  [RedMulE repository](https://github.com/pulp-platform/redmule) and its documentation.

## Environment

The analysis was run with **Python 3.12.9** in a virtual environment on the university
Linux server. Main packages:

| Package | Version | Used for |
|---|---|---|
| numpy | 2.5.4 | FP16 arithmetic and bit manipulation |
| pandas | 3.1.1 | result tables |
| torch | 2.15.0 | `golden` sampler (`torch.rand`, as in the RedMulE golden model) |
| matplotlib | 3.11.2 | plots |
| seaborn | 0.13.2 | plots |
| jupyterlab / ipykernel | 4.6.5 / 7.4.0 | notebook |

To recreate it:

```bash
python3.12 -m venv fi-env
source fi-env/bin/activate
pip install -r requirements.txt
```

`torch` is only needed to regenerate the inputs; the CPU build is sufficient.

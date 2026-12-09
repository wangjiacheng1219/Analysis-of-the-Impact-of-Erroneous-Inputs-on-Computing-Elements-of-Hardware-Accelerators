# Analysis of the Impact of Erroneous Inputs on Computing Elements of Hardware Accelerators

Fault-injection study of one **Computing Element (CE)** of
[RedMulE](https://github.com/pulp-platform/redmule), the FP16 matrix-multiplication engine of
the PULP cluster. In a GEMM each CE performs one fused multiply-add per cycle,

    z = round_FP16(x · w + y),

and this project measures how a **single-bit upset in the FMA input pipeline register**
(the 48 bits holding x, w and y) propagates to the output z, and why some faults are masked.

Course project for *93323 – Lab of Reliable Intelligent Systems M* (University of Bologna,
A.Y. 2026/2027). The final report is in [`report/RedMulE_FI_Report.pdf`](report/RedMulE_FI_Report.pdf).

## Acknowledgements

I would like to thank **Prof. Cecilia Metra** and **Prof. Martin Eugenio Omaña**, instructors of
*Lab of Reliable Intelligent Systems M*, for the opportunity to work on this project and for their
guidance throughout it. Their course on fault models and on the reliability of hardware for AI gave
me the foundations to study how a single fault inside an accelerator affects its computation.

## Main results

| Method | Inputs | Injections | Result changed | Status only | Unchanged |
|---|---|---|---|---|---|
| 1 – basic | 4 hand-picked scenarios (Normal, Negative, Zero, Cancellation) | 4 × 48 = 192 | 159 (82.8 %) | 16 | 17 |
| 2 – golden distribution | 1000 triplets, x, w, y ~ U[0, 1) as in the RedMulE golden model, `--seed 42` | 1000 × 48 = 48 000 | 44 263 (92.2 %) | 10 | 3 727 |

- **Zero-operand masking:** with x = 0 every flip of w is masked, and flips of bits 0–11 of x
  are absorbed by rounding (Status Only).
- **Rounding masking:** a flip is masked when the change Δ of the exact result stays inside
  the rounding interval of z_ref (|Δ| < ½ ULP inside a binade). Bit 0 of x and w is masked in
  about 67 % of the golden-distribution injections; the rate drops quickly for higher bits.
- **Exponent faults are severe:** flipping bit 14 of y (y ≈ 1) gives errors of about
  6.5 × 10⁴ (> 16 000 ULPs); one flip of bit 14 of x = 1.0 produces +Inf.
- **Validation:** the RTL agrees bit by bit with the Python golden FMA on all 1000 references
  and all 48 000 faulty results (0 mismatches).

## Repository structure

```
src/tb_my_ce.sv                    QuestaSim testbench: one redmule_ce, 48 single-bit flips per input
setup_redmule.sh                   loads QuestaSim 2024.3, Bender, GCC, Python and the fi-env venv
fault_analysis/
  samplers.py                      input distributions ("golden" = torch.rand, as in gemm.py)
  gemm_fi.py                       input generator + bit-true FP16 reference (extension of gemm.py)
  fi_postprocess.py                metrics (XOR, Hamming, abs/scaled error, ULP distance) + checks
  RedMulE_Fault_Analysis.ipynb     analysis, figures and tables of the report
data/
  fi_results_preliminary_4scenarios.csv   method 1 (192 injections)
  samples.txt, samples_meta.csv           method 2 inputs and fault-free references (--seed 42)
  fi_results.csv                          method 2 testbench output (48 000 injections)
report/RedMulE_FI_Report.pdf       final report
requirements.txt                   Python packages
```

## Flow

```
samplers.py ─> gemm_fi.py ─> samples.txt + samples_meta.csv
                                   │
                                   v
                tb_my_ce.sv (QuestaSim, RTL of one CE): fault-free run + 48 injections
                                   │
                                   v
                       fi_results.csv (z_ref, z_fault, status flags)
                                   │
                                   v
        fi_postprocess.py ─> RedMulE_Fault_Analysis.ipynb (figures, tables)
```

## Reviewing the results

The simulation results are already in `data/`, so the analysis can be reviewed without the RTL:
open `fault_analysis/RedMulE_Fault_Analysis.ipynb` with `fault_analysis/` as working directory
and run all cells. Only numpy, pandas, matplotlib and seaborn are needed; `torch` is imported
only when new inputs are generated.

## Reproducing the experiments

The full procedure is in the Appendix of the report. In short:

1. **RedMulE sources.** Clone the official repository at the commit used in this work (the RTL is
   unchanged with respect to it) and generate the Bender compile script:
   ```bash
   git clone https://github.com/pulp-platform/redmule.git ~/reliable_lab/redmule
   cd ~/reliable_lab/redmule
   git checkout 5a07d64df152c7f432fbd24e2971c2aa5f12b685
   make hw-script target=vsim Bender=bender      # writes target/sim/vsim/compile.vsim.tcl
   ```
2. **Place the files of this repository** in the RedMulE tree:

   | This repository | RedMulE tree |
   |---|---|
   | `setup_redmule.sh` | `redmule/setup_redmule.sh` |
   | `src/tb_my_ce.sv` | `redmule/target/sim/src/tb_my_ce.sv` |
   | `fault_analysis/` | `redmule/target/sim/vsim/fault_analysis/` |

3. **Run** (from `target/sim/vsim`, in bash):
   ```bash
   source ../../../setup_redmule.sh                                   # tools + fi-env
   vsim -c -do "source compile.vsim.tcl; quit"                        # RTL + dependencies
   vlog -incr -sv +acc -work work ../src/tb_my_ce.sv                  # testbench
   python3 fault_analysis/gemm_fi.py --sampler golden --ops_only 1000 --seed 42
   vsim -c tb_my_ce -voptargs=+acc -do "run -all; quit -f"            # writes fi_results.csv
   ```
   The notebook reads `../data/` relative to `fault_analysis/` (in this repository: `data/`). In
   the RedMulE tree, copy `samples_meta.csv`, `fi_results.csv` and
   `fi_results_preliminary_4scenarios.csv` to `target/sim/vsim/data/`, then run the notebook.
   QuestaSim 2024.3 with a valid licence is required.

## Environment

Python 3.12.9 in a virtual environment (`fi-env`) on the university Linux server:

```bash
python3.12 -m venv ~/reliable_lab/fi-env
source ~/reliable_lab/fi-env/bin/activate
pip install -r requirements.txt
```

`setup_redmule.sh` activates the venv at `~/reliable_lab/fi-env` (change `FI_ENV` at its top for
another location). The `module load` names in the script are those of the course server.

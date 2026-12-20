# Sparse Horizontal Closed-Orbit Correction in Xsuite: Bounded MICADO vs. MILP

> **Independent Simulation Study Notice**  
> This repository contains an independent numerical simulation study built on the publicly available HL-LHC v1.5 lattice distributed with the open-source [Xsuite / Xtrack](https://github.com/xsuite/xtrack) library. It is **not** an official CERN project, is **not** affiliated with or endorsed by CERN, and involves **no** physical accelerator measurements or real-machine validation.

---

## Research Question

**Under the same five-corrector limit ($K \le 5$) and identical symmetric kick-strength bounds, how much can simulated horizontal closed-orbit residual error be reduced by spending additional computation time on mathematical optimization compared with greedy subset selection?**

Specifically, given the linearized horizontal orbit response matrix $R_x \in \mathbb{R}^{m \times n}$ and a perturbed horizontal beam-position monitor (BPM) closed orbit $x_0 \in \mathbb{R}^m$ induced by random quadrupole misalignments, both approaches optimize the same constrained sparse least-squares objective:

$$\min_{\theta \in \mathbb{R}^n} \; \|R_x \theta + x_0\|_2^2 \quad \text{subject to} \quad \|\theta\|_0 \le 5, \qquad -u_{\max} \le \theta_j \le u_{\max} \;\;\forall j \in \{1, \dots, n\},$$

and every resulting corrector kick vector $\theta$ is independently re-injected into the full nonlinear lattice in Xsuite (`xtrack`) and evaluated via 6D (`line.twiss(only_orbit=True)`) and 4D (`line.twiss4d()`) closed-orbit tracking.

---

## Methods Compared

1. **Bounded MICADO (`xtrack` baseline):**
   - Calls Xtrack's upstream greedy forward-selection routine (`xtrack.trajectory_correction._get_correction` with `n_micado=5` and `corrector_limits=(-u_max, +u_max)`), which greedily adds one corrector per iteration while solving box-bounded linear least squares (`scipy.optimize.lsq_linear`).

2. **Pure-Binary Benders / Fenchel Outer-Approximation MILP (`gurobipy`):**
   - Eliminates the continuous kick variables $\theta$ via convex Fenchel duality on the box-bounded partial-minimization value function $c(z) = \min_{|\theta_j| \le u_{\max} z_j} \|R_x \theta + x_0\|_2^2$ over binary corrector indicators $z \in \{0, 1\}^n$ ($\sum_j z_j \le 5$).
   - Generates globally valid linear Benders/Fenchel cuts at root initialization (from $z = 0$, an $L_1$-box continuous relaxation solved with FISTA, high-correlation singletons, and rounded relaxation supports) and dynamically inside Gurobi `MIPSOL` lazy-constraint callbacks.
   - Supports both **cold-start** execution (no input from MICADO) and **MICADO warm-start** initialization.
   - For reduced subproblems (`src/verify_small_case.py`), a direct Gram-matrix MIQP formulation (`solve_gurobi_direct_gram_miqp`) and exhaustive subset enumeration ($\binom{n_{\text{sub}}}{5}$) are also provided to cross-verify exactness.

### Scope Boundaries

- **Time-limited incumbents on the full ring:** On the full 281-corrector horizontal problem under finite solver time budgets, the MILP solver acts as a time-limited search returning **feasible incumbents** alongside dual lower bounds—not proven full-ring global optima.
- **No equal-time superiority claim:** Mathematical programming search trades substantially more computation time than greedy MICADO for candidate refinements under tight kick bounds.
- **No benchmark numbers from the original restricted-license runs:** Because the specific Gurobi license tier used during initial local exploration was not verified for public benchmark publication, **no empirical comparison percentages, solver timing tables, or raw output files from those runs are included in this repository**. Users with an appropriate Gurobi license can run the full pipeline locally to generate their own results.

---

## Pinned Dependencies and Public HL-LHC Lattice Source

### Software Versions (`requirements.txt`)

| Package | Pinned Version | Role |
|---|---|---|
| `xtrack` | `0.112.0` | Closed-orbit tracking, response matrix extraction, bounded MICADO |
| `xpart` | `0.23.18` | Reference particle definitions for Xtrack |
| `xobjects` | `0.8.0` | CPU execution context and C kernel compilation |
| `xdeps` | `0.11.2` | Knob/expression dependency management in Xtrack |
| `numpy` | `2.5.5` | Array operations and SVD/eigenvalue routines |
| `scipy` | `1.18.1` | Bounded linear least squares (`lsq_linear`) and paired statistics |
| `pandas` | `3.1.2` | Data handling dependency |
| `gurobipy` | `14.0.0` | Python interface to Gurobi Optimizer (requires valid license) |

*(Note: `xtrack` is pinned to `0.112.0` for cross-platform compatibility, including Windows systems using MSVC Build Tools where `xtrack>=0.113.0` introduces `madng-tpsa` build incompatibilities.)*

### Public HL-LHC Model Source

No third-party lattice files are committed to this repository. Instead, `scripts/fetch_hllhc_lattice.py` downloads and verifies the exact public HL-LHC v1.5 thick lattice from upstream `xsuite/xtrack`:

- **Upstream repository:** https://github.com/xsuite/xtrack (Apache License 2.0, Copyright CERN)
- **Pinned tag:** `v0.112.0`
- **Upstream path:** `test_data/hllhc15_thick/lhc_thick_with_knobs.json`
- **Raw URL:** `https://raw.githubusercontent.com/xsuite/xtrack/v0.112.0/test_data/hllhc15_thick/lhc_thick_with_knobs.json`
- **SHA-256:** `448f73b8cd43be412760157225e08f91a536b1afa38fb18e3a315f8d7d05d674`

### Gurobi License Requirement

Executing Gurobi-based solvers (`src/verify_small_case.py`, `src/run_paired_benchmark.py`, `solve_gurobi_benders_exact`, `solve_gurobi_direct_gram_miqp`) requires a **valid Gurobi Optimizer license** (e.g., an Academic Named-User, Academic WLS, or Commercial license) configured on your machine in compliance with Gurobi's End-User License Agreement. Note that restricted size-limited evaluation licenses bundled with `pip install gurobipy` enforce strict variable/constraint caps (such as 200 variables for quadratic models and 2,000 variables/constraints for linear/integer models) and usage terms.

---

## Repository Structure

```text
.
├── LICENSE                        # MIT License for original code in this repository
├── NOTICE                         # Upstream attribution (Xsuite/Xtrack Apache-2.0, Gurobi note)
├── README.md                      # Study overview, methodology, and execution guide
├── requirements.txt               # Pinned Python dependencies
├── scripts/
│   └── fetch_hllhc_lattice.py     # Downloads & SHA-256-verifies HL-LHC v1.5 lattice (v0.112.0)
├── src/
│   ├── __init__.py
│   ├── xsuite_win_compat.py       # Runtime helper for Xtrack C11 CPU kernel compilation on Windows
│   ├── xsuite_replay.py           # Horizontal HL-LHC setup & independent 6D/4D closed-orbit replay
│   ├── solvers.py                 # Bounded LSQ, Fenchel dual cuts, FISTA relaxation, MICADO & Gurobi solvers
│   ├── inspect_lhc_setup.py       # Inspects HL-LHC horizontal BPMs/correctors & response matrix SVD
│   ├── verify_small_case.py       # Cross-checks Benders MILP & Direct MIQP vs exhaustive enumeration (n=14, K=5)
│   ├── run_paired_benchmark.py    # Restartable paired simulation runner across seeds and kick bounds
│   └── analyze_results.py         # Aggregates locally generated run JSON files into summary JSON/CSV
└── tests/
    └── test_core.py               # Functional & mathematical unit tests (run without lattice data or Gurobi)
```

---

## Installation and Usage

### 1. Environment Setup

Requires Python 3.10+ (tested on Python 3.13, 64-bit) and a C11 compiler (`gcc`/`clang` on Linux/macOS, or MSVC C++ Build Tools on Windows with `vcvars64.bat` initialized in the shell) so `xobjects`/`xtrack` can compile its CPU tracking kernels.

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Run Functional Unit Tests (No Lattice Data or Gurobi License Required)

The core mathematical routines (linear residual evaluation, bounded subproblem least squares, global validity and tightness of Fenchel dual cuts, FISTA continuous $L_1$-box relaxation, CLI entry-point argument parsing, and missing-data error handling) can be tested immediately:

```bash
python -m unittest discover -s tests -v
```

*(If `xtrack` is installed in the active environment, `test_core.py` also exercises `solve_bounded_micado` on a synthetic response matrix; steps requiring the external HL-LHC lattice JSON or a Gurobi license are listed below.)*

### 3. Download the Pinned Public HL-LHC Lattice

```bash
python scripts/fetch_hllhc_lattice.py
```

This downloads `data/hllhc15_thick/lhc_thick_with_knobs.json` from `xsuite/xtrack@v0.112.0` and verifies its SHA-256 digest.

### 4. Inspect Lattice and Response Matrix (Requires Lattice + C11 Compiler; No Gurobi Required)

```bash
python src/inspect_lhc_setup.py
```

### 5. Run Small-Case Exactness Verification (Requires Lattice + C11 Compiler + Gurobi License)

```bash
python src/verify_small_case.py --seed 1 --n-sub 14 --k-max 5 --bound-urad 2.0
```

Writes local verification output to `outputs/small_case_verification.json`.

### 6. Run Paired Full-Ring Simulation Cases and Aggregate Locally (Requires Lattice + C11 Compiler + Gurobi License)

```bash
python src/run_paired_benchmark.py --split fixed --seeds 1 2 3 --bounds 2.0 --k-max 5 --time-limit 12.0
python src/analyze_results.py
```

Writes local per-case records under `outputs/cases/` and local summary files under `outputs/` (ignored by Git via `.gitignore`).

---

## License and Attribution

- Original source code in this repository is licensed under the [MIT License](LICENSE).
- Upstream `xsuite/xtrack` software and the public HL-LHC v1.5 lattice model fetched at runtime are developed by CERN and contributors under the Apache License 2.0 (see [NOTICE](NOTICE)).

## Follow-up benchmark

The [Gurobi 13 academic-license follow-up](benchmarks/hllhc-horizontal/README.md) reports a separate, preregistered comparison with an equal-budget local-search baseline. It includes the recorded data and a solver-free reanalysis script.

# Sparse horizontal orbit correction in an HL-LHC simulation

**Berke Tekergül**

**Technical note · Independent Xsuite study**

This study asks whether a mixed-integer solver improves on a bounded local search when both have the same time to choose correctors. It uses a public HL-LHC test lattice. The work is independent of CERN and has no validation on an operating accelerator.

## Design

Ten new error seeds (7001–7010) define the validation sample. Each seed sets horizontal and vertical quadrupole offsets with a standard deviation of 10 µm. The same 281 horizontal correctors and 567 beam position monitors (BPMs) are available to every method. At most five correctors may be active. The kick limit is either 2 or 3 µrad in magnitude.

The linear model minimizes the sum of squared horizontal residuals, $\lVert x_0+R\theta\rVert_2^2$. The exploratory peak MILP instead minimizes their maximum absolute value. For each returned kick vector, Xsuite recomputed the six-dimensional closed orbit. The reported RMS and peak are the root mean square and maximum absolute **horizontal displacement at the BPMs**. A bound on the linear objective provides no certificate for either replay metric.

The 240 validation rows are repeated measurements. Each seed and kick limit contributes one bounded MICADO reference, five methods at each of 12 and 60 seconds, and one peak MILP at 60 seconds. The five methods comprise iterated local search (ILS), direct mixed-integer quadratic programming (MIQP) with and without a MICADO start, and two corresponding Benders variants. ILS uses bounded least-squares refits and makes no Gurobi optimization calls. Cold Benders starts from a rounded continuous relaxation. [Protocol and implementation details](PROTOCOL.md) describe the development sample, timing and stopping rule.

## Findings

At 2 µrad and 60 s, warm MIQP and ILS selected the same correctors for eight of ten seeds. On seeds 7005 and 7006, MIQP reduced RMS but increased peak. The paired tests did not establish superiority over ILS. With only two differences outside the tie band, these data also cannot establish equivalence.

Warm MIQP reduced both metrics relative to MICADO on every seed. ILS did so as well, a descriptive comparison. MICADO used a median 3.43 s, so its comparison with the 60 s searches measures the benefit of additional search as well as differences in method.

### Primary setting, 2 µrad and 60 s

Entries are medians over the same ten seeds. Decision time includes problem preparation and any fresh MICADO start. “With checks” adds the initial orbit measurement and independent 6D and 4D checks, excluding shared lattice setup. Verified counts refer to the respective linear model at a relative gap of at most 0.0001. Percent changes below are medians of within-seed changes. Negative values favor the candidate. Differences within 0.01 µm count as ties. Intervals are percentile bootstrap intervals. Holm adjustment covers six tests.

<!-- tables:start -->
| Method | RMS (µm) | Peak (µm) | Decision (s) | With checks (s) | Verified / 10 |
|:--|--:|--:|--:|--:|--:|
| MICADO | 128.16 | 527.55 | 3.43 | 5.01 | — |
| ILS | 84.79 | 369.69 | 60.00 | 61.81 | — |
| MIQP warm | 84.79 | 372.26 | 60.01 | 61.61 | 3 |
| Benders warm | 85.32 | 352.43 | 60.01 | 61.45 | 1 |
| MIQP cold | 84.79 | 372.26 | 60.02 | 61.72 | 2 |
| Benders cold | 87.20 | 376.54 | 60.01 | 61.29 | 1 |
| Peak MILP | 110.00 | 336.73 | 60.01 | 61.58 | 2 |

### Prespecified paired contrasts

| Candidate vs reference | Metric | Lower / tied / higher | Median change (%) | 95% interval (%) | Holm p |
|:--|:--|--:|--:|--:|--:|
| MIQP warm vs ILS | RMS | 2 / 8 / 0 | 0.00 | [-0.10, 0.00] | 1 |
| MIQP warm vs ILS | PEAK | 0 / 8 / 2 | 0.00 | [0.00, 0.41] | 1 |
| MIQP warm vs MICADO | RMS | 10 / 0 / 0 | -21.90 | [-56.19, -13.20] | 0.011719 |
| MIQP warm vs MICADO | PEAK | 10 / 0 / 0 | -23.77 | [-48.12, -6.75] | 0.011719 |
| Benders warm vs MIQP warm | RMS | 0 / 4 / 6 | 0.04 | [0.00, 3.89] | 0.125 |
| Benders warm vs MIQP warm | PEAK | 3 / 4 / 3 | 0.00 | [-0.74, 0.67] | 1 |

### Matched budgets at 2 µrad

These descriptive medians use the intersection of valid seeds within each method. The two nine-seed groups differ. Changes are paired, with 12 s as the reference.

| Method | Metric | Pairs | Omitted seed | 12 s (µm) | 60 s (µm) | Median change (%) |
|:--|:--|--:|--:|--:|--:|--:|
| ILS | RMS | 10 | — | 84.79 | 84.79 | 0.00 |
| ILS | PEAK | 10 | — | 369.69 | 369.69 | 0.00 |
| MIQP warm | RMS | 9 | 7009 | 84.95 | 84.95 | 0.00 |
| MIQP warm | PEAK | 9 | 7009 | 358.69 | 358.69 | 0.00 |
| Benders warm | RMS | 9 | 7001 | 86.86 | 85.16 | -0.70 |
| Benders warm | PEAK | 9 | 7001 | 348.45 | 353.41 | 0.01 |
<!-- tables:end -->

### Completion and scope

Of 180 planned validation runs using Gurobi 13.0.3, two exhausted the 12 s budget during preparation at 2 µrad. Warm Benders took 18.42 s on seed 7001 and warm MIQP took 13.25 s on seed 7009. Neither reached the optimizer. The remaining 178 runs yielded 167 time-limited feasible incumbents and 11 verified results across three seeds. All ten primary pairs were available for each contrast. The two failures precluded the planned extension to seeds 7011–7040.

The main uncertainties are the small sample, repeated use of one lattice and variation in available CPU time. A forward-selection baseline that solves the box-constrained refit for **every candidate addition at every step** was not run. That comparison could help distinguish the effect of bounded selection from subsequent local search. These results support a benchmark on this simulation and leave algorithmic novelty and external validity open.

## Reanalyse the records

From this directory, in an environment with Python 3.13 and NumPy installed, run

```sh
python -B -I reproduce.py
```

The default command reads only local files. It checks the design, support and kick limits, reconstructs residuals and orbit metrics, checks the recorded repeat measurements, and verifies the tables and the numerical section of this note. Use `python -B -I reproduce.py --write` to regenerate them. The tested dependency is pinned in [requirements.txt](requirements.txt). No Gurobi installation or Xsuite model is needed for reanalysis.

This directory contains an analysis of saved measurements. It does not include the original Windows worker scripts, a simulator or a solver runner. Running the command does not generate new orbits or reproduce the wall-clock search. See the [data dictionary](DATA.md), [full cell summaries](tables/cells.csv), [matched budgets](tables/budgets.csv), [paired tests](tables/primary.csv) and [diagnostics](tables/diagnostics.json).

**Method provenance.** The validation records come from an instrumented experimental variant of the project code described in the protocol. Running the repository’s original benchmark entry point alone will not reproduce this experiment.


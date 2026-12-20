# Study protocol and implementation record

## Provenance

This English account was prepared after analysis from the locally frozen Turkish protocol. The original file was recorded at 2026-12-20 21:31:53 UTC (21 December locally), before the first new simulation check at 21:33:49 UTC. Its SHA-256 was captured in the initial check record.

```text
69fcc050d9abbe11216332c5c9a0b9d9cfda7542b9b6547c23d99b5657edc9b0
```

The timestamps are local records without an independent registration service. The original protocol remains with the study archive. The design drew on earlier pilot observations and eight known small-case local-search results. Those were development information. The new runs used a separate working directory and the fixed plan below. Prior pilot scores are excluded.

## Decisions fixed before the validation runs

**Problem.** Use the horizontal response computed from the reference 4D optics. Set horizontal and vertical quadrupole offsets with independent Gaussian draws of standard deviation 10 µm. Hold the ordered BPMs, candidate list, response matrix and measured starting orbit constant across methods for a seed. Use all 281 columns, cardinality at most five and symmetric kick bounds. The linear least-squares objective is the sum of squared residuals in mm². The secondary peak MILP works in mm.

**Timing.** Each arm starts with the common response and measured orbit. Its wall clock covers preparation of the optimization problem, construction of a fresh warm start when applicable, optimization and extraction of the kicks. Set the optimizer's time limit to the remaining budget immediately before the call. If preparation consumes the budget, record a failure. This replaces the earlier fixed build allowance. The limit is a target. A preparation step can finish late, and optimizers can return after their time limit. Record overruns. Run methods serially in shuffled order within a seed, with up to five seeds in parallel. Restrict each solver and numerical library to one thread for the timed comparisons. Time the shared setup and subsequent checks separately. MICADO is an untimed reference in the sense that it has no imposed deadline. Its actual elapsed time is measured.

**Validity.** Require finite results, at most five nonzero kicks and a maximum magnitude no greater than the bound times (1 + 10⁻⁹). For optimizer runs, require at least one incumbent and status OPTIMAL or TIME_LIMIT. Check raw linking, integrality and cleanup residuals and the relative discrepancy between reported and independently evaluated objectives to 10⁻⁵. Require OPTIMAL and both reported and independently recomputed relative gaps at most 10⁻⁴ for a certificate on the linear model. Never substitute a start vector for a missing solution. Preserve failures. Stop confirmatory inference if a primary pair is missing.

**Measurement.** Clear correction knobs, apply the unpolished returned vector and check the injected kicks. Evaluate the 6D closed orbit at the named BPMs. Use horizontal RMS and maximum absolute horizontal displacement as co-primary outcomes. Record the 4D check separately. A support refit is secondary. Never replace the primary vector by the refit in the comparison.

### Stages

1. **P1, implementation checks.** For seeds 1 and 2, both bounds and evenly spaced sets of 14 and 22 candidates, enumerate all five-element supports. Smaller supports are covered by allowing zero coefficients. Compare the best bounded least-squares objective against both MIQP formulations and Benders at 120 s, requiring optimal status, relative error and relative gap within 10⁻⁶. Check ILS at 5 s descriptively. Separately compare two least-squares routines on 1,000 random supports per seed and bound, then check consistency of the full-size Gram objective on seed 1 at 2 µrad and 30 s. Require the maximum absolute relative subset discrepancy at most 10⁻⁶ and full-size objective discrepancy at most 10⁻⁵. Stop on failure.
2. **P2, development.** Seeds 1–5, 2 µrad, 12 and 60 s. Run MICADO, ILS, both Benders starts and both starts for each MIQP form. Include the warm peak MILP only at 60 s. Choose the MIQP formulation with the lower median linear objective across the five valid warm 60 s runs. A form missing any run is ineligible. A tie selects Gram. Exclude all 80 rows from validation. A separate smoke test of the original entry point used seeds 1 and 2, four threads and a solver-only limit of 12 s. Its outputs are excluded.
3. **P3, validation.** Seeds 7001–7010, both bounds and budgets, with the same arms and only the chosen MIQP form. MICADO is evaluated once per seed and bound and shared across time budgets.
4. **P4, conditional extension.** Add seeds 7011–7040 at 2 µrad and 60 s only if all P3 records are valid and the largest overrun is at most 5 s. Otherwise stop after P3. Neither the direction nor size of an effect determines expansion. Only incomplete records may be resumed after interruption.

### Inference

Use paired observations at 2 µrad and 60 s across P3 and any eligible P4 seeds. The three contrasts are warm MIQP against ILS, warm MIQP against MICADO and warm Benders against warm MIQP. Evaluate each on 6D RMS and peak. For each seed compute 100 × (candidate − reference) / reference. Report the median and a percentile 95% interval from 10,000 paired resamples, restarting the NumPy generator at seed 12345 for each contrast.

For a two-sided Wilcoxon signed-rank test, set absolute micrometre differences up to 0.01 µm to zero and discard zeros. Use the same band for win, tie and loss counts. If all pairs tie, assign p = 1. The median and bootstrap use the raw percentage changes. Apply Holm adjustment to the six tests. Call a difference supported only if the adjusted p is below 0.05 and the interval excludes zero. Other contrasts and all comparisons across budgets are descriptive.

## Execution details and later checks

The source model is [Xtrack v0.112.0, HL-LHC thick lattice](https://github.com/xsuite/xtrack/blob/v0.112.0/test_data/hllhc15_thick/lhc_thick_with_knobs.json). Its original JSON is excluded. The processed response and orbit arrays were computed locally. The input file had SHA-256

```text
448f73b8cd43be412760157225e08f91a536b1afa38fb18e3a315f8d7d05d674
```

The recorded environment used Windows 11, Python 3.13.12, NumPy 2.5.5, SciPy 1.18.1, Xtrack 0.112.0, Xpart 0.23.18, Xobjects 0.8.0, Xdeps 0.11.2 and Gurobi 13.0.3. A NumPy RandomState seeded per scenario drew offsets for 848 quadrupoles in lattice order, first x then y. The order of attempts was shuffled with Python Random seeded by 18012026 plus the scenario seed. Solver seed was zero.

- MICADO used Xtrack's bounded correction routine. ILS started from MICADO, refitted each tested support by bounded least squares and accepted the first improving single exchange in gradient order. It perturbed the best support by exchanging two indices drawn from a gradient-ranked pool of up to 60 candidates. The random seed was 1000 times the scenario seed plus 10 times the bound in µrad. The implementation imported a shared solver module, but its ILS optimization path did not invoke Gurobi.
- Direct MIQP constrained each kick by the product of its binary indicator and the physical bound. The two forms expand the squared norm using a Gram matrix or use explicit residual variables. Warm MIQP refitted the MICADO support. The peak MILP used explicit residuals and a bound on their absolute values.
- Benders optimized binary selection and an epigraph variable, adding residual-based Fenchel cuts from bounded continuous subproblems. The experimental variant corrected the relaxation projection by subtracting the threshold before clipping to the box. The relaxation iterate guides initialization. Its objective is not a certified lower bound. Cold Benders used the rounded relaxation. Warm Benders used the MICADO support. MIPFocus was 1 for Benders.

P1 passed. The selected P2 form was Gram. P3 produced two preparation failures, so P4 did not run. The stage controller's overrun field covered only returned decisions. This analysis also computes the elapsed excess on failed attempts from the recorded time to exception. The additional matched-budget tables use complete pairs separately for each method and limit.

After the timed runs, an additional replay audit used fresh Xsuite models for all valid records, reusing identical vectors within a seed. The original replay routine provided the independent measurements for the returned solutions. Secondary refits were checked separately because their first saved records did not always contain the full BPM vector. Only primary measurements are included in this package. The saved replays used the same simulator and lattice. They are a consistency check within this simulation.

The portable analysis recalculates signed ranks by exact sign enumeration with average ranks for ties. For this sample it reproduces all six p-values from the original SciPy analysis. No new optimization or tracking runs were performed to prepare the package.


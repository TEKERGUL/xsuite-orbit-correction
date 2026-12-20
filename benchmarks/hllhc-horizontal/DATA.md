# Data dictionary

Files use UTF-8, comma separators, a header row and a decimal point. A blank field means unavailable or inapplicable. It never denotes a measured zero. File paths below are relative to this directory.

## Units and keys

A seed identifies one simulated alignment pattern. Observations at different kick limits, time budgets and algorithms for a seed share that pattern. The key of an attempt is (phase, seed, u_urad, budget_s, method). The stable string `id` encodes these fields. A reference without a deadline uses `ref` in its identifier. Use `id` for joins across files.

Development (P2) includes five seeds and 80 attempts. Validation (P3) includes ten new seeds and 240 attempts. The two preparation failures remain in the attempts table with no kick or orbit record. P1 controls are separate. There are no P4 rows.

## Input and measurement files

| File | Contents |
|---|---|
| [data/attempts.csv](data/attempts.csv) | One row for each of 320 attempts, including the two failures. Fields are described below. |
| [data/response.csv](data/response.csv) | The calculated horizontal response matrix, in m/rad. The first column is the BPM name. The remaining 281 columns are corrector names in candidate order. All seeds use these 567 rows in the same order. |
| [data/input_m.csv](data/input_m.csv) | One measured starting orbit per seed. The 567 columns following the seed are horizontal displacements in metres in response-row order. |
| [data/kicks.csv](data/kicks.csv) | One nonzero kick per row. `index` starts at zero in the ordered corrector columns, excluding the BPM label. `corrector` is its name and `kick_urad` is signed. Unlisted correctors within a valid attempt have zero kick. |
| [data/orbit_um.csv](data/orbit_um.csv) | One row per valid attempt. Columns following the ID give all 567 signed horizontal positions from the primary 6D replay in µm, in response-row order. |
| [data/repeat_um.csv](data/repeat_um.csv) | Four metrics for each valid attempt from the subsequent replay check. Field names match the original measurements. Identical kicks within a seed may share a replay. |
| [data/small.csv](data/small.csv) | Eight previously studied restricted-candidate problems and four methods per problem. The support count and enumeration optimum are repeated within a problem. |

The export retains the numerical data needed for the analysis. It omits machine logs, installation details, solver internals, secondary refit vectors and the lattice JSON. It is a normalized extract of the simulation records.

### Attempts and outcomes

| Field | Meaning |
|---|---|
| `id`, `phase`, `seed` | Attempt identifier, design stage and alignment seed. |
| `u_urad`, `budget_s` | Maximum absolute kick in µrad and decision budget in seconds. MICADO has no imposed deadline. |
| `method` | `micado` is the bounded reference. `ils` is iterated local search. `miqp_gram_*` and `miqp_resid_*` denote direct quadratic models. `benders_*` uses a binary master problem. The suffix identifies cold or warm initialization. `linf_warm` is the exploratory peak model. |
| `order` | Zero-based serial position within a seed after shuffling. |
| `valid` | 1 for a usable returned solution, 0 for a failed attempt. |
| `status` | `heuristic_done` for MICADO, `budget_exhausted_or_converged` for ILS. `TIME_LIMIT` denotes a solver incumbent at the time limit. `OPTIMAL` is a solver termination status. `PREP_TIMEOUT` is the exported label for a recorded timeout before optimization. |
| `verified` | 1 only for a valid optimizer result with OPTIMAL status and both relative gap checks at most 0.0001. A zero for a heuristic means that it does not issue a certificate. |
| `sol_count` | Number of solutions retained by the optimizer, when called. |

### Timing

All durations are seconds. The shared initial measurement and model setup are repeated as metadata. Summing those columns across attempts would count the shared work multiple times.

| Field | Meaning |
|---|---|
| `decision_s` | Wall time from receiving the response and measured orbit to returning kicks. Includes model construction and any new MICADO start. Blank on failure. |
| `attempt_s` | Decision time on success, or elapsed time to handling the preparation timeout on failure. Subtract the budget to check overruns. |
| `cpu_s` | Process CPU time for the decision. |
| `optimizer_s`, `limit_s` | Reported optimizer runtime and remaining time assigned immediately before optimization. |
| `x0_s`, `setup_s` | Time to set misalignments and measure the starting orbit, and time to construct the shared simulation model. |
| `replay6_s`, `replay64_s` | Duration of kick injection and 6D replay, and duration through the end of the additional 4D replay. The latter includes the former. |
| `total_s` | Initial measurement plus decision, feasibility checks and both primary replays. Excludes setup, process startup, the uncorrected reference check, secondary refits and output writing. |
| `with_setup_s` | Estimated single-use time, adding model setup to `total_s` once. |

### Objectives and measurements

With the exported units, residuals in mm are `1000 * x0_m + 0.001 * response @ kicks_urad`. The RMS is the square root of the mean of squared positions, without subtracting a mean. The peak is the maximum absolute position at a BPM.

| Field | Meaning |
|---|---|
| `objective` | `sse_mm2` for least squares or `peak_mm` for the exploratory MILP. |
| `sse_mm2`, `lin_peak_um` | Squared norm of the linear residual in mm² and largest absolute linear residual in µm. |
| `obj`, `bound` | Optimizer incumbent objective and lower bound in the units of `objective`. The MILP peak in mm equals `lin_peak_um / 1000`. |
| `gap`, `checked_gap` | Optimizer gap and (reconstructed objective − lower bound) / reconstructed objective, both fractions. Minute negative values may arise from rounding. |
| `raw_max` | Maximum recorded numerical violation among integrality, binary bounds, linking, cardinality and kick cleanup checks, in the original model scaling. This diagnostic cannot be reconstructed from the cleaned sparse vector alone. |
| `rms6_um`, `peak6_um` | RMS and absolute peak of the primary 6D horizontal BPM positions, in µm. |
| `rms4_um`, `peak4_um` | Corresponding 4D replay checks in µm. Only 6D position arrays are exported. |

In `small.csv`, `candidates` is the restricted dimension, `supports` is the number of five-element subsets, and `optimum_mm2` is the best enumerated bounded least-squares value. `sse_mm2` is the method's value. `gram`, `resid` and `benders` identify the three optimizer formulations. `solver_gap` and `checked_gap` are fractional gaps. The script checks these archived controls against the recorded optimum without enumerating again.

## Derived tables

- [cells.csv](tables/cells.csv) reports valid counts, preparation failures, time-limited outcomes, verified counts and medians of valid outcomes by limit, method and budget context. `context_s` repeats the same MICADO reference in both contexts. `decision_plus_6d_s` is the median of the row-wise sums. Cell medians may be based on different seeds.
- [budgets.csv](tables/budgets.csv) matches each method at 60 and 12 seconds on the same seeds. `short_um` and `long_um` are marginal medians **within that intersection**. `omitted` lists excluded seeds. MICADO and the peak MILP have no two-budget comparison.
- [primary.csv](tables/primary.csv) contains the three prespecified comparisons on two outcomes. `n` is the number of paired seeds. `lower`, `tied` and `higher` describe the candidate relative to the reference, using the 0.01 µm band. In the budget table the candidate is the longer budget. `median_pct` is the median of per-seed percentage changes, `low_pct` and `high_pct` are its bootstrap endpoints, and `p` and `holm` are raw and adjusted probabilities. `supported` applies the joint test and interval criterion in the protocol.
- [diagnostics.json](tables/diagnostics.json) gives stage counts, development medians, failed IDs, stopping and repeat checks. The maximum overrun includes failed attempts. The repeat discrepancy covers all four recorded metrics across valid development and validation attempts.


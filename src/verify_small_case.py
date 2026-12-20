"""Small-case exactness verification on a reduced 14-corrector HL-LHC horizontal subproblem.

Compares four methods under identical objective and constraints (K = 5, |theta_j| <= u_max),
and replays each candidate kick vector in Xsuite on the 27,024-element HL-LHC lattice:
1. Exhaustive enumeration over all C(14, 5) = 2,002 five-corrector subsets
2. Direct Gram-matrix MIQP in Gurobi
3. Pure-binary Benders outer-approximation MILP in Gurobi
4. Bounded MICADO in Xsuite (`xtrack`)

Requires the downloaded HL-LHC lattice (`python scripts/fetch_hllhc_lattice.py`) and a valid
Gurobi Optimizer license.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

try:
    from .solvers import (
        evaluate_linear_solution,
        solve_bounded_micado,
        solve_gurobi_benders_exact,
        solve_gurobi_direct_gram_miqp,
        solve_subproblem_lsq,
    )
    from .xsuite_replay import LATTICE_PATH, HLHCHorizontalHarness
except ImportError:
    from solvers import (
        evaluate_linear_solution,
        solve_bounded_micado,
        solve_gurobi_benders_exact,
        solve_gurobi_direct_gram_miqp,
        solve_subproblem_lsq,
    )
    from xsuite_replay import LATTICE_PATH, HLHCHorizontalHarness

DEFAULT_OUT_PATH = Path("outputs/small_case_verification.json")


def run_verification(
    lattice_path: Path = LATTICE_PATH,
    out_path: Path = DEFAULT_OUT_PATH,
    seed: int = 1,
    n_sub: int = 14,
    k_max: int = 5,
    u_urad: float = 2.0,
    threads: int = 4,
) -> dict:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    u_rad = u_urad * 1e-6

    harness = HLHCHorizontalHarness(lattice_path=lattice_path)
    x0 = harness.set_seed_misalignments(seed=seed, sigma_m=0.01e-3)
    Rx_full = harness.Rx
    n_full = Rx_full.shape[1]

    sub_idx = np.linspace(0, n_full - 1, n_sub, dtype=int)
    sub_names = harness.corrector_names[sub_idx]
    R_sub = Rx_full[:, sub_idx]
    R_sub_mm = R_sub * 1e-3
    x0_mm = x0 * 1e3

    print(
        f"Small-case verification: HL-LHC seed={seed}, n_sub={n_sub} correctors, "
        f"m={R_sub.shape[0]} BPMs, K={k_max}, |kick| <= {u_urad:.1f} urad"
    )

    uncorr_replay = harness.replay_horizontal_kicks(np.zeros(n_full))
    uncorr_lin = evaluate_linear_solution(R_sub, x0, np.zeros(n_sub), k_max, u_rad, sub_names)

    # 1) Exhaustive subset enumeration over C(n_sub, k_max)
    t_bf0 = time.perf_counter()
    best_obj = float("inf")
    best_comb: tuple[int, ...] = ()
    best_theta_urad = np.zeros(n_sub, dtype=float)
    n_eval = 0
    for comb in itertools.combinations(range(n_sub), k_max):
        th, obj, _ = solve_subproblem_lsq(R_sub_mm, x0_mm, np.array(comb, dtype=int), u_urad)
        n_eval += 1
        if obj < best_obj:
            best_obj = obj
            best_comb = comb
            best_theta_urad = th.copy()
    t_bf = time.perf_counter() - t_bf0
    theta_bf_sub = best_theta_urad * 1e-6
    bf_lin = evaluate_linear_solution(R_sub, x0, theta_bf_sub, k_max, u_rad, sub_names)
    theta_bf_full = np.zeros(n_full)
    theta_bf_full[sub_idx] = theta_bf_sub
    bf_replay = harness.replay_horizontal_kicks(theta_bf_full)

    # 2) Direct Gram-matrix MIQP
    theta_dm_sub, dm_info = solve_gurobi_direct_gram_miqp(
        R_sub,
        x0,
        k_max=k_max,
        u_max_rad=u_rad,
        time_limit_s=30.0,
        mip_gap=1e-6,
        threads=threads,
        corrector_names=sub_names,
    )
    theta_dm_full = np.zeros(n_full)
    theta_dm_full[sub_idx] = theta_dm_sub
    dm_replay = harness.replay_horizontal_kicks(theta_dm_full)

    # 3) Pure-binary Benders OA MILP
    theta_bo_sub, bo_info = solve_gurobi_benders_exact(
        R_sub,
        x0,
        k_max=k_max,
        u_max_rad=u_rad,
        time_limit_s=30.0,
        mip_gap=1e-6,
        threads=threads,
        mip_focus=1,
        init_singleton_cuts=5,
        warm_active=None,
        corrector_names=sub_names,
    )
    theta_bo_full = np.zeros(n_full)
    theta_bo_full[sub_idx] = theta_bo_sub
    bo_replay = harness.replay_horizontal_kicks(theta_bo_full)

    # 4) Bounded MICADO
    theta_mic_sub, mic_info = solve_bounded_micado(
        R_sub, x0, k_max=k_max, u_max_rad=u_rad, corrector_names=sub_names
    )
    theta_mic_full = np.zeros(n_full)
    theta_mic_full[sub_idx] = theta_mic_sub
    mic_replay = harness.replay_horizontal_kicks(theta_mic_full)

    dm_err_mm2 = abs(dm_info["lin_obj_mm2"] - bf_lin["lin_obj_mm2"])
    bo_err_mm2 = abs(bo_info["lin_obj_mm2"] - bf_lin["lin_obj_mm2"])
    dm_kick_err = float(np.max(np.abs(theta_dm_sub - theta_bf_sub)))
    bo_kick_err = float(np.max(np.abs(theta_bo_sub - theta_bf_sub)))

    print(f"  Exhaustive ({n_eval} subsets): active={list(best_comb)}")
    print(f"  Direct MIQP |dObj| vs exhaustive:     {dm_err_mm2:.3e} mm^2")
    print(f"  Benders OA MILP |dObj| vs exhaustive: {bo_err_mm2:.3e} mm^2")

    assert dm_info["verified_optimal"] and dm_err_mm2 < 1e-6, f"Direct MIQP mismatch: {dm_err_mm2}"
    assert bo_info["verified_optimal"] and bo_err_mm2 < 1e-6, f"Benders MILP mismatch: {bo_err_mm2}"
    assert dm_info["constraints_satisfied"] and bo_info["constraints_satisfied"] and mic_info["constraints_satisfied"]

    payload = {
        "problem": {
            "lattice": str(harness.lattice_path),
            "seed": seed,
            "sigma_quad_m": 0.01e-3,
            "plane": "x",
            "n_monitors": int(R_sub.shape[0]),
            "n_correctors_subset": int(n_sub),
            "subset_indices_in_full_281": [int(i) for i in sub_idx],
            "subset_corrector_names": [str(nm) for nm in sub_names],
            "k_max": k_max,
            "u_max_urad": u_urad,
            "u_max_rad": u_rad,
            "total_k_combinations": int(n_eval),
        },
        "uncorrected": {"linear": uncorr_lin, "xsuite_replay": uncorr_replay},
        "brute_force_global_optimum": {
            "wall_time_s": float(t_bf),
            "n_subsets_evaluated": int(n_eval),
            "solution_classification": "verified_exhaustive_optimum",
            "verified_optimal": True,
            "linear": bf_lin,
            "xsuite_replay": bf_replay,
        },
        "gurobi_direct_gram_miqp": {"solver": dm_info, "xsuite_replay": dm_replay},
        "gurobi_benders_oa_milp": {"solver": bo_info, "xsuite_replay": bo_replay},
        "bounded_micado": {"solver": mic_info, "xsuite_replay": mic_replay},
        "verification_checks": {
            "direct_miqp_obj_diff_vs_bruteforce_mm2": float(dm_err_mm2),
            "benders_milp_obj_diff_vs_bruteforce_mm2": float(bo_err_mm2),
            "direct_miqp_max_kick_diff_vs_bruteforce_rad": float(dm_kick_err),
            "benders_milp_max_kick_diff_vs_bruteforce_rad": float(bo_kick_err),
            "all_exactness_checks_passed": True,
        },
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify Benders OA MILP and Direct MIQP against exhaustive enumeration on an HL-LHC subproblem."
    )
    parser.add_argument("--lattice", type=Path, default=LATTICE_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--n-sub", type=int, default=14)
    parser.add_argument("--k-max", type=int, default=5)
    parser.add_argument("--bound-urad", type=float, default=2.0)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    run_verification(
        lattice_path=args.lattice,
        out_path=args.out,
        seed=args.seed,
        n_sub=args.n_sub,
        k_max=args.k_max,
        u_urad=args.bound_urad,
        threads=args.threads,
    )


if __name__ == "__main__":
    main()

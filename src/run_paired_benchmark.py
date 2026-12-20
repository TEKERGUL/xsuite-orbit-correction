"""Restartable paired simulation runner: Bounded MICADO vs. Sparse Benders MILP on HL-LHC.

Evaluates identical horizontal closed-orbit correction instances (response matrix Rx,
perturbed orbit x0, cardinality limit K, symmetric kick bound u_max, and L2 objective),
then independently replays every candidate kick vector in Xsuite (6D and 4D Twiss).
Clearly distinguishes verified optima from time-limited feasible incumbents.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

try:
    from .solvers import (
        evaluate_linear_solution,
        solve_bounded_micado,
        solve_gurobi_benders_exact,
    )
    from .xsuite_replay import LATTICE_PATH, HLHCHorizontalHarness
except ImportError:
    from solvers import (
        evaluate_linear_solution,
        solve_bounded_micado,
        solve_gurobi_benders_exact,
    )
    from xsuite_replay import LATTICE_PATH, HLHCHorizontalHarness


def case_filename(out_dir: Path, seed: int, u_urad: float) -> Path:
    return out_dir / f"seed_{seed:03d}_u{u_urad:.1f}.json"


def compute_paired_deltas(
    base_solver: dict[str, Any],
    base_replay: dict[str, Any],
    cand_solver: dict[str, Any],
    cand_replay: dict[str, Any],
) -> dict[str, Any]:
    """Compute paired differences (candidate minus baseline) on linear and replayed orbits."""

    def rel_pct(cand: float, base: float) -> float:
        return float((cand - base) / base * 100.0) if base > 0 else 0.0

    s_base = set(base_solver["active_indices"])
    s_cand = set(cand_solver["active_indices"])
    return {
        "delta_lin_rms_m": float(cand_solver["lin_rms_m"] - base_solver["lin_rms_m"]),
        "rel_lin_rms_pct": rel_pct(cand_solver["lin_rms_m"], base_solver["lin_rms_m"]),
        "delta_replay_6d_rms_m": float(
            cand_replay["replay_6d_x_rms_mon_m"] - base_replay["replay_6d_x_rms_mon_m"]
        ),
        "rel_replay_6d_rms_pct": rel_pct(
            cand_replay["replay_6d_x_rms_mon_m"], base_replay["replay_6d_x_rms_mon_m"]
        ),
        "delta_replay_6d_peak_m": float(
            cand_replay["replay_6d_x_peak_mon_m"] - base_replay["replay_6d_x_peak_mon_m"]
        ),
        "rel_replay_6d_peak_pct": rel_pct(
            cand_replay["replay_6d_x_peak_mon_m"], base_replay["replay_6d_x_peak_mon_m"]
        ),
        "delta_replay_4d_rms_m": float(
            cand_replay["replay_4d_x_rms_mon_m"] - base_replay["replay_4d_x_rms_mon_m"]
        ),
        "rel_replay_4d_rms_pct": rel_pct(
            cand_replay["replay_4d_x_rms_mon_m"], base_replay["replay_4d_x_rms_mon_m"]
        ),
        "delta_replay_4d_peak_m": float(
            cand_replay["replay_4d_x_peak_mon_m"] - base_replay["replay_4d_x_peak_mon_m"]
        ),
        "rel_replay_4d_peak_pct": rel_pct(
            cand_replay["replay_4d_x_peak_mon_m"], base_replay["replay_4d_x_peak_mon_m"]
        ),
        "support_overlap_count": int(len(s_base & s_cand)),
        "exact_same_support": bool(s_base == s_cand),
        "improves_replay_6d_rms": bool(
            cand_replay["replay_6d_x_rms_mon_m"] < base_replay["replay_6d_x_rms_mon_m"] - 1e-12
        ),
        "improves_replay_6d_peak": bool(
            cand_replay["replay_6d_x_peak_mon_m"] < base_replay["replay_6d_x_peak_mon_m"] - 1e-12
        ),
    }


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload) + "\n")
        fh.flush()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run paired HL-LHC simulation comparisons of bounded MICADO and sparse Benders MILP."
    )
    parser.add_argument("--lattice", type=Path, default=LATTICE_PATH)
    parser.add_argument("--split", required=True, choices=["fixed", "held_out"])
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--bounds", type=float, nargs="+", default=[2.0], help="Symmetric kick bounds in urad")
    parser.add_argument("--k-max", type=int, default=5)
    parser.add_argument("--time-limit", type=float, default=12.0, help="Per-case Gurobi wall-clock time limit [s]")
    parser.add_argument("--mip-gap", type=float, default=1e-4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--sigma-quad-mm", type=float, default=0.01)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/cases"))
    parser.add_argument("--jsonl", type=Path, default=Path("outputs/paired_results.jsonl"))
    parser.add_argument("--force", action="store_true", help="Re-run even if per-case output file exists")
    args = parser.parse_args()

    todo: list[tuple[int, float]] = []
    for seed in args.seeds:
        for u_urad in args.bounds:
            fpath = case_filename(args.out_dir, seed, u_urad)
            if fpath.exists() and not args.force:
                print(f"[SKIP existing] seed={seed:03d}, u={u_urad:.1f} urad -> {fpath}")
            else:
                todo.append((seed, u_urad))

    if not todo:
        print("All requested cases already completed. Nothing to run.")
        return

    print(f"Building HL-LHC horizontal harness for {len(todo)} pending case(s)...")
    t_init0 = time.perf_counter()
    harness = HLHCHorizontalHarness(lattice_path=args.lattice)
    t_init = time.perf_counter() - t_init0
    print(
        f"Harness ready in {t_init:.1f}s: Rx={harness.Rx.shape}, "
        f"{len(harness.quad_names)} quads, {len(harness.monitor_names)} H-BPMs, "
        f"{len(harness.corrector_names)} H-correctors."
    )

    sigma_m = args.sigma_quad_mm * 1e-3
    n_corr = len(harness.corrector_names)

    seeds_in_order: list[int] = []
    bounds_by_seed: dict[int, list[float]] = {}
    for seed, u_urad in todo:
        if seed not in bounds_by_seed:
            seeds_in_order.append(seed)
            bounds_by_seed[seed] = []
        bounds_by_seed[seed].append(u_urad)

    for seed in seeds_in_order:
        x0 = harness.set_seed_misalignments(seed=seed, sigma_m=sigma_m)
        uncorr_replay = harness.replay_horizontal_kicks(np.zeros(n_corr, dtype=float))
        uncorr_lin = evaluate_linear_solution(
            harness.Rx, x0, np.zeros(n_corr, dtype=float), args.k_max, 1.0, harness.corrector_names
        )

        for u_urad in bounds_by_seed[seed]:
            u_rad = u_urad * 1e-6
            t_case0 = time.perf_counter()

            th_mic, mic_info = solve_bounded_micado(
                harness.Rx, x0, k_max=args.k_max, u_max_rad=u_rad, corrector_names=harness.corrector_names
            )
            mic_replay = harness.replay_horizontal_kicks(th_mic)

            th_gc, gc_info = solve_gurobi_benders_exact(
                harness.Rx,
                x0,
                k_max=args.k_max,
                u_max_rad=u_rad,
                time_limit_s=args.time_limit,
                mip_gap=args.mip_gap,
                threads=args.threads,
                mip_focus=1,
                init_singleton_cuts=10,
                warm_active=None,
                corrector_names=harness.corrector_names,
                RtR_mm=harness.RtR_mm,
                L_lip_mm=harness.L_lip_mm,
            )
            gc_replay = harness.replay_horizontal_kicks(th_gc)

            th_gw, gw_info = solve_gurobi_benders_exact(
                harness.Rx,
                x0,
                k_max=args.k_max,
                u_max_rad=u_rad,
                time_limit_s=args.time_limit,
                mip_gap=args.mip_gap,
                threads=args.threads,
                mip_focus=1,
                init_singleton_cuts=10,
                warm_active=mic_info["active_indices"],
                corrector_names=harness.corrector_names,
                RtR_mm=harness.RtR_mm,
                L_lip_mm=harness.L_lip_mm,
            )
            gw_info["total_wall_time_incl_micado_s"] = float(
                mic_info["total_wall_time_s"] + gw_info["total_wall_time_s"]
            )
            gw_replay = harness.replay_horizontal_kicks(th_gw)

            assert mic_info["constraints_satisfied"], f"MICADO constraint violation on seed {seed}"
            assert gc_info["constraints_satisfied"], f"Gurobi-cold constraint violation on seed {seed}"
            assert gw_info["constraints_satisfied"], f"Gurobi-warm constraint violation on seed {seed}"

            record = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "split": args.split,
                "seed": int(seed),
                "plane": "x",
                "k_max": int(args.k_max),
                "u_max_urad": float(u_urad),
                "u_max_rad": float(u_rad),
                "sigma_quad_m": float(sigma_m),
                "n_monitors_x": int(harness.Rx.shape[0]),
                "n_correctors_x": int(harness.Rx.shape[1]),
                "time_limit_s": float(args.time_limit),
                "mip_gap_target": float(args.mip_gap),
                "threads": int(args.threads),
                "case_wall_time_s": float(time.perf_counter() - t_case0),
                "uncorrected": {"linear": uncorr_lin, "xsuite_replay": uncorr_replay},
                "bounded_micado": {"solver": mic_info, "xsuite_replay": mic_replay},
                "gurobi_cold": {"solver": gc_info, "xsuite_replay": gc_replay},
                "gurobi_warm": {"solver": gw_info, "xsuite_replay": gw_replay},
                "paired_gurobi_cold_vs_micado": compute_paired_deltas(
                    mic_info, mic_replay, gc_info, gc_replay
                ),
                "paired_gurobi_warm_vs_micado": compute_paired_deltas(
                    mic_info, mic_replay, gw_info, gw_replay
                ),
            }

            out_path = case_filename(args.out_dir, seed, u_urad)
            write_json_atomic(out_path, record)
            append_jsonl(args.jsonl, record)
            print(f"[SAVED {args.split}] seed={seed:03d} u={u_urad:.1f} urad -> {out_path}")


if __name__ == "__main__":
    main()

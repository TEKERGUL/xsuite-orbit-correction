"""Aggregate locally generated per-case JSON simulation outputs into paired statistical summaries."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats


DEFAULT_CASES_DIR = Path("outputs/cases")
DEFAULT_SUMMARY_JSON = Path("outputs/summary_statistics.json")
DEFAULT_TABLE_CSV = Path("outputs/paired_results_table.csv")


def summarize_paired_group(records: list[dict[str, Any]], cand_key: str) -> dict[str, Any]:
    """Compute paired statistics for candidate (`gurobi_cold` or `gurobi_warm`) vs `bounded_micado`."""
    n = len(records)
    if n == 0:
        return {"n": 0}

    pair_key = f"paired_{cand_key}_vs_micado"
    mic_rms6 = np.array([r["bounded_micado"]["xsuite_replay"]["replay_6d_x_rms_mon_m"] for r in records])
    cand_rms6 = np.array([r[cand_key]["xsuite_replay"]["replay_6d_x_rms_mon_m"] for r in records])
    mic_pk6 = np.array([r["bounded_micado"]["xsuite_replay"]["replay_6d_x_peak_mon_m"] for r in records])
    cand_pk6 = np.array([r[cand_key]["xsuite_replay"]["replay_6d_x_peak_mon_m"] for r in records])

    mic_rms4 = np.array([r["bounded_micado"]["xsuite_replay"]["replay_4d_x_rms_mon_m"] for r in records])
    cand_rms4 = np.array([r[cand_key]["xsuite_replay"]["replay_4d_x_rms_mon_m"] for r in records])
    mic_pk4 = np.array([r["bounded_micado"]["xsuite_replay"]["replay_4d_x_peak_mon_m"] for r in records])
    cand_pk4 = np.array([r[cand_key]["xsuite_replay"]["replay_4d_x_peak_mon_m"] for r in records])

    mic_lin_rms = np.array([r["bounded_micado"]["solver"]["lin_rms_m"] for r in records])
    cand_lin_rms = np.array([r[cand_key]["solver"]["lin_rms_m"] for r in records])

    d_rms6_um = (cand_rms6 - mic_rms6) * 1e6
    rel_rms6_pct = (cand_rms6 - mic_rms6) / mic_rms6 * 100.0
    d_pk6_um = (cand_pk6 - mic_pk6) * 1e6
    rel_pk6_pct = (cand_pk6 - mic_pk6) / mic_pk6 * 100.0
    rel_lin_rms_pct = (cand_lin_rms - mic_lin_rms) / mic_lin_rms * 100.0

    mic_time = np.array([r["bounded_micado"]["solver"]["total_wall_time_s"] for r in records])
    cand_time = np.array([r[cand_key]["solver"]["total_wall_time_s"] for r in records])
    cand_time_e2e = np.array(
        [
            r[cand_key]["solver"].get("total_wall_time_incl_micado_s", r[cand_key]["solver"]["total_wall_time_s"])
            for r in records
        ]
    )

    gaps_l2 = np.array([r[cand_key]["solver"]["verified_exact_l2_gap"] * 100.0 for r in records])
    gaps_rms = np.array([r[cand_key]["solver"]["verified_rms_gap"] * 100.0 for r in records])
    lb_rms_um = np.array([r[cand_key]["solver"]["lb_rms_m"] * 1e6 for r in records])
    obj_disc = np.array([r[cand_key]["solver"]["obj_eval_discrepancy_mm2"] for r in records])

    n_verified_opt = sum(1 for r in records if r[cand_key]["solver"]["verified_optimal"])
    n_feasible_inc = sum(
        1 for r in records if r[cand_key]["solver"]["solution_classification"] == "feasible_incumbent"
    )
    n_wins_rms6 = int(np.sum(cand_rms6 < mic_rms6 - 1e-12))
    n_ties_rms6 = int(np.sum(np.abs(cand_rms6 - mic_rms6) <= 1e-12))
    n_losses_rms6 = int(np.sum(cand_rms6 > mic_rms6 + 1e-12))
    n_wins_pk6 = int(np.sum(cand_pk6 < mic_pk6 - 1e-12))
    n_losses_pk6 = int(np.sum(cand_pk6 > mic_pk6 + 1e-12))

    mic_nl_diff_um = np.abs(mic_rms6 - mic_lin_rms) * 1e6
    cand_nl_diff_um = np.abs(cand_rms6 - cand_lin_rms) * 1e6

    def safe_wilcoxon(diff: np.ndarray) -> float | None:
        nz = diff[np.abs(diff) > 1e-12]
        if len(nz) < 1:
            return None
        res = stats.wilcoxon(nz, alternative="two-sided", method="exact" if len(nz) <= 25 else "auto")
        return float(res.pvalue)

    def safe_ttest(diff: np.ndarray) -> float | None:
        if len(diff) < 2 or float(np.std(diff, ddof=1)) == 0.0:
            return None
        res = stats.ttest_1samp(diff, 0.0)
        return float(res.pvalue)

    rng = np.random.default_rng(0)
    boot_idx = rng.integers(0, n, size=(10000, n))
    boot_means = np.mean(rel_rms6_pct[boot_idx], axis=1)
    boot_medians = np.median(rel_rms6_pct[boot_idx], axis=1)
    boot_pk_medians = np.median(rel_pk6_pct[boot_idx], axis=1)

    mic_sat = np.array([r["bounded_micado"]["solver"]["n_saturated"] for r in records])
    cand_sat = np.array([r[cand_key]["solver"]["n_saturated"] for r in records])
    overlaps = np.array([r[pair_key]["support_overlap_count"] for r in records])

    return {
        "n": int(n),
        "n_verified_optimal": int(n_verified_opt),
        "n_feasible_incumbent": int(n_feasible_inc),
        "micado_replay_6d_rms_um": {
            "mean": float(np.mean(mic_rms6 * 1e6)),
            "median": float(np.median(mic_rms6 * 1e6)),
            "std": float(np.std(mic_rms6 * 1e6, ddof=1)) if n > 1 else 0.0,
            "min": float(np.min(mic_rms6 * 1e6)),
            "max": float(np.max(mic_rms6 * 1e6)),
        },
        "cand_replay_6d_rms_um": {
            "mean": float(np.mean(cand_rms6 * 1e6)),
            "median": float(np.median(cand_rms6 * 1e6)),
            "std": float(np.std(cand_rms6 * 1e6, ddof=1)) if n > 1 else 0.0,
            "min": float(np.min(cand_rms6 * 1e6)),
            "max": float(np.max(cand_rms6 * 1e6)),
        },
        "micado_replay_6d_peak_um": {
            "mean": float(np.mean(mic_pk6 * 1e6)),
            "median": float(np.median(mic_pk6 * 1e6)),
            "min": float(np.min(mic_pk6 * 1e6)),
            "max": float(np.max(mic_pk6 * 1e6)),
        },
        "cand_replay_6d_peak_um": {
            "mean": float(np.mean(cand_pk6 * 1e6)),
            "median": float(np.median(cand_pk6 * 1e6)),
            "min": float(np.min(cand_pk6 * 1e6)),
            "max": float(np.max(cand_pk6 * 1e6)),
        },
        "paired_delta_replay_6d_rms_um": {
            "mean": float(np.mean(d_rms6_um)),
            "median": float(np.median(d_rms6_um)),
            "iqr": [float(np.percentile(d_rms6_um, 25)), float(np.percentile(d_rms6_um, 75))],
            "min": float(np.min(d_rms6_um)),
            "max": float(np.max(d_rms6_um)),
        },
        "paired_rel_replay_6d_rms_pct": {
            "mean": float(np.mean(rel_rms6_pct)),
            "median": float(np.median(rel_rms6_pct)),
            "iqr": [float(np.percentile(rel_rms6_pct, 25)), float(np.percentile(rel_rms6_pct, 75))],
            "min": float(np.min(rel_rms6_pct)),
            "max": float(np.max(rel_rms6_pct)),
            "boot95_ci_mean": [float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))],
            "boot95_ci_median": [float(np.percentile(boot_medians, 2.5)), float(np.percentile(boot_medians, 97.5))],
        },
        "paired_rel_lin_rms_pct_median": float(np.median(rel_lin_rms_pct)),
        "paired_delta_replay_6d_peak_um": {
            "mean": float(np.mean(d_pk6_um)),
            "median": float(np.median(d_pk6_um)),
            "min": float(np.min(d_pk6_um)),
            "max": float(np.max(d_pk6_um)),
        },
        "paired_rel_replay_6d_peak_pct": {
            "mean": float(np.mean(rel_pk6_pct)),
            "median": float(np.median(rel_pk6_pct)),
            "iqr": [float(np.percentile(rel_pk6_pct, 25)), float(np.percentile(rel_pk6_pct, 75))],
            "min": float(np.min(rel_pk6_pct)),
            "max": float(np.max(rel_pk6_pct)),
            "boot95_ci_median": [
                float(np.percentile(boot_pk_medians, 2.5)),
                float(np.percentile(boot_pk_medians, 97.5)),
            ],
        },
        "replay_4d_rel_rms_pct_median": float(np.median((cand_rms4 - mic_rms4) / mic_rms4 * 100.0)),
        "replay_4d_rel_peak_pct_median": float(np.median((cand_pk4 - mic_pk4) / mic_pk4 * 100.0)),
        "wins_ties_losses_replay_6d_rms": [n_wins_rms6, n_ties_rms6, n_losses_rms6],
        "wins_losses_replay_6d_peak": [n_wins_pk6, n_losses_pk6],
        "wilcoxon_p_replay_6d_rms": safe_wilcoxon(d_rms6_um),
        "ttest_p_replay_6d_rms": safe_ttest(d_rms6_um),
        "wilcoxon_p_replay_6d_peak": safe_wilcoxon(d_pk6_um),
        "runtime_s": {
            "micado_mean": float(np.mean(mic_time)),
            "micado_median": float(np.median(mic_time)),
            "cand_mean": float(np.mean(cand_time)),
            "cand_median": float(np.median(cand_time)),
            "cand_e2e_mean": float(np.mean(cand_time_e2e)),
        },
        "solver_gap_l2_pct": {
            "mean": float(np.mean(gaps_l2)),
            "median": float(np.median(gaps_l2)),
            "min": float(np.min(gaps_l2)),
            "max": float(np.max(gaps_l2)),
        },
        "solver_gap_rms_pct": {
            "mean": float(np.mean(gaps_rms)),
            "median": float(np.median(gaps_rms)),
            "min": float(np.min(gaps_rms)),
            "max": float(np.max(gaps_rms)),
        },
        "dual_lower_bound_rms_um_median": float(np.median(lb_rms_um)),
        "max_obj_eval_discrepancy_mm2": float(np.max(obj_disc)),
        "nonlinear_vs_linear_rms_diff_um_max": {
            "micado": float(np.max(mic_nl_diff_um)),
            "cand": float(np.max(cand_nl_diff_um)),
        },
        "saturation_mean_of_5": {
            "micado": float(np.mean(mic_sat)),
            "cand": float(np.mean(cand_sat)),
            "n_cases_micado_saturated": int(np.sum(mic_sat > 0)),
            "n_cases_cand_saturated": int(np.sum(cand_sat > 0)),
        },
        "support_overlap_mean_of_5": float(np.mean(overlaps)),
    }


def aggregate_cases(
    cases_dir: Path = DEFAULT_CASES_DIR,
    summary_json: Path = DEFAULT_SUMMARY_JSON,
    table_csv: Path = DEFAULT_TABLE_CSV,
) -> dict[str, Any]:
    files = sorted(Path(cases_dir).glob("seed_*.json"))
    if not files:
        raise FileNotFoundError(
            f"No case JSON files found in '{cases_dir}'. Run `src/run_paired_benchmark.py` first."
        )

    records = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    records.sort(key=lambda r: (r["u_max_urad"], 0 if r["split"] == "fixed" else 1, r["seed"]))

    table_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_json.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "split",
        "seed",
        "u_max_urad",
        "uncorr_6d_rms_um",
        "uncorr_6d_peak_um",
        "micado_lin_rms_um",
        "micado_6d_rms_um",
        "micado_6d_peak_um",
        "micado_4d_rms_um",
        "micado_4d_peak_um",
        "micado_sat_of_5",
        "micado_max_kick_urad",
        "micado_time_s",
        "gcold_class",
        "gcold_lin_rms_um",
        "gcold_6d_rms_um",
        "gcold_6d_peak_um",
        "gcold_4d_rms_um",
        "gcold_4d_peak_um",
        "gcold_rel_6d_rms_pct",
        "gcold_rel_6d_peak_pct",
        "gcold_sat_of_5",
        "gcold_max_kick_urad",
        "gcold_l2_gap_pct",
        "gcold_rms_gap_pct",
        "gcold_lb_rms_um",
        "gcold_time_s",
        "gcold_nodes",
        "gcold_lazy_cuts",
        "gwarm_class",
        "gwarm_lin_rms_um",
        "gwarm_6d_rms_um",
        "gwarm_6d_peak_um",
        "gwarm_4d_rms_um",
        "gwarm_4d_peak_um",
        "gwarm_rel_6d_rms_pct",
        "gwarm_rel_6d_peak_pct",
        "gwarm_sat_of_5",
        "gwarm_max_kick_urad",
        "gwarm_l2_gap_pct",
        "gwarm_rms_gap_pct",
        "gwarm_lb_rms_um",
        "gwarm_time_s",
        "gwarm_e2e_time_s",
        "gwarm_nodes",
        "gwarm_lazy_cuts",
    ]
    with table_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in records:
            m_s, m_r = r["bounded_micado"]["solver"], r["bounded_micado"]["xsuite_replay"]
            c_s, c_r = r["gurobi_cold"]["solver"], r["gurobi_cold"]["xsuite_replay"]
            w_s, w_r = r["gurobi_warm"]["solver"], r["gurobi_warm"]["xsuite_replay"]
            dc = r["paired_gurobi_cold_vs_micado"]
            dw = r["paired_gurobi_warm_vs_micado"]
            w.writerow(
                {
                    "split": r["split"],
                    "seed": r["seed"],
                    "u_max_urad": r["u_max_urad"],
                    "uncorr_6d_rms_um": round(r["uncorrected"]["xsuite_replay"]["replay_6d_x_rms_mon_m"] * 1e6, 3),
                    "uncorr_6d_peak_um": round(r["uncorrected"]["xsuite_replay"]["replay_6d_x_peak_mon_m"] * 1e6, 3),
                    "micado_lin_rms_um": round(m_s["lin_rms_m"] * 1e6, 3),
                    "micado_6d_rms_um": round(m_r["replay_6d_x_rms_mon_m"] * 1e6, 3),
                    "micado_6d_peak_um": round(m_r["replay_6d_x_peak_mon_m"] * 1e6, 3),
                    "micado_4d_rms_um": round(m_r["replay_4d_x_rms_mon_m"] * 1e6, 3),
                    "micado_4d_peak_um": round(m_r["replay_4d_x_peak_mon_m"] * 1e6, 3),
                    "micado_sat_of_5": m_s["n_saturated"],
                    "micado_max_kick_urad": round(m_s["max_abs_kick_urad"], 4),
                    "micado_time_s": round(m_s["total_wall_time_s"], 4),
                    "gcold_class": c_s["solution_classification"],
                    "gcold_lin_rms_um": round(c_s["lin_rms_m"] * 1e6, 3),
                    "gcold_6d_rms_um": round(c_r["replay_6d_x_rms_mon_m"] * 1e6, 3),
                    "gcold_6d_peak_um": round(c_r["replay_6d_x_peak_mon_m"] * 1e6, 3),
                    "gcold_4d_rms_um": round(c_r["replay_4d_x_rms_mon_m"] * 1e6, 3),
                    "gcold_4d_peak_um": round(c_r["replay_4d_x_peak_mon_m"] * 1e6, 3),
                    "gcold_rel_6d_rms_pct": round(dc["rel_replay_6d_rms_pct"], 3),
                    "gcold_rel_6d_peak_pct": round(dc["rel_replay_6d_peak_pct"], 3),
                    "gcold_sat_of_5": c_s["n_saturated"],
                    "gcold_max_kick_urad": round(c_s["max_abs_kick_urad"], 4),
                    "gcold_l2_gap_pct": round(c_s["verified_exact_l2_gap"] * 100.0, 2),
                    "gcold_rms_gap_pct": round(c_s["verified_rms_gap"] * 100.0, 2),
                    "gcold_lb_rms_um": round(c_s["lb_rms_m"] * 1e6, 3),
                    "gcold_time_s": round(c_s["total_wall_time_s"], 3),
                    "gcold_nodes": int(c_s["node_count"]),
                    "gcold_lazy_cuts": c_s["n_lazy_cuts"],
                    "gwarm_class": w_s["solution_classification"],
                    "gwarm_lin_rms_um": round(w_s["lin_rms_m"] * 1e6, 3),
                    "gwarm_6d_rms_um": round(w_r["replay_6d_x_rms_mon_m"] * 1e6, 3),
                    "gwarm_6d_peak_um": round(w_r["replay_6d_x_peak_mon_m"] * 1e6, 3),
                    "gwarm_4d_rms_um": round(w_r["replay_4d_x_rms_mon_m"] * 1e6, 3),
                    "gwarm_4d_peak_um": round(w_r["replay_4d_x_peak_mon_m"] * 1e6, 3),
                    "gwarm_rel_6d_rms_pct": round(dw["rel_replay_6d_rms_pct"], 3),
                    "gwarm_rel_6d_peak_pct": round(dw["rel_replay_6d_peak_pct"], 3),
                    "gwarm_sat_of_5": w_s["n_saturated"],
                    "gwarm_max_kick_urad": round(w_s["max_abs_kick_urad"], 4),
                    "gwarm_l2_gap_pct": round(w_s["verified_exact_l2_gap"] * 100.0, 2),
                    "gwarm_rms_gap_pct": round(w_s["verified_rms_gap"] * 100.0, 2),
                    "gwarm_lb_rms_um": round(w_s["lb_rms_m"] * 1e6, 3),
                    "gwarm_time_s": round(w_s["total_wall_time_s"], 3),
                    "gwarm_e2e_time_s": round(w_s["total_wall_time_incl_micado_s"], 3),
                    "gwarm_nodes": int(w_s["node_count"]),
                    "gwarm_lazy_cuts": w_s["n_lazy_cuts"],
                }
            )

    summary: dict[str, Any] = {"total_cases": len(records), "groups": {}}
    bounds = sorted({r["u_max_urad"] for r in records})
    for u in bounds:
        for split in ["fixed", "held_out", "all"]:
            sub = [
                r
                for r in records
                if r["u_max_urad"] == u and (split == "all" or r["split"] == split)
            ]
            if not sub:
                continue
            gkey = f"u{u:.1f}_{split}"
            summary["groups"][gkey] = {
                "u_max_urad": u,
                "split": split,
                "seeds": [r["seed"] for r in sub],
                "gurobi_cold_vs_micado": summarize_paired_group(sub, "gurobi_cold"),
                "gurobi_warm_vs_micado": summarize_paired_group(sub, "gurobi_warm"),
            }

    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {summary_json} and {table_csv} ({len(records)} case(s)).")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate paired per-case simulation JSON outputs into summary JSON and CSV."
    )
    parser.add_argument("--cases-dir", type=Path, default=DEFAULT_CASES_DIR)
    parser.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY_JSON)
    parser.add_argument("--table-csv", type=Path, default=DEFAULT_TABLE_CSV)
    args = parser.parse_args()
    aggregate_cases(
        cases_dir=args.cases_dir,
        summary_json=args.summary_json,
        table_csv=args.table_csv,
    )


if __name__ == "__main__":
    main()

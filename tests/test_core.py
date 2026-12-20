"""Functional unit tests for core linear-algebra, dual-cut, relaxation, and CLI components.

These tests verify:
1. Module imports and `--help` CLI execution from a clean checkout (without `data/` or Gurobi).
2. Constraint checking and metric calculation in `evaluate_linear_solution`.
3. Exact global validity and tightness of Fenchel/Benders cuts across all binary supports on a
   synthetic problem.
4. Feasibility and valid lower-bound property of the FISTA continuous L1-box relaxation.
5. Actionable `FileNotFoundError` when the external HL-LHC lattice JSON has not been fetched yet.
6. Synthetic bounded MICADO execution when `xtrack` is installed (explicitly skipped if absent).

Note: Full HL-LHC 6D tracking tests (requiring external download of `lhc_thick_with_knobs.json`
and C11 kernel compilation) and Gurobi solver execution tests (requiring a configured Gurobi
Optimizer license) are intentionally not auto-executed here.
"""

from __future__ import annotations

import itertools
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.fetch_hllhc_lattice import EXPECTED_SHA256, sha256_file
from src.analyze_results import aggregate_cases
from src.run_paired_benchmark import case_filename, compute_paired_deltas
from src.solvers import (
    evaluate_linear_solution,
    fenchel_dual_cut_from_residual,
    solve_bounded_micado,
    solve_continuous_relaxation_fista,
    solve_subproblem_lsq,
)
from src.xsuite_replay import HLHCHorizontalHarness

try:
    import xtrack  # noqa: F401

    HAS_XTRACK = True
except ImportError:
    HAS_XTRACK = False


class TestCoreMathematicsAndCLI(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.RandomState(42)
        self.m = 24
        self.n = 8
        self.k_max = 3
        self.u_urad = 2.0
        self.u_rad = self.u_urad * 1e-6
        # Response matrix in [m / rad] and perturbed orbit in [m]
        self.Rx = rng.randn(self.m, self.n) * 25.0
        self.x0 = rng.randn(self.m) * 1.2e-3
        self.R_mm = self.Rx * 1e-3
        self.x0_mm = self.x0 * 1e3

    def test_evaluate_linear_solution_constraints(self) -> None:
        theta = np.zeros(self.n, dtype=float)
        theta[[1, 4, 6]] = np.array([2.0e-6, -1.5e-6, 2.0e-6])
        metrics = evaluate_linear_solution(
            self.Rx,
            self.x0,
            theta_rad=theta,
            k_max=self.k_max,
            u_max_rad=self.u_rad,
            corrector_names=[f"mcbh.{i}" for i in range(self.n)],
        )
        self.assertTrue(metrics["constraints_satisfied"])
        self.assertEqual(metrics["n_active"], 3)
        self.assertEqual(metrics["active_indices"], [1, 4, 6])
        self.assertEqual(metrics["n_saturated"], 2)
        self.assertAlmostEqual(metrics["bound_violation_rad"], 0.0, places=15)

        # Violating cardinality K > 3 must flag constraints_satisfied == False
        theta_bad = theta.copy()
        theta_bad[0] = 0.5e-6
        metrics_bad = evaluate_linear_solution(
            self.Rx, self.x0, theta_rad=theta_bad, k_max=self.k_max, u_max_rad=self.u_rad
        )
        self.assertFalse(metrics_bad["constraints_satisfied"])

    def test_fenchel_dual_cut_global_validity_and_tightness(self) -> None:
        # Compute ground-truth value c(z) for several binary supports and verify cut validity
        all_supports = [
            list(comb)
            for r in range(self.k_max + 1)
            for comb in itertools.combinations(range(self.n), r)
        ]
        c_values: dict[tuple[int, ...], tuple[float, np.ndarray]] = {}
        for supp in all_supports:
            _, obj, res = solve_subproblem_lsq(
                self.R_mm, self.x0_mm, np.array(supp, dtype=int), self.u_urad
            )
            c_values[tuple(supp)] = (obj, res)

        # Pick 5 distinct generating supports (including empty support) and check cut against ALL supports
        sample_generators = [(), (0,), (2, 5), (1, 3, 7), (0, 4, 6)]
        for gen_supp in sample_generators:
            gen_obj, gen_res = c_values[gen_supp]
            rhs, coeffs = fenchel_dual_cut_from_residual(
                self.R_mm, self.x0_mm, gen_res, self.u_urad
            )

            z_gen = np.zeros(self.n, dtype=float)
            if gen_supp:
                z_gen[list(gen_supp)] = 1.0
            cut_lb_at_gen = rhs - float(coeffs @ z_gen)
            # Tightness at generating binary vector (c(z_hat) == rhs - coeffs @ z_hat)
            self.assertAlmostEqual(cut_lb_at_gen, gen_obj, places=7)

            # Global lower-bound validity at every binary vector z with ||z||_0 <= K
            for test_supp, (true_obj, _) in c_values.items():
                z_test = np.zeros(self.n, dtype=float)
                if test_supp:
                    z_test[list(test_supp)] = 1.0
                cut_lb = rhs - float(coeffs @ z_test)
                self.assertLessEqual(cut_lb, true_obj + 1e-7)

    def test_fista_continuous_relaxation_is_valid_lower_bound(self) -> None:
        theta_rel, _, obj_rel = solve_continuous_relaxation_fista(
            self.R_mm, self.x0_mm, k_max=self.k_max, u_urad=self.u_urad, n_iter=2000
        )
        self.assertLessEqual(float(np.max(np.abs(theta_rel))), self.u_urad + 1e-9)
        self.assertLessEqual(float(np.sum(np.abs(theta_rel))), self.k_max * self.u_urad + 1e-7)

        # Exhaustive discrete optimum over C(8, <=3)
        best_discrete = min(
            solve_subproblem_lsq(self.R_mm, self.x0_mm, np.array(comb, dtype=int), self.u_urad)[1]
            for comb in itertools.combinations(range(self.n), self.k_max)
        )
        self.assertLessEqual(obj_rel, best_discrete + 1e-6)

    def test_missing_lattice_raises_actionable_error(self) -> None:
        missing = REPO_ROOT / "data" / "nonexistent_lattice.json"
        with self.assertRaises(FileNotFoundError) as ctx:
            HLHCHorizontalHarness(lattice_path=missing)
        self.assertIn("fetch_hllhc_lattice.py", str(ctx.exception))

    def test_paired_deltas_and_missing_cases_handling(self) -> None:
        base_s = {"lin_rms_m": 100e-6, "active_indices": [0, 2, 4]}
        cand_s = {"lin_rms_m": 85e-6, "active_indices": [0, 2, 5]}
        base_r = {
            "replay_6d_x_rms_mon_m": 100e-6,
            "replay_6d_x_peak_mon_m": 300e-6,
            "replay_4d_x_rms_mon_m": 100e-6,
            "replay_4d_x_peak_mon_m": 300e-6,
        }
        cand_r = {
            "replay_6d_x_rms_mon_m": 85e-6,
            "replay_6d_x_peak_mon_m": 270e-6,
            "replay_4d_x_rms_mon_m": 85e-6,
            "replay_4d_x_peak_mon_m": 270e-6,
        }
        deltas = compute_paired_deltas(base_s, base_r, cand_s, cand_r)
        self.assertEqual(deltas["support_overlap_count"], 2)
        self.assertFalse(deltas["exact_same_support"])
        self.assertTrue(deltas["improves_replay_6d_rms"])

        with tempfile.TemporaryDirectory() as tmpdir:
            p = case_filename(Path(tmpdir), seed=7, u_urad=2.0)
            self.assertEqual(p.name, "seed_007_u2.0.json")
            with self.assertRaises(FileNotFoundError):
                aggregate_cases(cases_dir=Path(tmpdir))

    def test_sha256_helper(self) -> None:
        self.assertEqual(len(EXPECTED_SHA256), 64)
        with tempfile.NamedTemporaryFile("wb", delete=False) as tf:
            tf.write(b"xsuite-test")
            tmp_path = Path(tf.name)
        try:
            self.assertEqual(
                sha256_file(tmp_path),
                "99a68c0dba1ee3efeb72c0baf431ac1f76eaf158da516101efca8d8318dc681c",
            )
        finally:
            tmp_path.unlink(missing_ok=True)

    def test_cli_entrypoints_help(self) -> None:
        cli_scripts = [
            REPO_ROOT / "scripts" / "fetch_hllhc_lattice.py",
            REPO_ROOT / "src" / "inspect_lhc_setup.py",
            REPO_ROOT / "src" / "verify_small_case.py",
            REPO_ROOT / "src" / "run_paired_benchmark.py",
            REPO_ROOT / "src" / "analyze_results.py",
        ]
        for script in cli_scripts:
            proc = subprocess.run(
                [sys.executable, "-B", str(script), "--help"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"{script.name} --help failed: {proc.stderr}")

    @unittest.skipUnless(HAS_XTRACK, "xtrack is not installed in the active Python environment")
    def test_bounded_micado_on_synthetic_matrix(self) -> None:
        theta_rad, info = solve_bounded_micado(
            self.Rx, self.x0, k_max=self.k_max, u_max_rad=self.u_rad
        )
        self.assertEqual(theta_rad.shape, (self.n,))
        self.assertTrue(info["constraints_satisfied"])
        self.assertLessEqual(info["n_active"], self.k_max)
        self.assertLessEqual(info["max_abs_kick_rad"], self.u_rad + 1e-12)


if __name__ == "__main__":
    unittest.main()

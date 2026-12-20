"""Horizontal-plane closed-orbit simulation replay harness on the public HL-LHC v1.5 lattice.

Monitor/corrector selection patterns (`bpm.*` excluding `_entry`/`_exit` and `mcb.*h\\..*`)
and random quadrupole misalignment conventions follow the public Xsuite/Xtrack trajectory-
correction documentation (xsuite/xtrack v0.112.0, Apache License 2.0, Copyright CERN).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

try:
    from .xsuite_win_compat import enable_xsuite_windows_compat, kernel_build_dir
except ImportError:
    from xsuite_win_compat import enable_xsuite_windows_compat, kernel_build_dir


LATTICE_PATH = Path("data/hllhc15_thick/lhc_thick_with_knobs.json")


class HLHCHorizontalHarness:
    """Reusable HL-LHC thick-lattice harness for horizontal-only closed-orbit simulation replay."""

    def __init__(self, lattice_path: Path = LATTICE_PATH) -> None:
        self.lattice_path = Path(lattice_path)
        if not self.lattice_path.exists():
            raise FileNotFoundError(
                f"HL-LHC lattice file not found at '{self.lattice_path}'. "
                "Download the pinned upstream model first via: "
                "python scripts/fetch_hllhc_lattice.py"
            )

        enable_xsuite_windows_compat()
        import xtrack as xt

        self.line = xt.load(self.lattice_path)
        tt = self.line.get_table()

        tt_monitors = tt.rows["bpm.*"].rows[".*(?<!_entry)$"].rows[".*(?<!_exit)$"]
        tt_h_corr = tt.rows["mcb.*"].rows[r".*h\..*"]
        tt_quad = tt.rows[tt.element_type == "Quadrupole"]

        self.monitor_names = np.asarray(tt_monitors.name)
        self.corrector_names = np.asarray(tt_h_corr.name)
        self.quad_names = np.asarray(tt_quad.name)

        # Horizontal plane only
        self.line.steering_monitors_x = self.monitor_names
        self.line.steering_correctors_x = self.corrector_names
        self.line.steering_monitors_y = None
        self.line.steering_correctors_y = None

        with kernel_build_dir():
            self.line.build_tracker()

        self.tw_ref = self.line.twiss4d()
        self.idx_mon = self.tw_ref.rows.indices[self.monitor_names]

        self.corr = self.line.correct_trajectory(
            twiss_table=self.tw_ref,
            monitor_names_x=self.monitor_names,
            corrector_names_x=self.corrector_names,
            run=False,
        )
        assert self.corr.y_correction is None, "Expected horizontal-only correction harness"
        self.Rx = np.asarray(self.corr.x_correction.response_matrix, dtype=float)
        self.s_correctors = np.asarray(self.corr.x_correction.s_correctors, dtype=float)
        self.s_monitors = np.asarray(self.corr.x_correction.s_monitors, dtype=float)

        # Precompute Gram matrix and Lipschitz constant in mm/urad units for FISTA root cuts
        R_mm = self.Rx * 1e-3
        self.RtR_mm = R_mm.T @ R_mm
        self.L_lip_mm = float(np.linalg.eigvalsh(self.RtR_mm).max()) * 2.0

    def set_seed_misalignments(self, seed: int, sigma_m: float = 0.01e-3) -> np.ndarray:
        """Apply reproducible quadrupole shifts in simulation and return perturbed BPM orbit x0 [m]."""
        self.corr.x_correction.clear_correction_knobs()
        rgen = np.random.RandomState(seed)
        shift_x = rgen.randn(len(self.quad_names)) * sigma_m
        shift_y = rgen.randn(len(self.quad_names)) * sigma_m
        for nn, sx, sy in zip(self.quad_names, shift_x, shift_y):
            self.line[nn].shift_x = float(sx)
            self.line[nn].shift_y = float(sy)
        x0 = np.asarray(self.corr.x_correction._measure_position(), dtype=float)
        return x0

    def replay_horizontal_kicks(self, theta_rad: np.ndarray) -> dict[str, Any]:
        """Clear knobs, inject horizontal kick vector, and compute closed orbit in Xsuite (6D and 4D)."""
        theta_rad = np.asarray(theta_rad, dtype=float)
        assert theta_rad.shape == (len(self.corrector_names),)

        self.corr.x_correction.clear_correction_knobs()
        cleared = np.asarray(self.corr.x_correction.get_kick_values(), dtype=float)
        assert float(np.max(np.abs(cleared))) == 0.0, "Correction knobs failed to clear"

        self.corr.x_correction._apply_correction(theta_rad)
        applied = np.asarray(self.corr.x_correction.get_kick_values(), dtype=float)
        inject_err = float(np.max(np.abs(applied - theta_rad)))
        assert inject_err < 1e-18, f"Kick injection mismatch: {inject_err}"

        tw_6d = self.line.twiss(only_orbit=True)
        tw_4d = self.line.twiss4d()

        x6 = np.asarray(tw_6d.x[self.idx_mon], dtype=float)
        x4 = np.asarray(tw_4d.x[self.idx_mon], dtype=float)
        x4_all = np.asarray(tw_4d.x, dtype=float)
        y4 = np.asarray(tw_4d.y[self.idx_mon], dtype=float)

        return {
            "kick_injection_max_err_rad": inject_err,
            "replay_6d_x_rms_mon_m": float(np.sqrt(np.mean(x6**2))),
            "replay_6d_x_std_mon_m": float(np.std(x6)),
            "replay_6d_x_peak_mon_m": float(np.max(np.abs(x6))),
            "replay_4d_x_rms_mon_m": float(np.sqrt(np.mean(x4**2))),
            "replay_4d_x_std_mon_m": float(np.std(x4)),
            "replay_4d_x_peak_mon_m": float(np.max(np.abs(x4))),
            "replay_4d_x_rms_all_m": float(np.sqrt(np.mean(x4_all**2))),
            "replay_4d_x_peak_all_m": float(np.max(np.abs(x4_all))),
            "replay_4d_y_rms_mon_m": float(np.sqrt(np.mean(y4**2))),
            "replay_4d_y_peak_mon_m": float(np.max(np.abs(y4))),
            "max_abs_6d_vs_4d_mon_m": float(np.max(np.abs(x6 - x4))),
        }

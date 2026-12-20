"""Inspect public HL-LHC v1.5 lattice properties relevant to horizontal orbit correction."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

try:
    from .xsuite_win_compat import enable_xsuite_windows_compat, kernel_build_dir
except ImportError:
    from xsuite_win_compat import enable_xsuite_windows_compat, kernel_build_dir

DEFAULT_LATTICE_PATH = Path("data/hllhc15_thick/lhc_thick_with_knobs.json")


def inspect_lattice(lattice_path: Path = DEFAULT_LATTICE_PATH) -> None:
    lattice_path = Path(lattice_path)
    if not lattice_path.exists():
        raise FileNotFoundError(
            f"HL-LHC lattice file not found at '{lattice_path}'. "
            "Run `python scripts/fetch_hllhc_lattice.py` first."
        )

    enable_xsuite_windows_compat()
    import xtrack as xt

    line = xt.load(lattice_path)
    tt = line.get_table()

    tt_monitors = tt.rows["bpm.*"].rows[".*(?<!_entry)$"].rows[".*(?<!_exit)$"]
    tt_h_corr = tt.rows["mcb.*"].rows[r".*h\..*"]
    line.steering_monitors_x = tt_monitors.name
    line.steering_correctors_x = tt_h_corr.name

    with kernel_build_dir():
        line.build_tracker()

    print("line.corrector_limits_x:", line.corrector_limits_x)
    print("p0c [eV]:", float(line.particle_ref.p0c[0]))

    prefixes: dict[str, int] = {}
    etypes: dict[str, int] = {}
    for name in tt_h_corr.name:
        pref = name.split(".")[0]
        prefixes[pref] = prefixes.get(pref, 0) + 1
        et = type(line[name]).__name__
        etypes[et] = etypes.get(et, 0) + 1
    print("H-corrector prefixes:", prefixes)
    print("H-corrector element types:", etypes)

    tw_ref_4d = line.twiss4d()
    tw_ref_6d = line.twiss(only_orbit=True)
    idx_mon = tw_ref_4d.rows.indices[tt_monitors.name]
    print(
        "Unperturbed tw_ref_4d x at monitors: rms=",
        float(np.sqrt(np.mean(tw_ref_4d.x[idx_mon] ** 2))),
        "peak=",
        float(np.max(np.abs(tw_ref_4d.x[idx_mon]))),
    )
    print(
        "Unperturbed tw_ref_6d(only_orbit) x at monitors: rms=",
        float(np.sqrt(np.mean(tw_ref_6d.x[idx_mon] ** 2))),
        "peak=",
        float(np.max(np.abs(tw_ref_6d.x[idx_mon]))),
    )

    corr = line.correct_trajectory(
        twiss_table=tw_ref_4d,
        monitor_names_x=tt_monitors.name,
        corrector_names_x=tt_h_corr.name,
        run=False,
    )
    Rx = np.asarray(corr.x_correction.response_matrix, dtype=float)
    sv = np.linalg.svd(Rx, compute_uv=False)
    col_norms = np.linalg.norm(Rx, axis=0)
    print(
        f"Rx shape={Rx.shape}, sv_max={sv[0]:.4g}, sv_min={sv[-1]:.4g}, "
        f"cond={sv[0]/sv[-1]:.4g}, col_norm min={col_norms.min():.3f}, max={col_norms.max():.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect HL-LHC v1.5 horizontal BPMs, correctors, and linear response matrix."
    )
    parser.add_argument(
        "--lattice",
        type=Path,
        default=DEFAULT_LATTICE_PATH,
        help="Path to lhc_thick_with_knobs.json",
    )
    args = parser.parse_args()
    inspect_lattice(args.lattice)


if __name__ == "__main__":
    main()

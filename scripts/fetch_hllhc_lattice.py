"""Download and verify the pinned public HL-LHC v1.5 thick lattice from xsuite/xtrack v0.112.0."""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

UPSTREAM_TAG = "v0.112.0"
LATTICE_URL = (
    f"https://raw.githubusercontent.com/xsuite/xtrack/{UPSTREAM_TAG}/"
    "test_data/hllhc15_thick/lhc_thick_with_knobs.json"
)
EXPECTED_SHA256 = "448f73b8cd43be412760157225e08f91a536b1afa38fb18e3a315f8d7d05d674"
DEFAULT_DEST = Path("data/hllhc15_thick/lhc_thick_with_knobs.json")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_lattice(dest: Path = DEFAULT_DEST, force: bool = False) -> Path:
    dest = Path(dest)
    if dest.exists() and not force:
        actual = sha256_file(dest)
        if actual.lower() != EXPECTED_SHA256.lower():
            raise ValueError(
                f"Existing file at {dest} failed SHA-256 verification "
                f"(expected {EXPECTED_SHA256}, got {actual}). Pass --force to re-download."
            )
        print(f"Verified existing lattice at {dest} (SHA-256 OK).")
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(".json.part")
    print(f"Downloading {LATTICE_URL} -> {dest} ...")
    urllib.request.urlretrieve(LATTICE_URL, tmp_path)

    actual = sha256_file(tmp_path)
    if actual.lower() != EXPECTED_SHA256.lower():
        tmp_path.unlink(missing_ok=True)
        raise ValueError(
            f"Downloaded file failed SHA-256 verification "
            f"(expected {EXPECTED_SHA256}, got {actual})."
        )

    tmp_path.replace(dest)
    print(f"Saved and verified {dest} (SHA-256: {actual}).")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch the public HL-LHC v1.5 lattice pinned to xsuite/xtrack v0.112.0."
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=DEFAULT_DEST,
        help="Destination path for lhc_thick_with_knobs.json",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if the destination file already exists",
    )
    args = parser.parse_args()
    fetch_lattice(dest=args.dest, force=args.force)


if __name__ == "__main__":
    main()

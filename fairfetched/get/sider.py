"""SIDER (Side Effect Resource). Its URLs carry no version, so a download raises if its
files differ from ``checksums/sider.json``. If SIDER changed them, recheck every count
derived from them, run ``python -m fairfetched.get.sider`` and commit the result.
"""

import logging as lg
from functools import partial
from pathlib import Path

import polars as pl

from fairfetched.utils import BASE_DIR, checksums, ensure_known_version, raw
from fairfetched.utils.polars import null_empty_strings

_lg = lg.getLogger(__name__)

SIDER_DIR = BASE_DIR / "sider"
_CHECKSUMS_PATH = Path(__file__).parent / "checksums" / "sider.json"

_BASE_URL = "https://sideeffects.embl.de/media/download/"


_FILES = {
    "meddra_freq": "meddra_freq.tsv.gz",
    "meddra_all_se": "meddra_all_se.tsv.gz",
    "meddra": "meddra.tsv.gz",
    "drug_names": "drug_names.tsv",
    "readme": "README",  # for column names
}


_COLUMNS: dict[str, list[str]] = {
    "meddra_freq": [
        "stitch_flat",
        "stitch_stereo",
        "umls_label",
        "placebo",
        "freq_desc",
        "lower",
        "upper",
        "term_type",
        "umls_meddra",
        "term_name",
    ],
    "meddra_all_se": [
        "stitch_flat",
        "stitch_stereo",
        "umls_label",
        "term_type",
        "umls_meddra",
        "term_name",
    ],
    "meddra": ["umls_id", "term_type", "meddra_id", "term_name"],  # reordered
    "drug_names": ["stitch_flat", "drug_name"],
}

# not versioned officially, but generally called 4.1
SIDER_VERSIONS: dict[str, dict[str, str]] = {
    "4.1": {name: _BASE_URL + fname for name, fname in _FILES.items()}
}


def available_versions() -> tuple[str, ...]:
    return tuple(SIDER_VERSIONS.keys())


def latest() -> str:
    return available_versions()[-1]


def source_urls(version: str) -> dict[str, str]:
    return SIDER_VERSIONS[ensure_known_version(version, SIDER_VERSIONS)]


def update_checksums(version: str) -> dict:
    """Make SIDER's current files the expected ones. Run by hand, then commit."""
    raw_paths = ensure_raw_files(version, force=True, verify=False)
    return checksums.write(raw_paths, _CHECKSUMS_PATH, sider_version=version)


# -- fetch / consolidate / view ---------------------------------------------


def ensure_raw_files(
    version: str,
    raw_dir: Path | str | None = None,
    force: bool = False,
    verify: bool = True,
) -> dict[str, Path]:
    """Download each raw file under its original name; skip if already present."""
    return raw.ensure_raw_files(
        source_urls(version),
        Path(raw_dir or SIDER_DIR / str(version) / "raw"),
        force,
        checksums_path=_CHECKSUMS_PATH if verify else None,
    )


def ensure_parquet_tables(
    raw_paths: dict[str, Path], table_dir: Path | str | None = None, force: bool = False
) -> dict[str, Path]:
    """Consolidate each raw file into a Parquet table, untouched: README columns,
    original values. Cleaning happens later, on scan."""
    scan_kwargs = {
        name: {
            "has_header": False,
            "new_columns": cols,
            # SIDER's term names carry unescaped double quotes ('"Ventilation"
            # pneumonitis'), so quote parsing has to be off.
            "quote_char": None,
        }
        for name, cols in _COLUMNS.items()
    }
    return raw.ensure_parquet_tables(raw_paths, table_dir, force, scan_kwargs)


def stitch_id_to_cid(stitch_id: pl.Expr) -> pl.Expr:
    """STITCH compound id ('CID1########' / 'CID0########') -> PubChem CID.

    'CID100000085' -> 85 (carnitine). The digit after 'CID' is a flag
    (1 flattened, 0 stereo-specific), not part of the id.
    """
    return stitch_id.str.slice(4).cast(pl.Int64)


def _clean(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Null SIDER's empty-string placeholder; add ``pubchem_cid`` next to any
    STITCH id column. Applied lazily on scan, never written to Parquet."""
    cols = lf.collect_schema().names()
    lf = lf.pipe(null_empty_strings)
    if "stitch_flat" in cols:
        lf = lf.with_columns(pubchem_cid=stitch_id_to_cid(pl.col("stitch_flat")))
    return lf


cleanly_scan_parquet_tables = partial(raw.scan_parquets, clean=_clean)


def build_views(parquet_paths: dict[str, Path]) -> dict[str, pl.LazyFrame]:
    """Joined views over the cleaned tables.

    - ``drugs``: STITCH flat id -> generic drug name (``drug_names`` verbatim)
    - ``side_effects``: every drug-ADR pair (``meddra_all_se``) with the drug name
    - ``frequencies``: label-extracted frequencies (``meddra_freq``) with the drug
      name; ``placebo`` is null unless the row came from a placebo arm
    """
    lfs = cleanly_scan_parquet_tables(parquet_paths)
    drugs = lfs["drug_names"]
    named = drugs.select("stitch_flat", "drug_name")
    return {
        "drugs": drugs,
        "side_effects": lfs["meddra_all_se"].join(named, on="stitch_flat", how="left"),
        "frequencies": lfs["meddra_freq"].join(named, on="stitch_flat", how="left"),
    }


def help() -> None:
    print(build_views.__doc__)


if __name__ == "__main__":
    written = update_checksums(latest())
    for name, entry in written["files"].items():
        print(f"{name:14} {entry['bytes']:>12,} B  {entry['sha256'][:16]}..")
    print(f"\nwrote {_CHECKSUMS_PATH}")

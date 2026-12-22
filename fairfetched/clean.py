"""Delete cached fairfetched datasets, keeping the ones that cannot be downloaded again.

Walks only the dataset directories fairfetched owns under ``BASE_DIR`` -- never the whole
pystow home, which also holds ``_cache`` and other packages' data. A cached version is
*re-downloadable* when its module still lists it in ``available_versions()`` and it is not
licensed bring-your-own (DrugBank): rolling PubChem snapshots that upstream has moved past,
and licensed sources, are not, so deleting them loses bytes no download can restore.

``clear_cache()`` lists the plan and deletes nothing. ``clear_cache(delete=True)`` removes the
re-downloadable versions; ``force_protected=True`` also removes the unrecoverable ones.
Run from a shell as ``python -m fairfetched.clean [--delete] [--force-protected]``.
"""

import shutil
from dataclasses import dataclass
from pathlib import Path

from fairfetched.get.dataset import (
    Adrecs,
    AdrecsTarget,
    Chembl,
    Drugbank,
    Papyrus,
    PubchemBioassay,
    PubchemCompound,
    Sider,
    Toxcast,
    _Base,
)
from fairfetched.utils import BASE_DIR


@dataclass(frozen=True)
class CachedVersion:
    """row: one cached dataset version. name, version, dir, nbytes on disk, retrievable."""

    name: str
    version: str
    dir: Path
    nbytes: int
    retrievable: bool


def _dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _retrievable(cls: type[_Base], version: str) -> bool:
    """Whether this cached version can be fetched again. DrugBank is licensed
    bring-your-own (its ``available_versions`` lists releases but none auto-fetch), so it is
    never retrievable; otherwise a version is retrievable only while its module still offers
    it -- a rolling PubChem snapshot drops out of ``available_versions`` once upstream moves."""
    # ponytail: this tier rule is the open decision flagged for review.
    if cls is Drugbank:
        return False
    try:
        return str(version) in (str(v) for v in cls.module.available_versions())
    except Exception:  # noqa: BLE001  -- any upstream failure must protect, never false "safe"
        return False


def cached_versions(base_dir: Path | str = BASE_DIR) -> list[CachedVersion]:
    """Every cached version under the dataset dirs fairfetched owns in ``base_dir``."""
    datasets = (
        Chembl,
        Papyrus,
        Adrecs,
        AdrecsTarget,
        Sider,
        Toxcast,
        Drugbank,
        PubchemBioassay,
        PubchemCompound,
    )
    base = Path(base_dir)
    found = []
    for cls in datasets:
        root = base / cls.module.__name__.split(".")[-1]
        for version in cls.local_versions(root):
            directory = root / version
            found.append(
                CachedVersion(
                    name=root.name,
                    version=version,
                    dir=directory,
                    nbytes=_dir_bytes(directory),
                    retrievable=_retrievable(cls, version),
                )
            )
    return found


def clear_cache(
    base_dir: Path | str = BASE_DIR,
    *,
    delete: bool = False,
    force_protected: bool = False,
) -> list[CachedVersion]:
    """List cached versions and, with ``delete=True``, remove the re-downloadable ones
    (and the protected ones too when ``force_protected``). Prints one line per version and
    returns the versions deleted, or -- when ``delete=False`` -- the ones that would be."""
    acted = []
    for v in cached_versions(base_dir):
        removable = v.retrievable or force_protected
        if delete and removable:
            action = "DELETE"
        elif removable:
            action = "would delete"
        else:
            action = "keep"
        tier = "re-downloadable" if v.retrievable else "PROTECTED (not re-fetchable)"
        print(f"  [{action:>12}] {v.name}/{v.version}  {v.nbytes / 1e9:.2f} GB  {tier}")
        if removable:
            acted.append(v)
            if delete:
                shutil.rmtree(v.dir)
    return acted


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m fairfetched.clean",
        description="Delete cached fairfetched datasets (lists only, unless --delete).",
    )
    parser.add_argument(
        "--delete", action="store_true", help="actually delete (default: list only)"
    )
    parser.add_argument(
        "--force-protected",
        action="store_true",
        help="also delete versions that cannot be re-downloaded (licensed, rolling snapshots)",
    )
    args = parser.parse_args()
    clear_cache(delete=args.delete, force_protected=args.force_protected)


if __name__ == "__main__":
    main()

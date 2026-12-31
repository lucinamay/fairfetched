"""ADReCS-Target: drug targets implicated in adverse drug reactions.
Needs ``fairfetched[adrecs]`` to read ``.xlsx``.
"""

import logging as lg
from pathlib import Path

import polars as pl

from fairfetched.get import adrecs
from fairfetched.utils import BASE_DIR, ensure_known_version, raw

_lg = lg.getLogger(__name__)

ADRECS_TARGET_DIR = BASE_DIR / "adrecs_target"

_BASE_URL = "https://www.bio-add.org/ADReCS-Target/files/download/"

# 'drug' first: the others reference drugs only by name.
_FILES = {
    "drug": "ALLDRUG_INFO.xlsx",
    "protein": "ADReCS_Target_INFO.xlsx",
    "gene": "ADRAlert_LINCS_Gene_inf.xlsx",
    "genetic_variation": "SNP_Variation_INFO.xlsx",
    "adr": "ALLTOXI_INFO.xlsx",
    "adr_all_associations": "threeLever.txt",
    "adr_protein": "P_D_A.xlsx",
    "adr_gene": "ADRAlert2GENE2ID.xlsx",
    "adr_drug": "V_D_A.xlsx",
}

# threeLever.txt ships with no header row; columns per the ADReCS-Target docs.
_THREELEVER_COLUMNS = [
    "adr_hierarchical",
    "adr_term",
    "drug_name",
    "uniprot_ac",
    "grade",  # GA/GB/GC, GC most common; meaning undocumented upstream
]

# The release is unversioned; a single pseudo-version keeps the module API
# identical to get.chembl / get.papyrus.
ADRECS_TARGET_VERSIONS: dict[str, dict[str, str]] = {
    "1.0": {name: _BASE_URL + fname for name, fname in _FILES.items()}
}


def available_versions() -> tuple[str, ...]:
    return tuple(ADRECS_TARGET_VERSIONS.keys())


def latest() -> str:
    return available_versions()[-1]


def source_urls(version: str) -> dict[str, str]:
    return ADRECS_TARGET_VERSIONS[ensure_known_version(version, ADRECS_TARGET_VERSIONS)]


def ensure_raw_files(
    version: str, raw_dir: Path | str | None = None, force: bool = False
) -> dict[str, Path]:
    """Download each raw file under its original name; skip if already present."""
    raw_dir = Path(raw_dir or ADRECS_TARGET_DIR / str(version) / "raw")
    return raw.ensure_raw_files(source_urls(version), raw_dir, force)


def ensure_parquet_tables(
    raw_paths: dict[str, Path], table_dir: Path | str | None = None, force: bool = False
) -> dict[str, Path]:
    """ponytail: xlsx first sheet only; ALLTOXI_INFO's extra sheets are dropped."""
    scan_kwargs = {
        "adr_all_associations": {
            "separator": "#",
            "has_header": False,
            "new_columns": _THREELEVER_COLUMNS,
        }
    }
    return raw.ensure_parquet_tables(raw_paths, table_dir, force, scan_kwargs)


def cleanly_scan_parquet_tables(
    parquet_paths: dict[str, Path],
) -> dict[str, pl.LazyFrame]:
    """The cleaned tables. ``adr_gene`` ships with the headers of ``adr_id``
    (``BADD_A00960``) and ``adr_hierarchical`` (``01.01.01``) swapped; undone here."""
    lfs = raw.scan_parquets(parquet_paths, clean=adrecs._clean)
    swap = {"adr_id": "adr_hierarchical", "adr_hierarchical": "adr_id"}
    return {**lfs, "adr_gene": lfs["adr_gene"].rename(swap)}


def build_views(parquet_paths: dict[str, Path]) -> dict[str, pl.LazyFrame]:
    """Joined views over the cleaned tables.

    - ``proteins``: ADReCS target proteins with their gene annotation
    - ``drug_adr_protein``: one row per drug-protein-ADR triple (``P_D_A``), with
      protein detail (on ``rid`` and ``uniprot_ac``) and the toxicity detail, organism
      and data source of its target record (on ``rid``)
    - ``drug_adr_gene``: one row per drug-gene-ADR triple (``ADRAlert2GENE2ID``), with
      gene detail (on ``gene_id``)
    """
    lfs = cleanly_scan_parquet_tables(parquet_paths)
    gene = lfs["gene"]
    # a few accessions carry stray whitespace in one of the two tables
    uniprot_ac = pl.col("uniprot_ac").str.strip_chars()
    # one protein is listed twice, with two versions of its description
    protein = (
        lfs["protein"]
        .with_columns(uniprot_ac)
        .unique(["rid", "uniprot_ac"], keep="first", maintain_order=True)
    )
    record = lfs["adr"].select("rid", "toxicity_detail", "organism", "data_source")
    return {
        "proteins": lfs["protein"].join(gene, on="gene_id", how="left", validate="m:1"),
        "drug_adr_protein": (
            lfs["adr_protein"]
            .with_columns(uniprot_ac)
            .join(protein, on=["rid", "uniprot_ac"], how="left", validate="m:1")
            .join(record.unique(), on="rid", how="left", validate="m:1")
        ),
        "drug_adr_gene": lfs["adr_gene"].join(
            gene, on="gene_id", how="left", validate="m:1"
        ),
    }


def help() -> None:
    print(build_views.__doc__)

"""FDA/NCATS GSRS, the public UNII register: one gzipped NDJSON dump per release, one
substance per line, no published checksum."""

import gzip
import re
import urllib.error
import urllib.request
from functools import partial
from pathlib import Path

import polars as pl

from fairfetched.utils import BASE_DIR, ensure_url, manifest, raw
from fairfetched.utils.polars import collapse_names

GSRS_DIR = BASE_DIR / "gsrs"
_BASE_URL = "https://gsrs.ncats.nih.gov/"


def _listed_versions() -> list[str]:
    """Release dates in the GSRS web app's script, newest first."""

    def read(url: str) -> str:
        with urllib.request.urlopen(url) as resp:
            return resp.read().decode()

    script = re.findall(r'src="(main\.[0-9a-f]+\.js)"', read(_BASE_URL))
    if len(script) != 1:
        raise ValueError(f"expected 1 main script on {_BASE_URL}, got {script}")
    dates = re.findall(
        r'"dump-public-(\d{4}-\d{2}-\d{2})\.gsrs"', read(_BASE_URL + script[0])
    )
    return sorted(set(dates), reverse=True)


def available_versions() -> tuple[str, ...]:
    """Releases that can be downloaded, oldest first. GSRS lists every release since
    2019 but has removed the older files, so stop at the first missing one."""
    served = []
    for version in _listed_versions():
        url = source_urls(version)["substance"]
        try:
            urllib.request.urlopen(urllib.request.Request(url, method="HEAD")).close()
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            break
        served.append(version)
    return tuple(reversed(served))


def latest() -> str:
    return _listed_versions()[0]


def source_urls(version: str) -> dict[str, str]:
    return {"substance": f"{_BASE_URL}assets/downloads/dump-public-{version}.gsrs"}


# -- fetch / consolidate / view ---------------------------------------------


def _check_gzip(path: Path) -> None:
    """GSRS sends no Content-Length, so only the gzip trailer shows a truncated download."""
    try:
        with gzip.open(path, "rb") as fh:
            while fh.read(1 << 24):
                pass
    except (EOFError, gzip.BadGzipFile) as e:
        path.unlink()
        raise OSError(f"incomplete download removed: {path}; retry") from e


def ensure_raw_files(
    version: str, raw_dir: Path | str | None = None, force: bool = False
) -> dict[str, Path]:
    """Download the dump, or check that the one on disk is unchanged."""
    version = str(version)
    raw_dir = Path(raw_dir or GSRS_DIR / version / "raw")
    url = source_urls(version)["substance"]
    manifest_path = raw_dir / "_manifest.json"
    paths = {"substance": ensure_url(url, raw_dir / url.split("/")[-1], force=force)}
    if force or not manifest_path.exists():
        _check_gzip(paths["substance"])
    manifest.write_or_verify(paths, manifest_path, version=version)
    return paths


def ensure_parquet_tables(
    raw_paths: dict[str, Path], table_dir: Path | str | None = None
) -> dict[str, Path]:
    """``substance``: one row per substance, every field of the dump, nested as in
    the JSON. The schema is inferred from all records, so no late field is lost."""
    return raw.ensure_parquet_tables(
        raw_paths,
        table_dir,
        scanner=lambda _, path: pl.scan_ndjson(path, infer_schema_length=None),
    )


def _clean(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Null empty strings in top-level String columns. Applied on scan."""
    return lf.with_columns(pl.col(pl.String).replace({"": None}))


cleanly_scan_parquet_tables = partial(raw.scan_parquets, clean=_clean)


def _primary_codes(system: str, pattern: str) -> pl.Expr:
    """List of a substance's PRIMARY codes in ``system`` matching ``pattern``."""
    code = pl.element().struct
    return (
        pl.col("codes")
        .list.eval(
            code.field("code").filter(
                (code.field("codeSystem").str.to_uppercase() == system)
                & (code.field("type") == "PRIMARY")
                & code.field("code").str.contains(pattern)
            )
        )
        .list.unique()
        .list.sort()
    )


def build_views(parquet_paths: dict[str, Path]) -> dict[str, pl.LazyFrame]:
    """Flat views over the nested ``substance`` table.

    - ``substances``: one row per substance; ``uuid`` is the key, since records that
      are not approved have no ``unii``. ``chembl_id``, ``drugbank_id`` and
      ``ncit_code`` are lists, because one substance can carry several.
      ``drugbank_id`` holds drug ids (``DB#####``), not ``DBSALT``/``DBMET`` ids
    - ``names``: one row per substance x ``name_lower``, with the ``substances``
      identifiers (:func:`fairfetched.utils.polars.collapse_names`). A source tag
      such as ``[INN]`` or ``[WHO-DD]`` is removed from ``name_lower``, not ``name``
    - ``relationships``: one row per link as GSRS directs it, e.g.
      ``SALT/SOLVATE->PARENT``, ``ACTIVE MOIETY``, ``METABOLITE->PARENT``
    """
    substance = cleanly_scan_parquet_tables(parquet_paths)["substance"]
    entry = pl.element().struct
    substances = substance.select(
        "uuid",
        unii="approvalID",
        preferred_name=pl.col("names")
        .list.eval(entry.field("name").filter(entry.field("displayName")))
        .list.first(),
        substance_class="substanceClass",
        status="status",
        smiles=pl.col("structure").struct.field("smiles"),
        chembl_id=_primary_codes("CHEMBL", r"^CHEMBL\d+$"),
        drugbank_id=_primary_codes("DRUG BANK", r"^DB\d{5}$"),
        ncit_code=_primary_codes("NCI_THESAURUS", r"^C\d+$"),
    )

    kind = pl.col("type")
    tag = r"\s+\[[A-Z][A-Z .:-]*\]\s*$"  # systematic names end in real brackets
    orgs = pl.col("nameOrgs").list.eval(pl.element().struct.field("nameOrg"))
    names = (
        substance.select("uuid", "names")
        .explode("names")
        .drop_nulls("names")
        .select(
            "uuid",
            pl.col("names").struct.field("name", "type", "nameOrgs", "displayName"),
        )
        .select(
            "uuid",
            "name",
            name_lower=pl.when(kind == "sys")
            .then("name")
            .otherwise(pl.col("name").str.replace(tag, "")),
            name_type=pl.when(
                orgs.list.contains("INN") | pl.col("name").str.ends_with("[INN]")
            )
            .then(pl.lit("INN"))
            .when(orgs.list.contains("USAN") | pl.col("name").str.ends_with("[USAN]"))
            .then(pl.lit("USAN"))
            .when(kind == "cd")
            .then(pl.lit("research_code"))
            .when(kind == "bn")
            .then(pl.lit("brand"))
            .when(pl.col("displayName"))
            .then(pl.lit("preferred"))
            .when(kind == "sys")
            .then(pl.lit("systematic"))
            .otherwise(pl.lit("synonym")),
            is_preferred="displayName",
        )
        .pipe(collapse_names, "uuid")
        .join(
            substances.select(
                "uuid", "unii", "chembl_id", "drugbank_id", "ncit_code", "status"
            ),
            on="uuid",
            how="left",
        )
    )

    link = pl.col("relationships").struct
    related = link.field("relatedSubstance").struct
    relationships = (
        substance.select("uuid", "relationships")
        .explode("relationships")
        .drop_nulls("relationships")
        .select(
            "uuid",
            relationship=link.field("type"),
            related_uuid=related.field("refuuid"),
            related_unii=related.field("approvalID"),
            related_name=related.field("refPname"),
            interaction_type=link.field("interactionType"),
            qualification=link.field("qualification"),
            comments=link.field("comments"),
        )
        .join(
            substances.select("uuid", "unii", "preferred_name"), on="uuid", how="left"
        )
    )
    return {"substances": substances, "names": names, "relationships": relationships}


def help() -> None:
    print(build_views.__doc__)

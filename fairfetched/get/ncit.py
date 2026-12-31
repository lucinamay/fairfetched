"""NCI Thesaurus (NCIt), from the OWL release: the flat file has neither term types nor
UNIIs. No published checksum."""

import json
import re
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterator
from functools import partial
from pathlib import Path

import polars as pl

from fairfetched.utils import (
    BASE_DIR,
    checksums,
    ensure_known_version,
    ensure_url,
    raw,
    read_url,
)
from fairfetched.utils.polars import collapse_names

NCIT_DIR = BASE_DIR / "ncit"
_BASE_URL = "https://evs.nci.nih.gov/ftp1/"

_NCIT = "http://ncicb.nci.nih.gov/xml/owl/EVS/Thesaurus.owl#"
_OWL = "http://www.w3.org/2002/07/owl#"
_RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"


def _read_json(path: str) -> dict:
    return json.loads(read_url(_BASE_URL + path))


def _subfolders(folder: str) -> list[str]:
    listing = _read_json(f"folder?folder=NCI_Thesaurus/{folder}/")
    return [p["Prefix"] for p in listing.get("CommonPrefixes") or []]


def available_versions() -> tuple[str, ...]:
    """Releases in the NCIt archive, oldest first. Those of past years sit in one
    folder per year; releases from before the OWL2 format may have no usable file."""
    folders = _subfolders("archive")
    for year in [f for f in folders if re.search(r"/\d{4}/$", f)]:
        folders += _subfolders("archive/" + year.split("/")[-2])
    found = (re.search(r"/(\d\d\.\d\d[a-z])_Release/$", f) for f in folders)
    return tuple(sorted(m[1] for m in found if m))


def latest() -> str:
    return _read_json("thesaurus-latest")["version"]


def source_urls(version: str) -> dict[str, str]:
    """Looked up in the archive listing: a release moves to its year's folder later,
    and the server answers a wrong path with an HTML page and status 200."""
    file = f"Thesaurus_{version}.OWL.zip"
    for folder in ("archive", f"archive/20{version[:2]}"):
        key = f"NCI_Thesaurus/{folder}/{version}_Release/"
        listing = _read_json(f"folder?folder={key}")
        if any(f["Key"] == key + file for f in listing.get("Contents") or []):
            return {"thesaurus": _BASE_URL + key + file}
    ensure_known_version(version, available_versions())
    raise ValueError(f"the NCIt archive has no {file}")


# -- fetch / consolidate / view ---------------------------------------------


def ensure_raw_files(
    version: str, raw_dir: Path | str | None = None, force: bool = False
) -> dict[str, Path]:
    """Download the OWL zip, or check that the one on disk is unchanged."""
    version = str(version)
    raw_dir = Path(raw_dir or NCIT_DIR / version / "raw")
    checksums_path = checksums.local_path(raw_dir)
    path = raw_dir / f"Thesaurus_{version}.OWL.zip"
    if force or not path.exists():
        check = partial(
            checksums.verify_download,
            name="thesaurus",
            checksums_path=checksums_path,
            version=version,
        )
        ensure_url(source_urls(version)["thesaurus"], path, force=force, check=check)
    paths = {"thesaurus": path}
    checksums.write_or_verify(paths, checksums_path, version=version)
    return paths


def _iter_elements(path: Path) -> Iterator[ET.Element]:
    """Each child of the ``rdf:RDF`` root, cleared after use."""
    with zipfile.ZipFile(path) as zf, zf.open("Thesaurus.owl") as fh:
        events = ET.iterparse(fh, events=("start", "end"))
        _, root = next(events)
        depth = 0
        for event, elem in events:
            depth += 1 if event == "start" else -1
            if event == "end" and depth == 0:
                yield elem
                root.clear()


def _tag_to_iri(tag: str) -> str:
    """ElementTree's ``{namespace#}local`` -> ``namespace#local``, the IRI (web address
    used as an identifier) that names it in OWL."""
    return tag[1:].replace("}", "", 1)


def _split_child(child: ET.Element) -> tuple[str, str | None, str | None, str | None]:
    """(property, value, resource, datatype) of one property element; raises on an
    attribute that would otherwise be lost."""
    resource, datatype = f"{{{_RDF}}}resource", f"{{{_RDF}}}datatype"
    if unknown := child.attrib.keys() - {resource, datatype}:
        raise ValueError(f"unexpected attributes {unknown} on {child.tag}")
    value = None if len(child) else child.text
    return _tag_to_iri(child.tag), value, child.get(resource), child.get(datatype)


def _property_rows(elem: ET.Element) -> Iterator[tuple]:
    """row: one property of ``elem``, none for an axiom. Clears the ``tail`` of each
    child, which ``ET.tostring`` would otherwise add to ``xml``."""
    if elem.tag == f"{{{_OWL}}}Axiom":
        return
    entity = (_tag_to_iri(elem.tag), elem.attrib[f"{{{_RDF}}}about"])
    for child in elem:
        child.tail = None
        xml = ET.tostring(child, encoding="unicode") if len(child) else None
        yield *entity, *_split_child(child), xml
    if len(elem) == 0:  # a bare declaration
        yield *entity, None, None, None, None, None


def _axiom_rows(elem: ET.Element) -> Iterator[tuple]:
    """row: the axiom ``elem``, none for any other element."""
    if elem.tag != f"{{{_OWL}}}Axiom":
        return
    if any(len(child) for child in elem):
        raise ValueError("unexpected nested element in an owl:Axiom")
    children = [_split_child(child) for child in elem]
    annotated = {
        p: value or resource
        for p, value, resource, _ in children
        if p.startswith(_OWL + "annotated")
    }
    yield (
        *(annotated[f"{_OWL}annotated{x}"] for x in ("Source", "Property", "Target")),
        [
            {"property": p, "value": value, "resource": resource, "datatype": datatype}
            for p, value, resource, datatype in children
            if p not in annotated
        ],
    )


def _scan_owl(table: str, path: Path) -> pl.LazyFrame:
    text = pl.String()
    schema: dict[str, pl.DataType]
    if table == "property":
        rows_of = _property_rows
        cols = "kind", "entity", "property", "value", "resource", "datatype", "xml"
        schema = dict.fromkeys(cols, text)
    else:
        rows_of = _axiom_rows
        qualifier = "property", "value", "resource", "datatype"
        schema = {
            **dict.fromkeys(("source", "property", "target"), text),
            "qualifiers": pl.List(pl.Struct([pl.Field(q, text) for q in qualifier])),
        }
    frames, rows = [], []
    for elem in _iter_elements(path):
        rows += rows_of(elem)
        if len(rows) > 200_000:
            frames.append(pl.DataFrame(rows, schema=schema, orient="row"))
            rows = []
    frames.append(pl.DataFrame(rows, schema=schema, orient="row"))
    return pl.concat(frames).lazy()


def ensure_parquet_tables(
    raw_paths: dict[str, Path], table_dir: Path | str | None = None, force: bool = False
) -> dict[str, Path]:
    """Every element of the OWL file, with IRIs and values verbatim, in two tables.

    - ``property``: one row per property of an entity (``kind``: class, annotation
      property, ...). It holds a literal ``value``, a ``resource`` IRI, or, for a
      nested class expression, its ``xml``
    - ``axiom``: one row per ``owl:Axiom``, which annotates one property value of
      ``source``, e.g. a synonym's term type and source in ``qualifiers``
    """
    # ponytail: parses the file once per table (~25 s each); share one pass if it matters
    return raw.ensure_parquet_tables(
        dict.fromkeys(("property", "axiom"), raw_paths["thesaurus"]),
        table_dir,
        force,
        scanner=_scan_owl,
    )


cleanly_scan_parquet_tables = raw.scan_parquets


def _code(col: str) -> pl.Expr:
    """``...Thesaurus.owl#C106432`` -> ``C106432``"""
    return pl.col(col).str.split("#").list.last()


def build_views(parquet_paths: dict[str, Path]) -> dict[str, pl.LazyFrame]:
    """Flat views over the OWL tables, keyed by NCIt code.

    - ``concepts``: one row per concept; ``concept_status`` is null for a normal one
    - ``names``: one row per drug concept x ``name_lower``
      (:func:`fairfetched.utils.polars.collapse_names`). A drug concept has the
      semantic type Pharmacologic Substance, a UNII, or a code or brand name that is
      not a country code. NCIt has no ChEMBL or DrugBank ids: join ``Gsrs.view.substances`` on ``unii`` for those
    - ``relationships``: one row per link between concepts, with the relation's name,
      e.g. ``subClassOf``, ``Has_Target``, ``Has_Salt_Or_Ester_Form``. Links inside a
      class expression are listed singly, without its and/or structure (see
      ``property.xml``); ``equivalentClass`` marks the parent in such a definition
    """
    lfs = cleanly_scan_parquet_tables(parquet_paths)
    prop, is_class = lfs["property"], pl.col("kind") == _OWL + "Class"

    def values(code: str) -> pl.Expr:
        return pl.col("value").filter(property=_NCIT + code)

    concepts = (
        prop.filter(is_class)
        .group_by(ncit_code=_code("entity"))
        .agg(
            preferred_name=values("P108").first(),
            semantic_types=values("P106").sort(),
            unii=values("P319").first(),
            cas=values("P210").sort(),
            concept_status=values("P310").first(),
            definition=values("P97").first(),
        )
    )

    qualifier = pl.element().struct
    term_type = (
        pl.col("qualifiers")
        .list.eval(
            qualifier.field("value").filter(
                qualifier.field("property") == _NCIT + "P383"
            )
        )
        .list.first()
    )
    terms = (
        lfs["axiom"]
        .filter(property=_NCIT + "P90")
        .select(ncit_code=_code("source"), name="target", term_type=term_type)
    )
    has_code_or_brand = (
        terms.filter(pl.col("term_type").is_in(["CN", "BR", "FB"]))
        .select("ncit_code", has_code_or_brand=True)
        .unique()
    )
    semantic_types = pl.col("semantic_types").list
    drugs = (
        concepts.join(has_code_or_brand, on="ncit_code", how="left")
        .filter(
            semantic_types.contains("Pharmacologic Substance")
            | pl.col("unii").is_not_null()
            # country codes are typed CN too
            | (
                pl.col("has_code_or_brand")
                & ~semantic_types.contains("Geographic Area")
            )
        )
        .select("ncit_code", "preferred_name", "unii", "concept_status")
    )
    is_preferred = pl.col("name") == pl.col("preferred_name")
    names = (
        terms.join(drugs, on="ncit_code")
        .select(
            "ncit_code",
            "name",
            name_lower="name",
            name_type=pl.when(term_type="CN")
            .then(pl.lit("research_code"))
            .when(pl.col("term_type").is_in(["BR", "FB"]))  # US and foreign brand
            .then(pl.lit("brand"))
            .when(is_preferred)
            .then(pl.lit("preferred"))
            .when(term_type="SN")
            .then(pl.lit("systematic"))
            .otherwise(pl.lit("synonym")),
            is_preferred=is_preferred,
        )
        .pipe(collapse_names, "ncit_code")
        .join(drugs.drop("preferred_name"), on="ncit_code", how="left")
    )

    links = prop.filter(is_class).select(
        "property", "resource", "xml", ncit_code=_code("entity")
    )
    restriction = (
        r'onProperty rdf:resource="[^"]*" />\s*<\w+:someValuesFrom rdf:resource="[^"]*"'
    )
    iris = pl.col("xml").str.extract_all(r'resource="[^"]*"')
    iri = r'"([^"]*)"'
    relationships = (
        pl.concat(
            [
                links.drop_nulls("resource").select(
                    "ncit_code", relation="property", target="resource"
                ),
                links.drop_nulls("xml")
                .with_columns(pl.col("xml").str.extract_all(restriction))
                .explode("xml")
                .drop_nulls("xml")
                .select(
                    "ncit_code",
                    relation=iris.list.first().str.extract(iri),
                    target=iris.list.last().str.extract(iri),
                ),
                links.drop_nulls("xml")
                .with_columns(pl.col("xml").str.extract_all(r'rdf:about="[^"]*"'))
                .explode("xml")
                .drop_nulls("xml")
                .select(
                    "ncit_code",
                    relation="property",
                    target=pl.col("xml").str.extract(iri),
                ),
            ]
        )
        .join(
            prop.filter(property=_NCIT + "P108").select(
                relation="entity", relation_name="value"
            ),
            on="relation",
            how="left",
        )
        .select(
            "ncit_code",
            relation=pl.coalesce("relation_name", _code("relation")),
            related_code=_code("target"),
        )
        .join(
            concepts.select(related_code="ncit_code", related_name="preferred_name"),
            on="related_code",
            how="left",
        )
    )
    return {"concepts": concepts, "names": names, "relationships": relationships}


def help() -> None:
    print(build_views.__doc__)

"""NCIt source: a hand-written OWL file with the release's element shapes; no download."""

import zipfile

import polars as pl
import pytest

from fairfetched.get import ncit

_N = "http://ncicb.nci.nih.gov/xml/owl/EVS/Thesaurus.owl#"


def _synonym(code: str, name: str, term_type: str) -> str:
    return f"""<owl:Axiom>
        <owl:annotatedSource rdf:resource="{_N}{code}"/>
        <owl:annotatedProperty rdf:resource="{_N}P90"/>
        <owl:annotatedTarget>{name}</owl:annotatedTarget>
        <P383>{term_type}</P383>
        <P384>NCI</P384>
    </owl:Axiom>"""


_OWL_TEXT = f"""<?xml version="1.0"?>
<rdf:RDF xmlns="{_N}" xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
     xmlns:owl="http://www.w3.org/2002/07/owl#"
     xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#">
    <rdfs:Datatype rdf:about="{_N}bare"/>
    <owl:ObjectProperty rdf:about="{_N}R1"><P108>Has_Gene</P108></owl:ObjectProperty>
    <owl:Class rdf:about="{_N}C1">
        <rdfs:subClassOf rdf:resource="{_N}C2"/>
        <rdfs:subClassOf>
            <owl:Restriction>
                <owl:onProperty rdf:resource="{_N}R1"/>
                <owl:someValuesFrom rdf:resource="{_N}C3"/>
            </owl:Restriction>
        </rdfs:subClassOf>
        <P106>Pharmacologic Substance</P106>
        <P108>Drugumab</P108>
        <P319>UNII1</P319>
    </owl:Class>
    {_synonym("C1", "Drugumab", "PT")}
    {_synonym("C1", "DRUGUMAB", "SY")}
    {_synonym("C1", "AB-123", "CN")}
    {_synonym("C1", "Brandix", "BR")}
    <owl:Class rdf:about="{_N}C2"><P108>Agent</P108></owl:Class>
    {_synonym("C2", "Agent", "PT")}
    <owl:Class rdf:about="{_N}C3">
        <P108>Gene</P108>
        <owl:equivalentClass><owl:Class><owl:intersectionOf rdf:parseType="Collection">
            <rdf:Description rdf:about="{_N}C2"/>
        </owl:intersectionOf></owl:Class></owl:equivalentClass>
    </owl:Class>
    <owl:Class rdf:about="{_N}C4"><P106>Classification</P106><P108>Xylo</P108></owl:Class>
    {_synonym("C4", "XY-9", "CN")}
    <owl:Class rdf:about="{_N}C5"><P106>Geographic Area</P106></owl:Class>
    {_synonym("C5", "535", "CN")}
</rdf:RDF>"""


def _write_zip(path, text):
    path.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("Thesaurus.owl", text)
    return {"thesaurus": path}


@pytest.fixture
def tables(tmp_path):
    raw_paths = _write_zip(tmp_path / "raw" / "Thesaurus_00.01a.OWL.zip", _OWL_TEXT)
    return ncit.ensure_parquet_tables(raw_paths)


class TestTables:
    def test_every_element_is_kept(self, tables):
        prop = pl.read_parquet(tables["property"])
        assert prop.height == 13  # 1 bare declaration + 1 + 5 + 1 + 2 + 2 + 1 children
        assert prop["xml"].drop_nulls().len() == 2
        axiom = pl.read_parquet(tables["axiom"])
        assert axiom.height == 7
        assert axiom["qualifiers"][2].struct["value"].to_list() == ["CN", "NCI"]

    def test_unknown_attribute_raises(self, tmp_path):
        text = _OWL_TEXT.replace("<P319>", '<P319 xml:lang="en">')
        raw_paths = _write_zip(tmp_path / "raw" / "t.zip", text)
        with pytest.raises(ValueError, match="unexpected attributes"):
            ncit.ensure_parquet_tables(raw_paths)


class TestViews:
    def test_names_cover_drug_concepts_once_per_lowercased_name(self, tables):
        names = ncit.build_views(tables)["names"].collect()
        cols = "ncit_code", "name_lower", "name_type", "is_preferred", "unii"
        assert sorted(names.select(cols).rows()) == [
            ("C1", "ab-123", "research_code", False, "UNII1"),
            ("C1", "brandix", "brand", False, "UNII1"),
            ("C1", "drugumab", "preferred", True, "UNII1"),
            ("C4", "xy-9", "research_code", False, None),
        ]

    def test_relationships_cover_direct_and_nested_links(self, tables):
        links = ncit.build_views(tables)["relationships"].collect()
        assert sorted(links.rows()) == [
            ("C1", "Has_Gene", "C3", "Gene"),
            ("C1", "subClassOf", "C2", "Agent"),
            ("C3", "equivalentClass", "C2", "Agent"),
        ]


class TestSourceUrls:
    @pytest.mark.parametrize("folder", ["archive", "archive/2025"])
    def test_release_is_found_in_either_folder(self, monkeypatch, folder):
        key = f"NCI_Thesaurus/{folder}/25.12e_Release/Thesaurus_25.12e.OWL.zip"

        def listing(path):
            asked = path.removeprefix("folder?folder=")
            return {"Contents": [{"Key": key}]} if key.startswith(asked) else {}

        monkeypatch.setattr(ncit, "_read_json", listing)
        assert ncit.source_urls("25.12e")["thesaurus"].endswith(key)
        with pytest.raises(ValueError, match="unknown version '25.12z'"):
            ncit.source_urls("25.12z")

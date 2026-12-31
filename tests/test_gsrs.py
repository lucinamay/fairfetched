"""GSRS source: hand-written two-substance dump; no download."""

import gzip
import json
from unittest.mock import MagicMock

import polars as pl
import pytest

from fairfetched.get import gsrs


def _name(name, type="cn", orgs=(), display=False):
    return {
        "uuid": f"uuid of {name}",  # every nested entry has its own
        "name": name,
        "type": type,
        "nameOrgs": [{"nameOrg": o} for o in orgs],
        "displayName": display,
    }


def _code(system, code, type="PRIMARY"):
    return {"codeSystem": system, "code": code, "type": type}


_RECORDS = [
    {
        "uuid": "u1",
        "approvalID": "UNII1",
        "substanceClass": "chemical",
        "status": "approved",
        "structure": {"smiles": "CC"},
        "names": [
            _name("DRUGINIB", "of", ["USAN", "INN"], display=True),
            _name("druginib  [INN]"),
            _name("DRUGINIB [JAN]"),
            _name("ONLY TAGGED [WHO-DD]"),
            _name("AB-123", "cd"),
            _name("Brandix", "bn"),
            _name("1,1'-BIS [BENZENE]", "sys"),
        ],
        "codes": [
            _code("ChEMBL", "CHEMBL2"),
            _code("CHEMBL", "CHEMBL1"),
            _code("ChEMBL", "123"),
            _code("DRUG BANK", "DB00001"),
            _code("DRUG BANK", "DBSALT000001"),
            _code("NCI_THESAURUS", "C1"),
            _code("NCI_THESAURUS", "C999", "CONCEPT"),
        ],
        "relationships": [],
    },
    {
        "uuid": "u2",
        "substanceClass": "chemical",
        "status": "pending",
        "names": [_name("DRUGINIB MESYLATE", display=True)],
        "codes": [],
        "relationships": [
            {
                "type": "SALT/SOLVATE->PARENT",
                "relatedSubstance": {
                    "refuuid": "u1",
                    "approvalID": "UNII1",
                    "refPname": "DRUGINIB",
                },
                "interactionType": "ionic",
                "qualification": "",
                "comments": "late field",
            }
        ],
        "onlyHere": {"nested": [1, 2]},
    },
]


@pytest.fixture
def dump(tmp_path):
    path = tmp_path / "raw" / "dump-public-2000-01-01.gsrs"
    path.parent.mkdir()
    # GSRS starts every line with two tabs
    path.write_bytes(
        gzip.compress("".join(f"\t\t{json.dumps(r)}\n" for r in _RECORDS).encode())
    )
    return path


@pytest.fixture
def views(dump):
    return gsrs.build_views(gsrs.ensure_parquet_tables({"substance": dump}))


def test_versions_are_read_from_the_web_app(monkeypatch):
    script = '"dump-public-2026-08-06.gsrs","dump-public-2019-04-03.gsrs"'
    pages = {
        gsrs._BASE_URL: '<script src="main.0a1b.js">',
        gsrs._BASE_URL + "main.0a1b.js": script,
    }
    monkeypatch.setattr(gsrs, "read_url", pages.__getitem__)
    assert gsrs.available_versions() == ("2019-04-03", "2026-08-06")
    assert gsrs.latest() == "2026-08-06"


class TestTable:
    def test_every_field_is_kept(self, dump):
        out = gsrs.ensure_parquet_tables({"substance": dump})
        df = pl.read_parquet(out["substance"])
        assert set(df.columns) == {k for r in _RECORDS for k in r}
        assert df["onlyHere"].to_list() == [None, {"nested": [1, 2]}]
        assert df["codes"].list.len().to_list() == [7, 0]


class TestViews:
    def test_names_have_one_row_per_lowercased_untagged_name(self, views):
        names = views["names"].filter(uuid="u1").sort("name_lower").collect()
        assert dict(names.select("name_lower", "name_type").rows()) == {
            "druginib": "INN",
            "only tagged": "synonym",
            "ab-123": "research_code",
            "brandix": "brand",
            "1,1'-bis [benzene]": "systematic",
        }
        assert names.height == 5
        assert names.filter("is_preferred")["name_lower"].to_list() == ["druginib"]

    def test_names_carry_primary_drug_ids_only(self, views):
        row = views["names"].filter(name_lower="ab-123").collect().row(0, named=True)
        assert row["unii"] == "UNII1"
        assert row["chembl_id"] == ["CHEMBL1", "CHEMBL2"]
        assert row["drugbank_id"] == ["DB00001"]
        assert row["ncit_code"] == ["C1"]

    def test_salt_links_to_its_parent(self, views):
        row = views["relationships"].collect().row(0, named=True)
        assert (row["preferred_name"], row["relationship"], row["related_name"]) == (
            "DRUGINIB MESYLATE",
            "SALT/SOLVATE->PARENT",
            "DRUGINIB",
        )
        assert (row["unii"], row["related_unii"]) == (None, "UNII1")


class TestRawFiles:
    def test_changed_file_raises_on_reopening(self, dump):
        paths = gsrs.ensure_raw_files("2000-01-01", dump.parent)
        recorded = json.loads((dump.parent / "_checksums.json").read_text())
        assert recorded["checksum_source"] == "local"
        assert gsrs.ensure_raw_files("2000-01-01", dump.parent) == paths
        dump.write_bytes(gzip.compress(b"other"))
        with pytest.raises(ValueError, match="restore the original files"):
            gsrs.ensure_raw_files("2000-01-01", dump.parent)

    def test_truncated_download_is_refused(self, dump, tmp_path, monkeypatch):
        response = MagicMock()
        response.__enter__.return_value.getheader.return_value = None
        response.__enter__.return_value.read.side_effect = [
            dump.read_bytes()[:-20],
            b"",
        ]
        monkeypatch.setattr("urllib.request.urlopen", lambda url: response)
        monkeypatch.setattr(gsrs, "available_versions", lambda: ("2000-01-01",))
        with pytest.raises(OSError, match="incomplete download"):
            gsrs.ensure_raw_files("2000-01-01", tmp_path / "new")
        assert list((tmp_path / "new").iterdir()) == []

"""ADReCS and ADReCS-Target views: hand-written tables with the releases' headers, no download."""

import polars as pl
import pytest

from fairfetched.get import adrecs, adrecs_target


@pytest.fixture
def write(tmp_path):
    def _write(tables: dict[str, dict]) -> dict:
        paths = {name: tmp_path / f"{name}.parquet" for name in tables}
        for name, columns in tables.items():
            pl.DataFrame(columns).write_parquet(paths[name])
        return paths

    return _write


def test_drug_adr_has_one_row_per_pair(write):
    paths = write(
        {
            "drug_adr": {
                "DRUG_ID": ["D1", "D1"],
                "DRUG_NAME": ["aspirin"] * 2,
                "ADR_ID": ["A1", "A2"],
                "ADR_TERM": ["Abnormal dreams", "Rash"],
            },
            "drug": {"DRUG_ID": ["D1"], "DRUG_NAME": ["aspirin"], "ATC": ["B01"]},
            "adr": {  # A1 has two places in the ontology
                "ADRECS_ID": ["19.02", "17.15", "23.03"],
                "ADR_ID": ["A1", "A1", "A2"],
                "ADR_TERM": ["Abnormal dreams"] * 2 + ["Rash"],
                "ADR_SYNONYMS": ["Dreaming"] * 2 + ["Rash"],
                "MEDDRA_CODE": [1, 1, 2],
            },
            "drug_adr_quant": {
                "DRUG_ID": ["D1"],
                "ADR_ID": ["A2"],
                "ADR_Severity_Grade_FAERS": ["mild"],
                "ADR_Frequency_FAERS": [0.5],
            },
        }
    )
    view = adrecs.build_views(paths)["drug_adr"].collect().sort("adr_id")
    assert view.select("adr_id", "adr_hierarchical", "adr_frequency_faers").rows() == [
        ("A1", ["17.15", "19.02"], None),
        ("A2", ["23.03"], 0.5),
    ]


@pytest.fixture
def target_views(write):
    return adrecs_target.build_views(
        write(
            {
                "adr_protein": {
                    "BADD_TID": ["R1", "R2"],
                    "ADR_ID": ["A1", "A2"],
                    "ADReCS ID": ["01", "02"],
                    "Uniprot AC": ["P1 ", "P2"],
                    "Drug_Name": ["cisplatin", "carmustine"],
                },
                "protein": {  # R1 covers two proteins and lists P1 twice
                    "RID": ["R1", "R1", "R1", "R2"],
                    "UNIPROT_AC": ["P1", "P1", "P9", "P2"],
                    "Protein.names": ["one", "One", "nine", "two"],
                    "GeneID": ["1", "1", "9", "2"],
                },
                "gene": {"GENE_ID": ["1", "2"], "GENE_SYMBOL": ["G1", "G2"]},
                "adr": {  # another target, R3, has the ADR of the pair on R2
                    "DITOP2_ID": ["R1", "R1", "R2", "R3"],
                    "ADR_ID": ["A5", "A6", None, "A2"],
                    "TOXICITY_DETAIL": ["cisplatin toxicity"] * 2 + ["carmustine", "x"],
                    "ORGAISM": ["Human"] * 4,
                    "DATA_SOURCE": ["1", "1", "2", "3"],
                },
                "adr_gene": {  # upstream swaps these two headers
                    "ADR ID": ["01.01.01"],
                    "ADReCS ID": ["BADD_A00960"],
                    "GeneID": ["2"],
                },
            }
        )
    )


class TestTargetViews:
    def test_a_triple_gets_the_detail_of_its_own_target(self, target_views):
        view = target_views["drug_adr_protein"].collect().sort("rid")
        cols = "rid", "protein_names", "toxicity_detail"
        assert view.select(cols).rows() == [
            ("R1", "one", "cisplatin toxicity"),
            ("R2", "two", "carmustine"),
        ]

    def test_swapped_adr_gene_headers_are_undone(self, target_views):
        view = target_views["drug_adr_gene"].collect()
        cols = "adr_id", "adr_hierarchical", "gene_symbol"
        assert view.select(cols).rows() == [("BADD_A00960", "01.01.01", "G2")]

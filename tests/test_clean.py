from pathlib import Path

import pytest

from fairfetched import clean
from fairfetched.get.dataset import Chembl, PubchemBioassay


def _touch_version(base: Path, dataset: str, version: str) -> Path:
    """A minimal cached version: one parquet file where local_versions looks for it."""
    directory = base / dataset / version
    (directory / "parquet").mkdir(parents=True)
    (directory / "parquet" / "t.parquet").write_bytes(b"")
    return directory


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """A fake cache: a fixed release (chembl/37), a superseded rolling PubChem snapshot,
    a licensed DrugBank release, and a non-fairfetched dir that must be left untouched."""
    _touch_version(tmp_path, "chembl", "37")
    _touch_version(tmp_path, "pubchem_bioassay", "20260929")
    _touch_version(tmp_path, "drugbank", "5.1.13")
    _touch_version(tmp_path, "ematools", "1")  # not a fairfetched dataset
    monkeypatch.setattr(Chembl.module, "available_versions", lambda: ("36", "37"))
    monkeypatch.setattr(
        PubchemBioassay.module, "available_versions", lambda: ("20991231",)
    )
    return tmp_path


class TestClearCache:
    def test_tiers_fixed_rolling_and_licensed(self, cache):
        tier = {v.name: v.retrievable for v in clean.cached_versions(cache)}
        assert tier == {"chembl": True, "pubchem_bioassay": False, "drugbank": False}

    def test_ignores_non_fairfetched_dirs(self, cache):
        assert "ematools" not in {v.name for v in clean.cached_versions(cache)}

    def test_dry_run_deletes_nothing(self, cache):
        would = clean.clear_cache(cache)
        assert {v.name for v in would} == {"chembl"}
        assert all(
            (cache / d).exists() for d in ("chembl", "pubchem_bioassay", "drugbank")
        )

    def test_delete_removes_only_retrievable(self, cache):
        clean.clear_cache(cache, delete=True)
        assert not (cache / "chembl" / "37").exists()
        assert (cache / "pubchem_bioassay" / "20260929").exists()
        assert (cache / "drugbank" / "5.1.13").exists()

    def test_force_protected_removes_everything_owned(self, cache):
        clean.clear_cache(cache, delete=True, force_protected=True)
        assert not (cache / "chembl" / "37").exists()
        assert not (cache / "pubchem_bioassay" / "20260929").exists()
        assert not (cache / "drugbank" / "5.1.13").exists()
        assert (cache / "ematools" / "1").exists()  # still never touched

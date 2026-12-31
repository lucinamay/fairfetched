import gzip
import hashlib
import io
import json
from datetime import date
from pathlib import Path
from unittest.mock import Mock

import polars as pl
import pytest

from fairfetched import get
from fairfetched.get import _pubchem, chembl, dataset, gsrs, ncit, sider, toxcast
from fairfetched.utils import BASE_DIR


@pytest.mark.parametrize("name", get.__all__)
def test_site_license_bibtex(name):
    cls = getattr(get, name)
    db = cls("demo", {}, {}, Path(), cls.module)
    assert db.site.startswith("https://")
    assert db.license.statement_url.startswith("https://")
    assert (db.license.url is None) == (db.license.name == "unknown")
    assert db.license.statement
    assert isinstance(db.license.last_checked, date)
    assert db.bibtex.lstrip().startswith("@")
    assert db.bibtex.count("{") == db.bibtex.count("}")


@pytest.mark.parametrize(
    ("name", "recorded", "expected"),
    [
        ("Sider", None, "fairfetched"),
        ("Toxcast", None, "fairfetched"),
        ("Chembl", None, None),
        ("PubchemCompound", '{"checksum_source": "publisher"}', "publisher"),
        ("Gsrs", '{"checksum_source": "local"}', "local"),
        ("Drugbank", "{}", "local"),  # written before the source was recorded
    ],
)
def test_checksum_source(name, recorded, expected, tmp_path):
    cls = getattr(get, name)
    (tmp_path / "raw").mkdir()
    if recorded:
        (tmp_path / "raw" / "_checksums.json").write_text(recorded)
    assert cls("1", {}, {}, tmp_path, cls.module).checksum_source == expected
    assert cls("demo", {}, {}, tmp_path, cls.module).checksum_source is None


@pytest.mark.parametrize("cls_name", get.__all__)
@pytest.mark.parametrize("latest", [False, True])
@pytest.mark.parametrize("custom_root", [False, True])
def test_constructors(cls_name, latest, custom_root, tmp_path, monkeypatch):
    cls = getattr(get, cls_name)
    name = cls.module.__name__.split(".")[-1]
    raw_paths = {"source": tmp_path / "input.raw"}
    parquet_paths = {"table": tmp_path / "table.parquet"}
    download = Mock(return_value=raw_paths)
    convert = Mock(return_value=parquet_paths)
    monkeypatch.setattr(cls.module, "ensure_raw_files", download)
    monkeypatch.setattr(cls.module, "ensure_parquet_tables", convert)
    monkeypatch.setattr(cls.module, "latest", lambda: "24.1")
    version = "24_1" if cls is dataset.Chembl else "24.1"
    root = tmp_path if custom_root else BASE_DIR / name
    kwargs = {"root_dir": str(tmp_path)} if custom_root else {}
    if latest:
        result = cls.from_latest(force=True, **kwargs)
    else:
        result = cls.from_version("24.1", force=False, **kwargs)
    directory = root / version
    download.assert_called_once_with(version, directory / "raw", latest)
    convert.assert_called_once_with(raw_paths, directory / "parquet", latest)
    assert type(result) is cls
    assert result.version == version
    assert result.raw_paths is raw_paths
    assert result.parquet_paths is parquet_paths
    assert result.dir == directory
    assert result.module is cls.module


def test_demo_raises_for_a_source_without_one():
    with pytest.raises(ValueError, match="sider has no demo"):
        get.Sider.demo()


@pytest.mark.parametrize("name", sorted(set(get.__all__) - {"Drugbank"}))
def test_unknown_version_raises_before_a_folder_is_made(name, tmp_path, monkeypatch):
    cls = getattr(get, name)
    monkeypatch.setattr(_pubchem, "served_version", lambda url: "20260929")
    monkeypatch.setattr(gsrs, "available_versions", lambda: ("2026-08-06",))
    monkeypatch.setattr(ncit, "available_versions", lambda: ("26.12d",))
    monkeypatch.setattr(ncit, "_read_json", lambda path: {})
    with pytest.raises(ValueError, match="unknown version '99'; available: "):
        cls.from_version("99", tmp_path / "root")
    assert not (tmp_path / "root").exists()


@pytest.mark.parametrize("module", [gsrs, ncit, sider, toxcast])
def test_failed_forced_download_keeps_the_old_file(module, tmp_path, monkeypatch):
    class Response(io.BytesIO):
        def getheader(self, name):
            return None

    old, new = gzip.compress(b"old"), gzip.compress(b"new")
    version, urls = "1", {"table": "https://x.org/table.gz"}
    if module is gsrs:
        urls = {"substance": "https://x.org/table.gz"}
    elif module is ncit:
        urls = {"thesaurus": "https://x.org/table.gz"}
    monkeypatch.setattr(module, "source_urls", lambda version: urls)
    if module in (gsrs, ncit):
        monkeypatch.setattr(module, "available_versions", lambda: (version,))
    else:
        path = tmp_path / "shipped.json"
        entry = {"sha256": hashlib.sha256(old).hexdigest()}
        path.write_text(json.dumps({"files": {"table": entry}}))
        monkeypatch.setattr(module, "_CHECKSUMS_PATH", path)

    raw_dir = tmp_path / "raw"
    monkeypatch.setattr("urllib.request.urlopen", lambda url: Response(old))
    (path,) = module.ensure_raw_files(version, raw_dir).values()
    before = sorted(raw_dir.iterdir())
    monkeypatch.setattr("urllib.request.urlopen", lambda url: Response(new))
    with pytest.raises(ValueError, match="differ from"):
        module.ensure_raw_files(version, raw_dir, force=True)
    assert path.read_bytes() == old
    assert sorted(raw_dir.iterdir()) == before  # no .part left


def test_chembl_force_rebuilds_tables_in_the_default_folder(tmp_path, monkeypatch):
    def extract(db_path, cache_dir):
        path = cache_dir / "t.parquet"
        if not path.exists():
            pl.DataFrame({"a": db_path.read_text()}).write_parquet(path)
        return {"t": path}

    archive = tmp_path / "raw" / "sql_db.tar.gz"
    archive.parent.mkdir()
    monkeypatch.setattr(chembl, "ensure_sqlite_db_to_parquets", extract)
    for content, force, expected in (("1", 0, "1"), ("2", 0, "1"), ("2", 1, "2")):
        db = tmp_path / "chembl.db"
        db.write_text(content)
        monkeypatch.setattr(chembl, "ensure_untarred_sqlite", lambda path, db=db: db)
        out = chembl.ensure_parquet_tables({"sql_db": archive}, force=bool(force))
        assert out == {"t": tmp_path / "parquet" / "t.parquet"}
        assert pl.read_parquet(out["t"])["a"].to_list() == [expected]

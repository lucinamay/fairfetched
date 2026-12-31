"""Checking files against recorded checksums."""

import json

import pytest

from fairfetched.utils import checksums


@pytest.fixture
def raw_paths(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("alpha")
    return {"a": path}


@pytest.mark.parametrize(
    ("algorithm", "checksum"),
    [
        ("sha256", "8ed3f6ad685b959ead7022518e1af76cd816f8e8ec7ccdda1ed4018e8f2223f8"),
        ("md5", "2c1743a391305fbf367df8e4f069f9f9"),
    ],
)
def test_changed_file_raises(raw_paths, algorithm, checksum):
    recorded = {"files": {"a": {algorithm: checksum}}, "version": "1"}
    checksums.verify(raw_paths, recorded, strict=True, algorithm=algorithm, version="1")
    raw_paths["a"].write_text("changed")
    with pytest.raises(ValueError, match="1 file"):
        checksums.verify(raw_paths, recorded, strict=True, algorithm=algorithm)


def test_write_records_literal_sha256_and_metadata(tmp_path, raw_paths):
    path = tmp_path / "c.json"
    out = checksums.write(raw_paths, path, version="9")
    assert out["files"]["a"]["sha256"] == (
        "8ed3f6ad685b959ead7022518e1af76cd816f8e8ec7ccdda1ed4018e8f2223f8"
    )
    assert out["version"] == "9"
    assert out["files"]["a"]["bytes"] == 5
    assert json.loads(path.read_text()) == out


def test_permissive_vs_strict(tmp_path, raw_paths, caplog):
    checksums.verify(raw_paths, tmp_path / "absent.json")
    assert "not checked" in caplog.text
    with pytest.raises(ValueError, match="absent"):
        checksums.verify(raw_paths, tmp_path / "absent.json", strict=True)
    recorded = {"files": {}, "version": "1"}
    checksums.verify(raw_paths, recorded)
    with pytest.raises(ValueError, match="1 file"):
        checksums.verify(raw_paths, recorded, strict=True)
    with pytest.raises(ValueError, match="version"):
        checksums.verify(raw_paths, recorded, version="2")


def test_old_file_name_raises(tmp_path):
    assert checksums.local_path(tmp_path) == tmp_path / "_checksums.json"
    (tmp_path / "_manifest.json").touch()
    with pytest.raises(ValueError, match="rename it to _checksums.json"):
        checksums.local_path(tmp_path)

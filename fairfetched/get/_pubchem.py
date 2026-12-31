"""PubChem serves only its current build; a version is that build's ``Last-Modified`` date.
Downloads are checked against PubChem's md5s, later calls against ``raw/_checksums.json``.
"""

import tempfile
import urllib.request
from email.utils import parsedate_to_datetime
from pathlib import Path

from fairfetched.utils import checksums, ensure_known_version, ensure_url, read_url


def served_version(url: str) -> str:
    """``Last-Modified`` of ``url`` as ``YYYYMMDD``, from a HEAD request."""
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as resp:
        return parsedate_to_datetime(resp.headers["Last-Modified"]).strftime("%Y%m%d")


def available_versions(version_url: str) -> tuple[str, ...]:
    """Only PubChem's current build is available to download."""
    return (served_version(version_url),)


def published_md5s(md5_urls: tuple[str, ...]) -> dict[str, str]:
    """PubChem's file name -> md5, parsed from its ``md5sum``-format listings."""
    lines = [line for url in md5_urls for line in read_url(url).splitlines()]
    return {name: md5 for md5, name in map(str.split, lines)}


def ensure_raw_files(
    version: str,
    raw_dir: Path | str | None = None,
    force: bool = False,
    *,
    version_url: str,
    urls: dict[str, str],
    md5_urls: tuple[str, ...],
    root_dir: Path,
) -> dict[str, Path]:
    """Download ``version`` if PubChem still serves it, or check the files on disk."""
    version = str(version)
    raw_dir = Path(raw_dir or root_dir / version / "raw")
    paths = {name: raw_dir / f"{name}.tsv.gz" for name in urls}
    checksums_path = checksums.local_path(raw_dir)
    has_checksums = checksums_path.exists()
    todo = [name for name, path in paths.items() if force or not path.is_file()]
    if todo:
        ensure_known_version(version, available_versions(version_url))
    elif not has_checksums and served_version(version_url) != version:
        raise ValueError(
            f"PubChem no longer serves version {version}. Its files are on disk, but "
            "PubChem's checksums for them are gone; open them unchecked with "
            "from_local_cache."
        )
    # A repaired or forced download must reproduce the files first downloaded.
    md5s = {} if has_checksums else published_md5s(md5_urls)
    expected = (
        checksums_path
        if has_checksums
        else {
            "version": version,
            "files": {
                name: {"md5": md5s[url.rsplit("/", 1)[-1]]}
                for name, url in urls.items()
            },
        }
    )
    raw_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=raw_dir) as temp:
        staged = dict(paths)
        for name in todo:
            staged[name] = Path(temp) / paths[name].name
            ensure_url(urls[name], staged[name])
        checksums.verify(
            staged,
            expected,
            "restore the original files; deleting the checksums would hide the change.",
            strict=True,
            algorithm="sha256" if has_checksums else "md5",
            version=version,
        )
        if not has_checksums and (
            served_version(version_url) != version or published_md5s(md5_urls) != md5s
        ):
            raise ValueError(
                "PubChem changed during acquisition; retry the current build."
            )
        for name in todo:
            staged[name].replace(paths[name])
    if not has_checksums:
        checksums.write(
            paths, checksums_path, version=version, checksum_source="publisher"
        )
    return paths


def from_local_cache(
    version: str, raw_dir: Path, urls: dict[str, str]
) -> dict[str, Path]:
    """Accept files on disk that PubChem no longer serves, unchecked: its md5s are gone
    too. Existing checksums are kept. Raises if a file is missing."""
    paths = {name: raw_dir / f"{name}.tsv.gz" for name in urls}
    checksums_path = checksums.local_path(raw_dir)
    if missing := sorted(name for name, path in paths.items() if not path.is_file()):
        raise ValueError(f"Version {version} lacks {missing} in {raw_dir}.")
    if not checksums_path.exists():
        checksums.write(paths, checksums_path, version=version, checksum_source="local")
    return paths

"""PubChem serves only its current build; a version is that build's ``Last-Modified`` date.
Downloads are checked against PubChem's md5s, later calls against ``raw/_manifest.json``.
"""

import tempfile
import urllib.request
from email.utils import parsedate_to_datetime
from pathlib import Path

from fairfetched.utils import ensure_url, manifest


def served_version(url: str) -> str:
    """``Last-Modified`` of ``url`` as ``YYYYMMDD``, from a HEAD request."""
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as resp:
        return parsedate_to_datetime(resp.headers["Last-Modified"]).strftime("%Y%m%d")


def available_versions(version_url: str) -> tuple[str, ...]:
    """Only the current upstream build is available to download."""
    return (served_version(version_url),)


def upstream_md5s(md5_urls: tuple[str, ...]) -> dict[str, str]:
    """Upstream file name -> md5, parsed from PubChem's ``md5sum``-format listings."""
    md5s = {}
    for url in md5_urls:
        with urllib.request.urlopen(url) as resp:
            lines = resp.read().decode().splitlines()
            md5s.update(line.split()[::-1] for line in lines)
    return md5s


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
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: raw_dir / f"{name}.tsv.gz" for name in urls}
    manifest_path = raw_dir / "_manifest.json"
    has_manifest = manifest_path.exists()
    todo = [name for name, path in paths.items() if force or not path.is_file()]
    if (todo or not has_manifest) and served_version(version_url) != version:
        hint = (
            ""
            if todo
            else " Its files are on disk, but PubChem's checksums for them are gone; "
            "open them unchecked with from_local_cache."
        )
        raise ValueError(f"PubChem no longer serves version {version}.{hint}")
    # A repaired or forced download must reproduce the files first downloaded.
    checksums = {} if has_manifest else upstream_md5s(md5_urls)
    expected = (
        manifest_path
        if has_manifest
        else {
            "version": version,
            "files": {
                name: {"md5": checksums[url.rsplit("/", 1)[-1]]}
                for name, url in urls.items()
            },
        }
    )
    with tempfile.TemporaryDirectory(dir=raw_dir) as temp:
        staged = dict(paths)
        for name in todo:
            staged[name] = Path(temp) / paths[name].name
            ensure_url(urls[name], staged[name])
        manifest.verify(
            staged,
            expected,
            "restore the original files; deleting the manifest would hide the change.",
            strict=True,
            algorithm="sha256" if has_manifest else "md5",
            version=version,
        )
        if not has_manifest and (
            served_version(version_url) != version
            or upstream_md5s(md5_urls) != checksums
        ):
            raise ValueError(
                "PubChem changed during acquisition; retry the current build."
            )
        for name in todo:
            staged[name].replace(paths[name])
    if not has_manifest:
        manifest.write(paths, manifest_path, version=version, upstream_verified=True)
    return paths


def from_local_cache(
    version: str,
    raw_dir: Path | str | None = None,
    *,
    urls: dict[str, str],
    root_dir: Path,
) -> dict[str, Path]:
    """Accept files on disk that PubChem no longer serves, unchecked: its md5s are gone
    too. An existing manifest is kept. Raises if a file is missing."""
    version = str(version)
    raw_dir = Path(raw_dir or root_dir / version / "raw")
    paths = {name: raw_dir / f"{name}.tsv.gz" for name in urls}
    manifest_path = raw_dir / "_manifest.json"
    if missing := sorted(name for name, path in paths.items() if not path.is_file()):
        raise ValueError(f"Version {version} lacks {missing} in {raw_dir}.")
    if not manifest_path.exists():
        manifest.write(paths, manifest_path, version=version, upstream_verified=False)
    return paths

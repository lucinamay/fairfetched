"""Detect changed files by the SHA256 recorded for each::

checksums.write(raw_paths, checksums_path, version=version)
checksums.verify(raw_paths, checksums_path)
"""

import hashlib
import json
import logging as lg
from datetime import date
from pathlib import Path

_lg = lg.getLogger(__name__)

_CHANGED_HINT = (
    "the source now serves other files. Recheck every count derived from it, then "
    "update the checksums."
)


def local_path(raw_dir: Path) -> Path:
    """The checksums made on this computer, or by the publisher at download."""
    path = raw_dir / "_checksums.json"
    # ponytail: alpha-only, remove once caches from before 0.1.0a20261231 are gone
    if (old := raw_dir / "_manifest.json").exists():
        raise ValueError(f"{old} was renamed in this version: rename it to {path.name}")
    return path


def digest(path: Path | str, algorithm: str = "sha256") -> str:
    """Return a streaming checksum; DrugBank's large gzip stays out of memory."""
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, algorithm).hexdigest()


def verify(
    raw_paths: dict[str, Path],
    expected: Path | str | dict,
    hint: str = _CHANGED_HINT,
    *,
    strict: bool = False,
    algorithm: str = "sha256",
    **metadata: object,
) -> None:
    """Raise if a file differs from ``expected``, a checksums file or its content.

    A missing checksums file or an unlisted path only raises if ``strict``.
    ``metadata`` must match what is recorded.
    """
    if isinstance(expected, dict):
        recorded, label = expected, "the published checksums"
    else:
        path = Path(expected)
        label = path.name
        if not path.exists():
            if strict:
                raise ValueError(f"{path} is absent")
            _lg.warning("%s is absent, so the files were not checked.", path)
            return
        recorded = json.loads(path.read_text())

    if any(recorded.get(key) != value for key, value in metadata.items()):
        raise ValueError(f"{label} is not for {metadata!r}")
    files = recorded["files"]
    changed = sorted(
        name
        for name, path in raw_paths.items()
        if (strict or name in files)
        and digest(path, algorithm) != files.get(name, {}).get(algorithm)
    )
    if changed:
        raise ValueError(
            f"{len(changed)} file(s) differ from {label} ({changed}); {hint}"
        )


def verify_download(
    path: Path, name: str, checksums_path: Path, **metadata: str
) -> None:
    """:func:`verify` one new file, if there are checksums to compare it with."""
    if checksums_path.exists():
        verify({name: path}, checksums_path, strict=True, **metadata)


def write_or_verify(
    raw_paths: dict[str, Path], checksums_path: Path | str, version: str
) -> None:
    """For sources that publish no checksums: the first call writes them, later calls
    raise if a file has changed."""
    if Path(checksums_path).exists():
        hint = "restore the original files, or delete the checksums to accept these."
        verify(raw_paths, checksums_path, hint, strict=True, version=version)
    else:
        write(raw_paths, checksums_path, version=version, checksum_source="local")


def write(
    raw_paths: dict[str, Path], checksums_path: Path | str, **metadata: object
) -> dict:
    """Write the size and SHA256 of each file to ``checksums_path``, with ``metadata``."""
    recorded = {
        "written": date.today().isoformat(),  # noqa: DTZ011
        **metadata,
        "files": {
            name: {
                "filename": Path(path).name,
                "bytes": Path(path).stat().st_size,
                "sha256": digest(path),
            }
            for name, path in raw_paths.items()
        },
    }
    Path(checksums_path).write_text(json.dumps(recorded, indent=2) + "\n")
    return recorded

import gzip
import logging as lg
import re
import tarfile
from functools import partial
from pathlib import Path

from fairfetched.utils._track import track

# ==== import and basic cleaning ====
_lg = lg.getLogger(__name__)


def file_suffix_from_url(url: str) -> str:
    match_ = re.search(
        r"\.\w{1,5}(?:\.\w{1,5})?$", url.split("?download=1")[0].split("/")[-1]
    )
    if match_ is None:
        raise RuntimeError(f"Could not extract suffix from url: {url}")
    return match_.group(0)


def is_complete_gzip(path: Path) -> bool:
    """Whether ``path`` decompresses to the end; reads the whole file."""
    try:
        with gzip.open(path, "rb") as fh:
            while fh.read(1 << 24):
                pass
    except (EOFError, gzip.BadGzipFile):
        return False
    return True


def ensure_untarred_sqlite(tar_gz_path: str | Path) -> Path:
    files: list[Path] = []
    with tarfile.open(tar_gz_path, mode="r", encoding="utf-8") as tar_file:
        for tar_subfile in tar_file:
            if not tar_subfile.name.endswith(".db"):
                _lg.debug(f"skipping {tar_subfile}")
                continue
            targetpath = Path(tar_gz_path).parent / tar_subfile.name.split("/")[-1]
            _lg.debug(f"checking if {tar_gz_path} is extracted to {targetpath}")
            files.append(targetpath)
            if not targetpath.exists() or targetpath.stat().st_size != tar_subfile.size:
                _lg.debug(f"extracting {tar_subfile}")
                try:
                    chunk_size = 1 << 20
                    with (
                        tar_file.extractfile(tar_subfile) as src,
                        targetpath.open("wb") as dst,
                    ):
                        for chunk in track(
                            iter(partial(src.read, chunk_size), b""),
                            total=-(-tar_subfile.size // chunk_size),
                            desc="extracting tar file",
                        ):
                            dst.write(chunk)
                except EOFError as e:
                    raise RuntimeError(
                        f"EOF error raised: {e}. This is most likely"
                        f"because the raw .tar.gz file at {tar_gz_path} was not"
                        "not completely downloaded."
                        "You can try and delete and re-download the file."
                    )
            _lg.info(f"{tar_gz_path} extracted to {targetpath}")
            return targetpath
    raise ValueError("No .db file found in archive")


# make a custom error for raw files that helps in error handling when
# the raw file was not properly downloaded

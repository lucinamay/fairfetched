import errno
import http.client
import logging as lg
import shutil
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

from fairfetched.utils._track import track

_lg = lg.getLogger(__name__)

# share of the disk that should stay free after a download, as in papyrus_scripts
_DISK_MARGIN = 0.1


def check_disk_space(directory: Path, nbytes: int, what: str) -> None:
    """Raise ``ENOSPC`` if ``nbytes`` do not fit on ``directory``'s disk; warn if
    writing them leaves under ``_DISK_MARGIN`` of its capacity free."""
    disk = shutil.disk_usage(directory)
    if nbytes > disk.free:
        raise OSError(
            errno.ENOSPC,
            f"{what} ({nbytes / 1e9:.1f} GB) does not fit in the "
            f"{disk.free / 1e9:.1f} GB free on the disk of {directory}",
        )
    if disk.free - nbytes < _DISK_MARGIN * disk.total:
        _lg.warning(
            f"{what} ({nbytes / 1e9:.1f} GB) leaves "
            f"{(disk.free - nbytes) / 1e9:.1f} GB free on the disk of {directory}, "
            f"under {_DISK_MARGIN:.0%} of its capacity"
        )


def _download_into_part(url: str, part: Path) -> int:
    """Download ``url`` into ``part``, continuing after the bytes already in it when the
    server honours ``Range``; return the full size the server announced (0 if unknown)."""
    have = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    # urllib will raise HTTPError for non-2xx responses
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers)) as resp:
        resume = bool(have) and resp.status == 206
        length_hdr = resp.getheader("Content-Length")
        remaining = int(length_hdr) if length_hdr and length_hdr.isdigit() else 0
        chunk_size = 8192

        check_disk_space(part.parent, remaining, f"downloading {url.split('/')[-1]}")

        def _iter_resp():
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                yield chunk

        with open(part, "ab" if resume else "wb") as f:
            f.writelines(
                track(
                    _iter_resp(),
                    total=(remaining // chunk_size) + int(remaining % chunk_size != 0),
                    desc=f"downloading {url.split('/')[-1]}",
                )
            )
    if not remaining:
        return 0
    return remaining + (have if resume else 0)


def ensure_url(
    url: str,
    path: Path | str,
    force: bool = False,
    retries: int = 3,
    backoff: float = 5.0,
) -> Path:
    """Downloads url to path if not already existing. Makes path dirs if not existing.

    The download is staged in ``<path>.part``. A refused, dropped or truncated connection
    is retried up to ``retries`` times, waiting ``backoff * attempt`` seconds before each
    retry and continuing from the bytes in ``.part``; if all fail, ``.part`` is kept so
    the next call resumes instead of starting over.
    """
    if isinstance(path, str):
        path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists() and not force:
        _lg.debug(f"File already exists at {path}. Skipping download.")
        return path

    part = path.with_name(path.name + ".part")
    if force:
        part.unlink(missing_ok=True)
    attempt = 0
    while True:
        attempt += 1
        try:
            total = _download_into_part(url, part)
        except urllib.error.HTTPError as e:
            if e.code != 416:  # 416: .part already is the whole file; refetch it
                raise
            part.unlink()
            error = e
        except (
            urllib.error.URLError,  # connect failures; HTTPError is handled above
            ConnectionError,
            TimeoutError,
            http.client.HTTPException,
        ) as e:
            error = e
        else:
            received = part.stat().st_size
            if not total or received == total:
                part.replace(path)
                _lg.info(f"Downloaded {url} to {path} on {datetime.now()}")  # ruff: ignore[DTZ005]
                return path
            error = OSError(
                f"download of {url} ended after {received} bytes; expected {total} bytes"
            )
        _lg.warning(f"attempt {attempt}/{retries + 1} of {url} failed: {error}")
        if attempt > retries:
            raise error
        time.sleep(backoff * attempt)

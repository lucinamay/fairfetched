"""Tests for _ensure module, specifically ensure_url function."""

import errno
import tempfile
import urllib.error
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import Mock, patch

import pytest

from fairfetched.utils.ensure import ensure_url


@pytest.fixture
def temp_dir():
    """Create a temporary directory that gets cleaned up after the test."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


def test_ensure_url_downloads_file(temp_dir):
    """Test that ensure_url successfully downloads a file."""
    target_path = temp_dir / "subdir" / "testfile.txt"
    test_content = b"Hello, World!"

    mock_resp = Mock()
    mock_resp.read = Mock(side_effect=[test_content, b""])
    mock_resp.getheader = Mock(return_value=str(len(test_content)))
    mock_resp.__enter__ = Mock(return_value=mock_resp)
    mock_resp.__exit__ = Mock(return_value=None)

    with patch("urllib.request.urlopen", return_value=mock_resp):
        result = ensure_url("http://example.com/testfile.txt", target_path)

    # Verify the file was created
    assert result.exists()
    assert result == target_path
    assert target_path.parent.exists()
    assert target_path.read_bytes() == test_content


def test_ensure_url_creates_parent_directories(temp_dir):
    """Test that ensure_url creates necessary parent directories."""
    target_path = temp_dir / "deep" / "nested" / "directory" / "file.txt"
    test_content = b"Test content"

    mock_resp = Mock()
    mock_resp.read = Mock(side_effect=[test_content, b""])
    mock_resp.getheader = Mock(return_value=str(len(test_content)))
    mock_resp.__enter__ = Mock(return_value=mock_resp)
    mock_resp.__exit__ = Mock(return_value=None)

    with patch("urllib.request.urlopen", return_value=mock_resp):
        result = ensure_url("http://example.com/file.txt", target_path)

    # Verify all parent directories were created
    assert target_path.parent.exists()
    assert result.exists()


def test_ensure_url_skips_existing_file(temp_dir):
    """Test that ensure_url skips download if file already exists."""
    target_path = temp_dir / "existing.txt"
    original_content = b"Original content"
    target_path.write_bytes(original_content)

    with patch("urllib.request.urlopen") as mock_urlopen:
        result = ensure_url("http://example.com/file.txt", target_path)

    # Verify file was not downloaded (mock_urlopen not called)
    mock_urlopen.assert_not_called()
    assert result == target_path
    assert target_path.read_bytes() == original_content


def test_ensure_url_force_redownload(temp_dir):
    """Test that ensure_url can force redownload with force=True."""
    target_path = temp_dir / "file.txt"
    target_path.write_bytes(b"Old content")
    new_content = b"New content"

    mock_resp = Mock()
    mock_resp.read = Mock(side_effect=[new_content, b""])
    mock_resp.getheader = Mock(return_value=str(len(new_content)))
    mock_resp.__enter__ = Mock(return_value=mock_resp)
    mock_resp.__exit__ = Mock(return_value=None)

    with patch("urllib.request.urlopen", return_value=mock_resp) as mock_urlopen:
        _ = ensure_url("http://example.com/file.txt", target_path, force=True)

    # Verify the file was re-downloaded
    mock_urlopen.assert_called_once()
    assert target_path.read_bytes() == new_content


def test_ensure_url_rejects_truncated_response_without_replacing_existing_file(
    temp_dir,
):
    target_path = temp_dir / "file.txt"
    target_path.write_bytes(b"complete old content")

    def truncated_response(_req):
        mock_resp = Mock()
        mock_resp.read = Mock(side_effect=[b"short", b""])
        mock_resp.getheader = Mock(return_value="6")
        mock_resp.__enter__ = Mock(return_value=mock_resp)
        mock_resp.__exit__ = Mock(return_value=None)
        return mock_resp

    with (
        patch("urllib.request.urlopen", side_effect=truncated_response),
        pytest.raises(OSError, match="ended after 5 bytes; expected 6 bytes"),
    ):
        ensure_url("http://example.com/file.txt", target_path, force=True, retries=0)

    assert target_path.read_bytes() == b"complete old content"


def test_ensure_url_handles_chunked_response(temp_dir):
    """Test that ensure_url correctly handles chunked response."""
    target_path = temp_dir / "chunked.txt"
    chunks = [b"Hello", b", ", b"World", b"!"]

    mock_resp = Mock()
    mock_resp.read = Mock(side_effect=chunks + [b""])
    mock_resp.getheader = Mock(return_value=str(sum(len(c) for c in chunks)))
    mock_resp.__enter__ = Mock(return_value=mock_resp)
    mock_resp.__exit__ = Mock(return_value=None)

    with patch("urllib.request.urlopen", return_value=mock_resp):
        _ = ensure_url("http://example.com/chunked.txt", target_path)

    # Verify all chunks were written
    assert target_path.read_bytes() == b"Hello, World!"


def test_ensure_url_raises_on_http_error(temp_dir):
    """Test that ensure_url raises on HTTP errors."""
    target_path = temp_dir / "file.txt"

    mock_resp = Mock()
    mock_resp.__enter__ = Mock(side_effect=Exception("HTTP 404"))
    mock_resp.__exit__ = Mock(return_value=None)

    with (
        patch("urllib.request.urlopen", return_value=mock_resp),
        pytest.raises(Exception, match="HTTP 404"),
    ):
        ensure_url("http://example.com/notfound.txt", target_path)


def test_ensure_url_with_string_path(temp_dir):
    """Test that ensure_url works with string paths."""
    target_path_str = str(temp_dir / "file.txt")
    test_content = b"Test"

    mock_resp = Mock()
    mock_resp.read = Mock(side_effect=[test_content, b""])
    mock_resp.getheader = Mock(return_value=str(len(test_content)))
    mock_resp.__enter__ = Mock(return_value=mock_resp)
    mock_resp.__exit__ = Mock(return_value=None)

    with patch("urllib.request.urlopen", return_value=mock_resp):
        result = ensure_url("http://example.com/file.txt", target_path_str)

    # Verify it works with string paths
    assert Path(result).exists()
    assert Path(result).read_bytes() == test_content


class TestResume:
    """Local HTTP server serving 100 B; each entry of ``drops`` is the number of bytes
    the next response sends before the connection is closed (None: send everything)."""

    payload = bytes(range(100))

    @pytest.fixture
    def serve(self):
        servers = []

        def start(drops: list[int | None], honour_range: bool = True):
            payload = self.payload
            ranges: list[str | None] = []

            class Handler(BaseHTTPRequestHandler):
                def do_GET(self):
                    ranges.append(self.headers.get("Range"))
                    start = 0
                    if honour_range and ranges[-1]:
                        start = int(ranges[-1].removeprefix("bytes=").rstrip("-"))
                    body = payload[start:]
                    self.send_response(206 if start else 200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    drop = drops.pop(0) if drops else None
                    self.wfile.write(body if drop is None else body[:drop])
                    self.close_connection = True

                def log_message(self, format, *args):
                    pass

            server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            Thread(target=server.serve_forever, daemon=True).start()
            servers.append(server)
            return f"http://127.0.0.1:{server.server_port}/f.bin", ranges

        yield start
        for server in servers:
            server.shutdown()
            server.server_close()

    def test_retry_continues_after_received_bytes(self, serve, temp_dir):
        url, ranges = serve([40])
        path = ensure_url(url, temp_dir / "f.bin", retries=1, backoff=0)
        assert path.read_bytes() == self.payload
        assert ranges == [None, "bytes=40-"]
        assert not path.with_name("f.bin.part").exists()

    def test_failed_call_keeps_part_and_next_call_resumes(self, serve, temp_dir):
        url, ranges = serve([40, 30])
        target = temp_dir / "f.bin"
        with pytest.raises(OSError, match="ended after 70 bytes; expected 100 bytes"):
            ensure_url(url, target, retries=1, backoff=0)
        assert not target.exists()
        assert target.with_name("f.bin.part").stat().st_size == 70
        ensure_url(url, target, retries=0)
        assert target.read_bytes() == self.payload
        assert ranges[-1] == "bytes=70-"

    def test_restarts_when_server_ignores_range(self, serve, temp_dir):
        url, _ = serve([], honour_range=False)
        target = temp_dir / "f.bin"
        target.with_name("f.bin.part").write_bytes(b"stale")
        assert ensure_url(url, target).read_bytes() == self.payload

    def test_force_discards_part(self, serve, temp_dir):
        url, ranges = serve([])
        target = temp_dir / "f.bin"
        target.with_name("f.bin.part").write_bytes(b"stale")
        ensure_url(url, target, force=True)
        assert ranges == [None]
        assert target.read_bytes() == self.payload


class TestConnectFailure:
    """urlopen itself fails (no server socket needed)."""

    @staticmethod
    def _ok_response(content: bytes):
        resp = Mock()
        resp.read = Mock(side_effect=[content, b""])
        resp.getheader = Mock(return_value=str(len(content)))
        resp.__enter__ = Mock(return_value=resp)
        resp.__exit__ = Mock(return_value=None)
        return resp

    def test_refused_connection_is_retried_after_backoff(self, temp_dir):
        refused = urllib.error.URLError(ConnectionRefusedError(111, "refused"))
        with (
            patch(
                "urllib.request.urlopen",
                side_effect=[refused, self._ok_response(b"abc")],
            ),
            patch("fairfetched.utils.ensure.time.sleep") as sleep,
        ):
            path = ensure_url("http://example.com/f.bin", temp_dir / "f.bin")
        assert path.read_bytes() == b"abc"
        sleep.assert_called_once_with(5.0)

    def test_gives_up_after_retries(self, temp_dir):
        refused = urllib.error.URLError(ConnectionRefusedError(111, "refused"))
        with (
            patch("urllib.request.urlopen", side_effect=refused) as urlopen,
            pytest.raises(urllib.error.URLError),
        ):
            ensure_url(
                "http://example.com/f.bin", temp_dir / "f.bin", retries=2, backoff=0
            )
        assert urlopen.call_count == 3

    def test_http_404_is_not_retried(self, temp_dir):
        not_found = urllib.error.HTTPError(
            "http://example.com/f.bin", 404, "nf", Message(), None
        )
        with (
            patch("urllib.request.urlopen", side_effect=not_found) as urlopen,
            pytest.raises(urllib.error.HTTPError),
        ):
            ensure_url("http://example.com/f.bin", temp_dir / "f.bin", backoff=0)
        assert urlopen.call_count == 1


class TestDiskSpace:
    """A 100 B disk with a 10 B margin, and a 20 B download."""

    @staticmethod
    def _download(temp_dir, free: int):
        mock_resp = Mock()
        mock_resp.read = Mock(side_effect=[b"x" * 20, b""])
        mock_resp.getheader = Mock(return_value="20")
        mock_resp.__enter__ = Mock(return_value=mock_resp)
        mock_resp.__exit__ = Mock(return_value=None)
        usage = Mock(total=100, free=free)
        with (
            patch("urllib.request.urlopen", return_value=mock_resp),
            patch("fairfetched.utils.ensure.shutil.disk_usage", return_value=usage),
        ):
            return ensure_url("http://example.com/f.bin", temp_dir / "f.bin")

    def test_warns_when_under_margin_after_download(self, temp_dir, caplog):
        with caplog.at_level("WARNING", logger="fairfetched.utils.ensure"):
            path = self._download(temp_dir, free=29)  # 9 B left
        assert "leaves" in caplog.text
        assert path.exists()  # a warning, not a refusal

    def test_silent_when_margin_is_kept(self, temp_dir, caplog):
        with caplog.at_level("WARNING", logger="fairfetched.utils.ensure"):
            self._download(temp_dir, free=30)  # 10 B left
        assert caplog.text == ""

    def test_downloads_when_it_fits_exactly(self, temp_dir):
        assert self._download(temp_dir, free=20).exists()  # 0 B left

    def test_raises_when_download_does_not_fit(self, temp_dir):
        with pytest.raises(OSError, match="does not fit") as exc:
            self._download(temp_dir, free=19)  # 1 B short
        assert exc.value.errno == errno.ENOSPC
        assert list(temp_dir.iterdir()) == []  # nothing written


def test_ensure_url_binary_file(temp_dir):
    """Test that ensure_url correctly handles binary files."""
    target_path = temp_dir / "binary.bin"
    binary_content = bytes(range(256))

    mock_resp = Mock()
    mock_resp.read = Mock(side_effect=[binary_content, b""])
    mock_resp.getheader = Mock(return_value=str(len(binary_content)))
    mock_resp.__enter__ = Mock(return_value=mock_resp)
    mock_resp.__exit__ = Mock(return_value=None)

    with patch("urllib.request.urlopen", return_value=mock_resp):
        _ = ensure_url("http://example.com/binary.bin", target_path)

    # Verify binary content is preserved
    assert target_path.read_bytes() == binary_content

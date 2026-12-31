from pathlib import Path
from typing import Protocol

from polars import LazyFrame


class DatasetGetModule(Protocol):
    """What ``get.dataset._Base`` needs of each source module in ``fairfetched.get``."""

    __name__: str
    __file__: str

    def available_versions(self) -> tuple[str, ...]:
        """returns available versions of database, oldest first"""
        ...

    def latest(self) -> str:
        """returns latest version of database"""
        ...

    def source_urls(self, version: str) -> dict[str, str]:
        """Return the source URLs for a database version."""
        ...

    def ensure_raw_files(
        self, version: str, raw_dir: Path | str | None = None, force: bool = False
    ) -> dict[str, Path]:
        """Download raw files for a version and return their paths; ``force``
        downloads them again."""
        ...

    def ensure_parquet_tables(
        self,
        raw_paths: dict[str, Path],
        table_dir: Path | str | None = None,
        force: bool = False,
    ) -> dict[str, Path]:
        """Convert raw files to Parquet table files and return their paths; ``force``
        converts them again."""
        ...

    def cleanly_scan_parquet_tables(
        self, parquet_paths: dict[str, Path]
    ) -> dict[str, LazyFrame]:
        """Scan table files and apply dataset-specific cleanup."""
        ...

    def build_views(self, parquet_paths: dict[str, Path]) -> dict[str, LazyFrame]:
        """Build comprehensive lazy views through joins and pivots."""
        ...

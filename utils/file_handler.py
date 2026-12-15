"""File-name helpers. Uploads are processed in memory and are never written to disk."""
import re
from pathlib import Path


def safe_stem(filename: str, default: str = "document") -> str:
    """Return a filesystem-safe base name for download file names."""
    stem = Path(filename or "").stem
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return stem[:60] or default

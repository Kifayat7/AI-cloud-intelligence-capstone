"""Input validation for uploaded files and text."""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from config.settings import ALLOWED_EXTENSIONS, MAX_FILE_SIZE_MB, MAX_TEXT_CHARS

# First bytes of genuine files ("magic numbers"). Stops a renamed .exe pretending to be a .png.
_SIGNATURES = {
    ".pdf": (b"%PDF",),
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
}


@dataclass
class ValidationResult:
    ok: bool
    message: str = ""
    extension: str = ""


def validate_upload(filename: str, data: bytes, allowed: Optional[set] = None) -> ValidationResult:
    allowed = allowed or ALLOWED_EXTENSIONS
    ext = Path(filename or "").suffix.lower()
    if ext not in allowed:
        names = ", ".join(sorted(e.lstrip(".").upper() for e in allowed))
        return ValidationResult(False, f"Unsupported file type '{ext or 'none'}'. Allowed types: {names}.")
    if not data:
        return ValidationResult(False, "The file is empty.")
    size_mb = len(data) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        return ValidationResult(False, f"File is {size_mb:.1f} MB. The limit is {MAX_FILE_SIZE_MB} MB.")
    if not any(data.startswith(sig) for sig in _SIGNATURES[ext]):
        return ValidationResult(False, f"The file content does not look like a real {ext.upper().lstrip('.')} file.")
    return ValidationResult(True, "File is valid.", ext)


def validate_text(text: str, min_chars: int = 3) -> ValidationResult:
    if text is None or not text.strip():
        return ValidationResult(False, "Please enter some text first.")
    if len(text.strip()) < min_chars:
        return ValidationResult(False, f"Text is too short (minimum {min_chars} characters).")
    if len(text) > MAX_TEXT_CHARS:
        return ValidationResult(False, f"Text is too long ({len(text):,} characters). The limit is {MAX_TEXT_CHARS:,}.")
    return ValidationResult(True, "Text is valid.")

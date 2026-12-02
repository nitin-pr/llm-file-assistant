"""File system tools for reading, listing, writing, and searching resume files.

Each public function returns a plain dict (or list of dicts) so results can be
serialized directly as LLM tool-call results.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}


def _error(message: str) -> dict:
    """Shared failure shape every public function returns instead of raising."""
    return {"success": False, "error": message}


def _read_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _read_pdf(path: Path) -> str:
    # Imported lazily so importing fs_tools doesn't require pypdf/python-docx
    # unless a .pdf/.docx file is actually read.
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    # extract_text() can return None for an image-only/unparsable page.
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def _read_docx(path: Path) -> str:
    from docx import Document

    document = Document(str(path))
    return "\n".join(paragraph.text for paragraph in document.paragraphs)


def read_file(filepath: str) -> dict:
    """Read a resume file (.pdf, .txt, or .docx) and extract its text content.

    Returns a dict with keys: success, filepath, content, metadata
    (extension, size_bytes, modified, word_count). On failure, returns
    {"success": False, "error": "..."}.
    """
    path = Path(filepath)

    # Check existence/type/extension up front so callers get a clear reason
    # for failure instead of a raw exception from the underlying parser.
    if not path.exists():
        return _error(f"File not found: {filepath}")
    if not path.is_file():
        return _error(f"Not a file: {filepath}")

    extension = path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        return _error(
            f"Unsupported file type '{extension}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    readers = {".txt": _read_txt, ".pdf": _read_pdf, ".docx": _read_docx}
    try:
        content = readers[extension](path)
    except Exception as exc:
        # Covers corrupt/password-protected files, parser errors, etc.
        return _error(f"Failed to read '{filepath}': {exc}")

    stat = path.stat()
    return {
        "success": True,
        "filepath": str(path),
        "content": content,
        "metadata": {
            "extension": extension,
            "size_bytes": stat.st_size,
            "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
            "word_count": len(content.split()),
        },
    }


def list_files(directory: str, extension: Optional[str] = None) -> list:
    """List files in a directory, optionally filtered by extension (e.g. '.pdf').

    Returns a list of dicts with keys: name, path, extension, size_bytes, modified.
    On failure, returns a single-item list: [{"success": False, "error": "..."}].
    """
    path = Path(directory)

    # Returned as a single-item list (not a bare dict) so the return type
    # stays "list of dicts" either way, which keeps callers simple.
    if not path.exists():
        return [_error(f"Directory not found: {directory}")]
    if not path.is_dir():
        return [_error(f"Not a directory: {directory}")]

    # Normalize "txt" and ".txt" to the same thing.
    if extension and not extension.startswith("."):
        extension = f".{extension}"

    results = []
    for entry in sorted(path.iterdir()):
        if not entry.is_file():
            continue
        if extension and entry.suffix.lower() != extension.lower():
            continue
        stat = entry.stat()
        results.append(
            {
                "name": entry.name,
                "path": str(entry),
                "extension": entry.suffix.lower(),
                "size_bytes": stat.st_size,
                "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
            }
        )
    return results


def write_file(filepath: str, content: str) -> dict:
    """Write text content to a file, creating parent directories if needed.

    Returns: {"success": bool, "filepath": str, "bytes_written": int} or
    {"success": False, "error": "..."} on failure.
    """
    path = Path(filepath)
    try:
        # exist_ok=True so writing to an already-existing directory doesn't error.
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    except Exception as exc:
        return _error(f"Failed to write '{filepath}': {exc}")

    return {
        "success": True,
        "filepath": str(path),
        "bytes_written": len(content.encode("utf-8")),
    }


def search_in_file(filepath: str, keyword: str, context_chars: int = 60) -> dict:
    """Case-insensitively search a file's text content for a keyword.

    Returns: {"success": bool, "filepath": str, "keyword": str, "match_count": int,
    "matches": [{"line_number": int, "context": str}, ...]} or
    {"success": False, "error": "..."} on failure (e.g. unreadable file).
    """
    # Reuse read_file so search works across .txt/.pdf/.docx uniformly and
    # inherits the same error handling (missing file, unsupported type, etc.)
    read_result = read_file(filepath)
    if not read_result["success"]:
        return read_result

    content = read_result["content"]
    keyword_lower = keyword.lower()
    matches = []

    for line_number, line in enumerate(content.splitlines(), start=1):
        line_lower = line.lower()
        start = 0
        # Walk all occurrences on the line, not just the first, advancing
        # past each match so overlapping/repeated keywords are all found.
        while True:
            idx = line_lower.find(keyword_lower, start)
            if idx == -1:
                break
            ctx_start = max(0, idx - context_chars)
            ctx_end = min(len(line), idx + len(keyword) + context_chars)
            matches.append(
                {
                    "line_number": line_number,
                    "context": line[ctx_start:ctx_end].strip(),
                }
            )
            start = idx + len(keyword_lower)

    return {
        "success": True,
        "filepath": str(Path(filepath)),
        "keyword": keyword,
        "match_count": len(matches),
        "matches": matches,
    }

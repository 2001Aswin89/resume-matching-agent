"""
Filesystem tools for the Resume Matching Agent.
"""

from datetime import datetime
from pathlib import Path

from docx import Document
from langchain_core.tools import tool
from pypdf import PdfReader


@tool
def read_file(filepath: str) -> dict:
    """
    Read a supported text, DOCX, or PDF file.

    Args:
        filepath: Path to the file to read.

    Returns:
        A dictionary containing success status, file content,
        metadata, and an error message if the operation failed.
    """
    try:
        path = Path(filepath)

        if not path.exists():
            return {
                "success": False,
                "content": "",
                "metadata": {},
                "error": "File not found.",
            }

        extension = path.suffix.lower()

        if extension == ".txt":
            content = path.read_text(encoding="utf-8")

        elif extension == ".docx":
            document = Document(path)

            content = "\n".join(
                paragraph.text
                for paragraph in document.paragraphs
            )

        elif extension == ".pdf":
            reader = PdfReader(str(path))
            pages = []

            for page in reader.pages:
                text = page.extract_text()

                if text:
                    pages.append(text.strip())

            content = "\n\n".join(pages)

            if not content.strip():
                return {
                    "success": False,
                    "content": "",
                    "metadata": {},
                    "error": (
                        "PDF was opened successfully, but no "
                        "extractable text was found."
                    ),
                }

        else:
            return {
                "success": False,
                "content": "",
                "metadata": {},
                "error": f"Unsupported file type: {extension}",
            }

        metadata = {
            "filename": path.name,
            "filepath": str(path.resolve()),
            "extension": extension,
            "size_bytes": path.stat().st_size,
            "modified": datetime.fromtimestamp(
                path.stat().st_mtime
            ).isoformat(),
        }

        return {
            "success": True,
            "content": content,
            "metadata": metadata,
            "error": None,
        }

    except Exception as exc:
        return {
            "success": False,
            "content": "",
            "metadata": {},
            "error": str(exc),
        }


@tool
def list_files(
    directory: str,
    extension: str = None,
) -> list:
    """
    List files in a directory.

    Args:
        directory: Directory to inspect.
        extension: Optional file extension filter such as
            ".txt" or "pdf".

    Returns:
        A list of dictionaries containing file name, path,
        size, and modification time.
    """
    try:
        path = Path(directory)

        if not path.exists() or not path.is_dir():
            return []

        if extension:
            extension = extension.lower()

            if not extension.startswith("."):
                extension = "." + extension

        files = []

        for file in sorted(path.iterdir()):

            if not file.is_file():
                continue

            if extension and file.suffix.lower() != extension:
                continue

            files.append(
                {
                    "name": file.name,
                    "path": str(file.resolve()),
                    "size_bytes": file.stat().st_size,
                    "modified": datetime.fromtimestamp(
                        file.stat().st_mtime
                    ).isoformat(),
                }
            )

        return files

    except Exception:
        return []


@tool
def write_file(
    filepath: str,
    content: str,
) -> dict:
    """
    Write text content to a file.

    Args:
        filepath: Destination file path.
        content: Text content to write.

    Returns:
        A dictionary containing success status, resolved path,
        and an error message if the operation failed.
    """
    try:
        path = Path(filepath)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        path.write_text(
            content,
            encoding="utf-8",
        )

        return {
            "success": True,
            "path": str(path.resolve()),
            "error": None,
        }

    except Exception as exc:
        return {
            "success": False,
            "path": filepath,
            "error": str(exc),
        }


@tool
def search_in_file(
    filepath: str,
    keyword: str,
) -> dict:
    """
    Search for a keyword inside a supported file.

    Args:
        filepath: File to search.
        keyword: Keyword or phrase to find.

    Returns:
        A dictionary containing matching line numbers,
        matching line context, and the total match count.
    """
    file_result = read_file.invoke(
        {"filepath": filepath}
    )

    if not file_result["success"]:
        return {
            "success": False,
            "matches": [],
            "count": 0,
        }

    keyword_lower = keyword.lower()
    matches = []

    lines = file_result["content"].splitlines()

    for line_number, line in enumerate(
        lines,
        start=1,
    ):
        if keyword_lower in line.lower():
            matches.append(
                {
                    "line": line_number,
                    "context": line.strip(),
                }
            )

    return {
        "success": True,
        "matches": matches,
        "count": len(matches),
    }
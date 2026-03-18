"""
utils/parser.py
---------------
PDF text extraction utilities using pdfplumber.
Accepts both file paths (str/Path) and file-like objects.
"""

import io
import logging
from pathlib import Path
from typing import Union

import pdfplumber

logger = logging.getLogger(__name__)


def extract_text(pdf_input: Union[str, Path, io.IOBase, bytes]) -> str:
    """
    Extract plain text from a PDF file or file-like object.

    Handles:
    - File path strings (e.g., "/path/to/resume.pdf")
    - pathlib.Path objects
    - File-like objects (e.g., from Flask's request.files)
    - Raw bytes

    Args:
        pdf_input: A file path, Path object, file-like object, or bytes.

    Returns:
        Extracted text as a single string. Returns empty string on failure.

    Raises:
        ValueError: If the input type is unsupported.
    """
    text_parts: list[str] = []

    try:
        # Determine how to open based on input type
        if isinstance(pdf_input, (str, Path)):
            path = Path(pdf_input)
            if not path.exists():
                raise FileNotFoundError(f"PDF not found: {path}")
            pdf_file = pdfplumber.open(str(path))

        elif isinstance(pdf_input, bytes):
            # Wrap raw bytes in a BytesIO object
            pdf_file = pdfplumber.open(io.BytesIO(pdf_input))

        elif hasattr(pdf_input, "read"):
            # File-like object (e.g., from Flask upload)
            pdf_file = pdfplumber.open(pdf_input)

        else:
            raise ValueError(
                f"Unsupported input type: {type(pdf_input)}. "
                "Expected str, Path, bytes, or file-like object."
            )

        # Extract text page by page
        with pdf_file as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                try:
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(page_text)
                except Exception as page_err:
                    # Skip problematic pages but continue processing
                    logger.warning("Could not extract page %d: %s", page_num, page_err)
                    continue

    except FileNotFoundError as e:
        logger.error("PDF not found: %s", e)
        return ""
    except Exception as e:
        logger.error("Error reading PDF: %s", e)
        return ""

    full_text = "\n".join(text_parts).strip()

    if not full_text:
        logger.warning("No text extracted from PDF (possibly scanned/image-based).")

    return full_text


def is_valid_pdf(pdf_input: Union[str, Path, io.IOBase, bytes]) -> bool:
    """
    Check if the provided input is a readable, non-empty PDF.

    Args:
        pdf_input: A file path, Path object, file-like object, or bytes.

    Returns:
        True if text can be extracted successfully, False otherwise.
    """
    text = extract_text(pdf_input)
    return len(text.strip()) > 0

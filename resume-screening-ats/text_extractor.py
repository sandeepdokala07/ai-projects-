"""
text_extractor.py
------------------
Handles raw text extraction from resumes uploaded in PDF, DOCX, or TXT format.
"""

import io
import PyPDF2
import docx


def extract_text_from_pdf(file) -> str:
    """Extract raw text from a PDF file-like object."""
    reader = PyPDF2.PdfReader(file)
    text = []
    for page in reader.pages:
        content = page.extract_text()
        if content:
            text.append(content)
    return "\n".join(text)


def extract_text_from_docx(file) -> str:
    """Extract raw text from a DOCX file-like object."""
    document = docx.Document(file)
    return "\n".join(p.text for p in document.paragraphs if p.text.strip())


def extract_text_from_txt(file) -> str:
    """Extract raw text from a plain text file-like object."""
    raw = file.read()
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="ignore")
    return raw


def extract_text(file, filename: str) -> str:
    """
    Dispatch to the correct extractor based on file extension.

    Parameters
    ----------
    file : file-like object (bytes stream)
    filename : original filename, used to infer type

    Returns
    -------
    str : cleaned raw text content
    """
    ext = filename.lower().split(".")[-1]

    if ext == "pdf":
        raw_text = extract_text_from_pdf(file)
    elif ext == "docx":
        raw_text = extract_text_from_docx(file)
    elif ext == "txt":
        raw_text = extract_text_from_txt(file)
    else:
        raise ValueError(f"Unsupported file type: .{ext}")

    return clean_text(raw_text)


def clean_text(text: str) -> str:
    """Basic normalization: collapse whitespace, strip odd control chars."""
    if not text:
        return ""
    text = text.replace("\x00", " ")
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    return "\n".join(lines)

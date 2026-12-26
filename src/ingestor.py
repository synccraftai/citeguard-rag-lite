"""
Paragraph-Aware Overlapping Document Ingestor (PDF / Markdown / TXT)

Preserves exact source provenance metadata per chunk:
- doc_id, chunk_id, filename, page_num, section_title, char_start, char_end, text
"""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from pypdf import PdfReader


@dataclass
class DocumentChunk:
    doc_id: str
    chunk_id: str
    filename: str
    page_num: int
    section_title: str
    char_start: int
    char_end: int
    text: str


def _make_doc_id(filename: str, raw_bytes: bytes) -> str:
    digest = hashlib.sha256(filename.encode("utf-8") + raw_bytes[:4096]).hexdigest()[:8]
    stem = re.sub(r"[^a-zA-Z0-9]+", "_", Path(filename).stem).strip("_").lower()[:24]
    return f"{stem}_{digest}"


def _chunk_section_text(
    *,
    doc_id: str,
    filename: str,
    page_num: int,
    section_title: str,
    text: str,
    base_offset: int,
    chunk_size: int = 520,
    overlap: int = 100,
    counter_start: int = 1,
) -> List[DocumentChunk]:
    clean = text.strip()
    if not clean:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", clean) if p.strip()]
    chunks: List[DocumentChunk] = []
    cur_parts: List[str] = []
    cur_len = 0
    chunk_start = base_offset
    cursor = base_offset
    idx = counter_start

    def flush(buf: List[str], start_pos: int) -> DocumentChunk:
        nonlocal idx
        joined = "\n\n".join(buf)
        cid = f"{doc_id}#c{idx:03d}"
        idx += 1
        return DocumentChunk(
            doc_id=doc_id,
            chunk_id=cid,
            filename=filename,
            page_num=page_num,
            section_title=section_title,
            char_start=start_pos,
            char_end=start_pos + len(joined),
            text=joined,
        )

    for para in paragraphs:
        p_len = len(para)
        if cur_parts and cur_len + p_len + 2 > chunk_size:
            chunks.append(flush(cur_parts, chunk_start))
            # Keep trailing overlap snippet from previous chunk if useful
            tail = cur_parts[-1]
            if len(tail) > overlap:
                overlap_text = tail[-overlap:].lstrip()
                cur_parts = [overlap_text]
                cur_len = len(overlap_text)
                chunk_start = max(base_offset, cursor - len(overlap_text))
            else:
                cur_parts = [tail]
                cur_len = len(tail)
                chunk_start = max(base_offset, cursor - len(tail))

        cur_parts.append(para)
        cur_len += p_len + 2
        cursor += p_len + 2

    if cur_parts:
        chunks.append(flush(cur_parts, chunk_start))
    return chunks


def _ingest_markdown_or_text(raw_text: str, filename: str, doc_id: str, chunk_size: int, overlap: int) -> List[DocumentChunk]:
    lines = raw_text.replace("\r\n", "\n").split("\n")
    sections: List[tuple[str, str, int]] = []
    cur_title = "Overview"
    cur_lines: List[str] = []
    offset = 0
    sec_start = 0

    for line in lines:
        hdr = re.match(r"^(#{1,4})\s+(.+)$", line.strip())
        if hdr:
            if cur_lines:
                body = "\n".join(cur_lines).strip()
                if body:
                    sections.append((cur_title, body, sec_start))
            cur_title = hdr.group(2).strip()
            cur_lines = []
            sec_start = offset
        else:
            cur_lines.append(line)
        offset += len(line) + 1

    if cur_lines:
        body = "\n".join(cur_lines).strip()
        if body:
            sections.append((cur_title, body, sec_start))

    chunks: List[DocumentChunk] = []
    counter = 1
    for title, body, start in sections:
        new_chunks = _chunk_section_text(
            doc_id=doc_id,
            filename=filename,
            page_num=1,
            section_title=title,
            text=body,
            base_offset=start,
            chunk_size=chunk_size,
            overlap=overlap,
            counter_start=counter,
        )
        chunks.extend(new_chunks)
        counter += len(new_chunks)
    return chunks


def _ingest_pdf_bytes(raw_bytes: bytes, filename: str, doc_id: str, chunk_size: int, overlap: int) -> List[DocumentChunk]:
    reader = PdfReader(io.BytesIO(raw_bytes))
    if reader.is_encrypted:
        raise ValueError(f"PDF '{filename}' is encrypted and cannot be indexed.")
    chunks: List[DocumentChunk] = []
    counter = 1
    offset = 0
    for page_idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        new_chunks = _chunk_section_text(
            doc_id=doc_id,
            filename=filename,
            page_num=page_idx,
            section_title=f"Page {page_idx}",
            text=text,
            base_offset=offset,
            chunk_size=chunk_size,
            overlap=overlap,
            counter_start=counter,
        )
        chunks.extend(new_chunks)
        counter += len(new_chunks)
        offset += len(text) + 1
    return chunks


def ingest_bytes(
    raw_bytes: bytes,
    filename: str,
    *,
    chunk_size: int = 520,
    overlap: int = 100,
) -> List[DocumentChunk]:
    """Ingest PDF, Markdown, or plain-text bytes into provenance-preserving chunks."""
    ext = Path(filename).suffix.lower()
    doc_id = _make_doc_id(filename, raw_bytes)
    if ext == ".pdf":
        return _ingest_pdf_bytes(raw_bytes, filename, doc_id, chunk_size, overlap)
    text = raw_bytes.decode("utf-8", errors="replace")
    return _ingest_markdown_or_text(text, filename, doc_id, chunk_size, overlap)


def ingest_directory(directory: Path, *, chunk_size: int = 520, overlap: int = 100) -> List[DocumentChunk]:
    """Recursively load all .md, .txt, and .pdf files inside `directory`."""
    all_chunks: List[DocumentChunk] = []
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".md", ".txt", ".pdf"}:
            continue
        all_chunks.extend(ingest_bytes(path.read_bytes(), path.name, chunk_size=chunk_size, overlap=overlap))
    return all_chunks

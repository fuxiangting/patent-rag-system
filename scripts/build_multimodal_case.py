"""Build a real multimodal patent case from public patent PDFs.

Inputs (downloaded manually into data/raw_patents/):
  - CN116390940A.pdf : Chinese PCT application, scanned pages (no text layer)
  - US6285999.pdf    : PageRank patent, text layer + drawing pages

Outputs:
  - data/multimodal/CN116390940A.json
  - data/multimodal/US6285999.json
  - data/multimodal/images/<patent_id>/page_<n>.png
  - data/multimodal/images/<patent_id>/page_<n>_img_<k>.<ext>

The script runs real OCR with RapidOCR (ONNX) and keeps page/modal metadata so
the retrieval UI can show text, scanned pages, tables and figures as evidence.

Usage:
    python scripts/build_multimodal_case.py --force
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import pymupdf
from rapidocr_onnxruntime import RapidOCR

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw_patents"
OUT = ROOT / "data" / "multimodal"
IMAGES = OUT / "images"

CJK_RE = re.compile(r"[一-鿿]")


@dataclass
class PatentMeta:
    patent_id: str
    title: str
    language: str
    domain: str
    applicant: str = ""
    ipc: str = ""
    publication_date: str = ""
    source_pdf: str = ""
    notes: str = ""


@dataclass
class PageResult:
    page: int
    image: str
    text: str
    native_text: str
    ocr_confidence: float
    modality: str
    section: str
    bbox: List[float] = field(default_factory=list)
    figures: List[str] = field(default_factory=list)


@dataclass
class ChunkResult:
    chunk_id: str
    patent_id: str
    title: str
    content: str
    section: str
    page: int
    modality: str
    image: str
    figures: List[str]
    bbox: List[float]
    ocr_confidence: float
    language: str
    metadata: Dict[str, Any] = field(default_factory=dict)


def clean_ocr_text(text: str) -> str:
    """Remove page headers/footers and normalize OCR line breaks."""
    lines: List[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if re.match(r"^(WO\s*20\d{2}/\d{5,6}|PCT/CN\d{4}/\d+)\s*$", line):
            continue
        if re.match(r"^WO\s*20\d{2}/\d{5,6}\s+PCT/CN\d{4}/\d+", line):
            continue
        if re.match(r"^\d{1,3}$", line):
            continue
        if re.match(r"^Sheet\s+\d+\s+of\s+\d+$", line, re.I):
            continue
        lines.append(line)
    text = "\n".join(lines)
    # Join CJK lines that were split mid-sentence; keep Latin paragraph breaks.
    text = re.sub(r"(?<=[一-鿿])\n(?=[一-鿿])", "", text)
    return text.strip()


def detect_section(text: str, page: int) -> str:
    """Infer the patent section from OCR/native text."""
    patterns = [
        # "29 Claims, 3 Drawing Sheets" on a US front page must not be
        # mistaken for the claims section; require a header-like match.
        ("claims", r"(权利要求书|^\s*CLAIMS\s*$|What is claimed|We claim)"),
        ("technical_field", r"(技术领域|TECHNICAL FIELD)"),
        ("background", r"(背景技术|BACKGROUND)"),
        ("invention_content", r"(发明内容|SUMMARY OF THE INVENTION|SUMMARY)"),
        ("drawings", r"(附图说明|BRIEF DESCRIPTION OF THE DRAWINGS)"),
        ("detailed_description", r"(具体实施方式|DETAILED DESCRIPTION|实施例|EMBODIMENTS)"),
        ("abstract", r"(摘要|ABSTRACT)"),
    ]
    for name, pattern in patterns:
        if re.search(pattern, text, re.I):
            return name
    if page <= 3:
        return "front_page"
    return "description"


def detect_modality(text: str, page: int, figures: List[str], native_text: str = "") -> str:
    """Heuristic text/table/figure classification for page-level evidence."""
    low = text.lower()
    figure_signals = ["图1", "图2", "图3", "fig.", "figure", "sheet", "drawing", "附图"]
    table_signals = ["表1", "表2", "table", "seq id no", "hplc", "sec-hplc"]
    numbers = len(re.findall(r"\d+(?:\.\d+)?\s*(?:%|mg|ml|nm|°c|℃|mm|μm|kda|min|h)", text, re.I))
    if figures and len(text) < 500:
        return "figure"
    if any(sig in low for sig in figure_signals) and len(text) < 600:
        return "figure"
    if any(sig in low for sig in table_signals) or numbers >= 8:
        return "table"
    if not text.strip() and figures:
        return "figure"
    return "text"


def native_text_from_blocks(page: pymupdf.Page) -> str:
    """Extract the PDF text layer in column-aware reading order.

    ``page.get_text()`` interleaves the left/right columns of a patent front
    page, producing sentences such as "Various aspects ... provide Systems".
    ``get_text("blocks")`` keeps each paragraph as a block; joining its lines
    and reading the left column before the right column preserves sentences.
    """
    blocks = page.get_text("blocks")
    mid = page.rect.width / 2.0
    # (column index, y, x): left column first, then right column, top-to-bottom.
    ordered = sorted(blocks, key=lambda b: (1 if b[0] >= mid else 0, b[1], b[0]))
    paragraphs: List[str] = []
    for block in ordered:
        raw = str(block[4] or "").strip()
        if not raw:
            continue
        # Re-join hyphenated line breaks ("impor-\ntance" -> "importance").
        raw = re.sub(r"-\n(?=[a-z])", "", raw)
        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        if not lines:
            continue
        paragraphs.append(" ".join(lines))
    return "\n\n".join(paragraphs)


def chunk_page_text(text: str, page: int, max_chars: int = 520, overlap: int = 60) -> List[str]:
    """Split page text into paragraph/sentence-aware chunks with overlap."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    # Prefer paragraph/sentence boundaries; fall back to a sliding window.
    parts = re.split(r"(?<=[。！？\.\;\n])", text)
    chunks: List[str] = []
    current = ""
    for part in parts:
        if not part:
            continue
        if len(current) + len(part) <= max_chars:
            current += part
        else:
            if current:
                chunks.append(current.strip())
            if len(part) > max_chars:
                start = 0
                while start < len(part):
                    chunks.append(part[start:start + max_chars].strip())
                    start += max_chars - overlap
                current = ""
            else:
                current = current[-overlap:] + part if current else part
    if current.strip():
        chunks.append(current.strip())
    return [c for c in chunks if len(c) >= 30]


def extract_embedded_images(doc: pymupdf.Document, page: pymupdf.Page, patent_id: str, page_no: int) -> List[str]:
    """Extract non-tiny embedded images from a page."""
    saved: List[str] = []
    page_area = max(1.0, page.rect.width * page.rect.height)
    for idx, img in enumerate(page.get_images(full=True)):
        xref = img[0]
        try:
            info = doc.extract_image(xref)
            data = info.get("image")
            if not data or len(data) < 12_000:
                continue
            # Skip a full-page scan: we already save the rendered page image.
            if info.get("width", 0) * info.get("height", 0) >= page_area * 3:
                continue
            ext = info.get("ext", "png")
            path = IMAGES / patent_id / f"page_{page_no}_img_{idx}.{ext}"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            saved.append(str(path.relative_to(ROOT)))
        except Exception:
            continue
    return saved


def parse_pdf(
    pdf_path: Path,
    meta: PatentMeta,
    engine: RapidOCR,
    max_pages: int,
    *,
    ocr_pages: Optional[int] = None,
    use_native_text: bool = False,
) -> Dict[str, Any]:
    """OCR/parse a PDF, save page/figure images and build multimodal chunks.

    ``ocr_pages`` limits OCR to the first N pages; later pages use the PDF text
    layer (for patents such as US6285999 where only front/drawing pages need
    OCR).  ``use_native_text`` prefers the text layer when it is substantially
    longer than OCR output.
    """
    doc = pymupdf.open(str(pdf_path))
    IMAGES.mkdir(parents=True, exist_ok=True)
    pages: List[PageResult] = []
    chunks: List[ChunkResult] = []
    count = min(max_pages, doc.page_count)
    ocr_limit = min(ocr_pages if ocr_pages is not None else count, count)
    print(f"[{meta.patent_id}] pages: {count}/{doc.page_count}, OCR first {ocr_limit}")

    for page_index in range(count):
        page_no = page_index + 1
        page = doc[page_index]
        page_dir = IMAGES / meta.patent_id
        page_dir.mkdir(parents=True, exist_ok=True)
        page_image = page_dir / f"page_{page_no}.png"
        pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
        pix.save(str(page_image))
        native_text = native_text_from_blocks(page)

        started = time.time()
        confidence = 0.0
        text = ""
        if page_no <= ocr_limit:
            result, _ = engine(str(page_image))
            boxes = result or []
            texts = [str(item[1]).strip() for item in boxes if len(item) > 1 and str(item[1]).strip()]
            confidence = (
                sum(float(item[2]) for item in boxes if len(item) > 2) / len(boxes)
                if boxes else 0.0
            )
            raw_text = "\n".join(texts)
            text = clean_ocr_text(raw_text)
        if use_native_text and len(native_text) >= 120:
            # A real text layer preserves sentences and reading order far
            # better than OCR.  Short drawing pages (<120 chars) still use
            # OCR so figure labels are captured.
            text = native_text
            confidence = 0.0
        if not text:
            text = clean_ocr_text(native_text)
        figures = extract_embedded_images(doc, page, meta.patent_id, page_no)
        modality = detect_modality(text, page_no, figures, native_text)
        section = detect_section(text or native_text, page_no)
        pages.append(
            PageResult(
                page=page_no,
                image=str(page_image.relative_to(ROOT)),
                text=text,
                native_text=native_text,
                ocr_confidence=round(confidence, 4),
                modality=modality,
                section=section,
                bbox=[round(page.rect.x0, 1), round(page.rect.y0, 1), round(page.rect.x1, 1), round(page.rect.y1, 1)],
                figures=figures,
            )
        )

        page_chunks = chunk_page_text(text or native_text, page_no)
        if not page_chunks and figures:
            page_chunks = [""]
        for idx, content in enumerate(page_chunks):
            chunk_id = f"{meta.patent_id}-p{page_no}-c{idx + 1}"
            chunks.append(
                ChunkResult(
                    chunk_id=chunk_id,
                    patent_id=meta.patent_id,
                    title=meta.title,
                    content=content,
                    section=section,
                    page=page_no,
                    modality=modality if content else "figure",
                    image=str(page_image.relative_to(ROOT)),
                    figures=figures,
                    bbox=[0.0, 0.0, round(page.rect.width, 1), round(page.rect.height, 1)],
                    ocr_confidence=round(confidence, 4),
                    language=meta.language,
                    metadata={
                        "domain": meta.domain,
                        "applicant": meta.applicant,
                        "ipc": meta.ipc,
                        "publication_date": meta.publication_date,
                        "source_pdf": str(pdf_path.relative_to(ROOT)),
                        "page_modality": modality,
                        "native_text_available": bool(native_text),
                    },
                )
            )
        print(
            f"  p{page_no:02d} chars={len(text):5d} conf={confidence:.3f} "
            f"modality={modality} section={section} figures={len(figures)} "
            f"native={bool(native_text)} ({time.time()-started:.1f}s)"
        )

    doc.close()
    payload = {
        "patent": asdict(meta),
        "pages": [asdict(p) for p in pages],
        "chunks": [asdict(c) for c in chunks],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"{meta.patent_id}.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{meta.patent_id}] wrote {out_path} ({len(pages)} pages, {len(chunks)} chunks)")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--cn-pages", type=int, default=15)
    parser.add_argument("--us-pages", type=int, default=4)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    targets = [
        (
            RAW / "CN116390940A.pdf",
            PatentMeta(
                patent_id="CN116390940A",
                title="TGFBR2-ECD突变体及包含其的融合蛋白与应用",
                language="zh",
                domain="biomed",
                applicant="PCT/CN2021/119565",
                ipc="C07K14/705; A61K38/17",
                publication_date="2023-07-04",
                source_pdf="data/raw_patents/CN116390940A.pdf",
                notes="真实扫描件，正文无文本层，RapidOCR 识别；前 15 页示例。",
            ),
            args.cn_pages,
        ),
        (
            RAW / "US6285999.pdf",
            PatentMeta(
                patent_id="US6285999B1",
                title="Method for node ranking in a linked database",
                language="en",
                domain="computer",
                applicant="The Board of Trustees of the Leland Stanford Junior University",
                ipc="G06F17/30",
                publication_date="2001-09-04",
                source_pdf="data/raw_patents/US6285999.pdf",
                notes="PageRank 专利；附图页 OCR，正文使用 PDF 原生文本层。",
            ),
            args.us_pages,
        ),
    ]

    engine = RapidOCR()
    for pdf_path, meta, max_pages in targets:
        out_path = OUT / f"{meta.patent_id}.json"
        if out_path.exists() and not args.force:
            print(f"skip existing {out_path} (use --force to rebuild)")
            continue
        if not pdf_path.exists():
            print(f"missing {pdf_path}", file=sys.stderr)
            continue
        if meta.patent_id == "US6285999B1":
            # OCR the front/drawing pages; use the text layer for the rest.
            parse_pdf(
                pdf_path, meta, engine,
                max_pages=max(12, max_pages),
                ocr_pages=min(4, max_pages),
                use_native_text=True,
            )
        else:
            parse_pdf(pdf_path, meta, engine, max_pages)


if __name__ == "__main__":
    main()

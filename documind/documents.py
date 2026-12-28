import os
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import pymupdf as pdf


@dataclass(frozen=True)
class Chunk:
    name: str
    page: int
    text: str


def samples():
    return {p.name: p.read_bytes() for p in sorted(Path("examples").glob("*.pdf"))}


def page_batches(doc, progress, batch=10):
    for start in range(0, len(doc), batch):
        end = min(start + batch, len(doc))
        if progress:
            progress(f"Reading pages {start + 1}–{end} of {len(doc)}")
        for i in range(start, end):
            yield doc[i]
        pdf.TOOLS.store_shrink(50)


def extract(files, ocr=False, language="eng", progress=None):
    if not 1 <= len(files) <= 6 or sum(map(len, files.values())) > 50 * 1024**2:
        raise ValueError("Select 1–6 files totaling up to 50 MB.")
    seen = set()
    unique = {}
    pages = []
    warnings = []
    count = 0
    scanned = 0
    size = 0
    for name, blob in files.items():
        digest = sha256(blob).digest()
        if digest in seen:
            warnings.append(f"Skipped duplicate: {name}")
            continue
        seen.add(digest)
        if b"%PDF-" not in blob[:1024]:
            raise ValueError("Invalid PDF header.")
        try:
            with pdf.open(stream=blob, filetype="pdf") as doc:
                if doc.needs_pass:
                    raise ValueError("Unlock encrypted files before uploading.")
                count += len(doc)
                if count > 1000:
                    raise ValueError("Use up to 1,000 pages.")
                unique[name] = blob
                for page in page_batches(doc, progress):
                    text = page.get_text(sort=True).strip()
                    if (
                        not text
                        and ocr
                        and scanned < 200
                        and page.rect.get_area() < 1800000
                    ):
                        scanned += 1
                        try:
                            tp = page.get_textpage_ocr(
                                language=language,
                                dpi=150,
                                full=True,
                                tessdata=os.getenv("TESSDATA_PREFIX"),
                            )
                            text = page.get_text(textpage=tp).strip()
                        except Exception:
                            warnings.append(
                                "OCR unavailable. Check Tesseract language data."
                            )
                    if not text and scanned >= 200:
                        raise ValueError(
                            "OCR budget reached. Split scans into batches of up to 200 pages."
                        )
                    if not text:
                        warnings.append(f"Unreadable page: {name} · {page.number + 1}")
                        continue
                    size += len(text)
                    if size > 3000000:
                        raise ValueError("Use fewer pages (3,000,000 character limit).")
                    pages.append(Chunk(name, page.number + 1, text))
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("Cannot read this PDF. Try an unlocked copy.") from exc
    if not pages:
        raise ValueError("No readable text. Try OCR or a text PDF.")
    readable = {p.name for p in pages}
    return {n: b for n, b in unique.items() if n in readable}, pages, warnings


def sentences(text):
    return [
        s.strip() for s in re.split(r"(?<=[.!?。！？])\s+|\n\s*\n", text) if s.strip()
    ]


def split(pages, mode="Recursive", encoder=None):
    parts = []
    for p in pages:
        if mode == "Fixed":
            units = [
                p.text[i : i + 650]
                for i in range(0, len(p.text), 560)
                if i == 0 or i + 90 < len(p.text)
            ]
        else:
            lines = [
                s[i : i + 620] for s in sentences(p.text) for i in range(0, len(s), 620)
            ]
            vec = encoder(lines) if mode == "Semantic" and len(lines) > 1 else None
            units = []
            buf = ""
            for i, line in enumerate(lines):
                boundary = (
                    vec is not None
                    and i > 0
                    and len(buf) > 180
                    and vec[i] @ vec[i - 1] < 0.38
                )
                if buf and (boundary or len(buf) + len(line) > 650):
                    units.append(buf)
                    buf = ""
                buf = (buf + " " + line).strip()
            if buf:
                units.append(buf)
        parts.extend(
            Chunk(p.name, p.page, " ".join(t.split())) for t in units if t.strip()
        )
        if len(parts) > 6500:
            raise ValueError("More than 6,500 passages. Reduce the collection.")
    return parts


def preview(blob, page, quote=""):
    with pdf.open(stream=blob, filetype="pdf") as doc:
        p = doc[page - 1]
        for rect in p.search_for(quote)[:10] if quote else []:
            p.draw_rect(
                rect, fill=(1, 0.83, 0.14), fill_opacity=0.35, color=None, overlay=True
            )
        return p.get_pixmap(
            matrix=pdf.Matrix(
                min(1.6, 1080 / max(p.rect)), min(1.6, 1080 / max(p.rect))
            )
        ).tobytes("png")

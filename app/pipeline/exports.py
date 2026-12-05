"""Lecture notes export: TXT, Markdown, SRT (transcript), JSON, DOCX (python-docx) and PDF (fpdf2 + HarfBuzz,
Bangla fonts bundled in app/assets/fonts)."""
import io
import json
from pathlib import Path

from app.pipeline import PipelineError

FONT_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"


def _mmss(sec) -> str:
    sec = int(sec or 0)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def sections(meta: dict, summary: dict, chunk_times: dict, transcript: list[dict], frames: list[dict],
             include_transcript: bool) -> list[tuple[str, list[str]]]:
    def cite(items):
        times = sorted(chunk_times[c] // 1000 for c in items or [] if c in chunk_times)
        return f" [{', '.join(_mmss(t) for t in times[:3])}]" if times else ""

    out = [("সংক্ষিপ্ত সারাংশ / Short summary", [summary.get("short_summary") or "-"])]
    if summary.get("summary_quick"):
        out.append(("Quick summary", list(summary["summary_quick"])))
    if summary.get("keyframe_sections"):
        out.append(("কীফ্রেম অনুযায়ী সারাংশ / Keyframe by keyframe",
                    [f"{_mmss(sec['start_seconds'])}–{_mmss(sec['end_seconds'])}  {sec['summary']}"
                     for sec in summary["keyframe_sections"]]))
    out.append(("মূল পয়েন্ট / Key points",
                [kp["point"] + cite(kp.get("evidence_chunks")) for kp in summary.get("key_points") or []] or ["-"]))
    if summary.get("exam_important_points"):
        out.append(("পরীক্ষার জন্য গুরুত্বপূর্ণ / Exam-important",
                    [p["point"] + cite(p.get("evidence_chunks")) for p in summary["exam_important_points"]]))
    if summary.get("summary_detailed"):
        out.append(("Detailed summary", [p for p in str(summary["summary_detailed"]).split("\n") if p.strip()]))
    if summary.get("chapters"):
        out.append(("অধ্যায় / Chapters", [f"{_mmss(c['start_seconds'])}  {c['title']}" for c in summary["chapters"]]))
    if summary.get("keywords"):
        out.append(("Keywords", [", ".join(summary["keywords"])]))
    if summary.get("flashcards"):
        out.append(("Flashcards", [f"Q: {f['front']}  —  A: {f['back']}" for f in summary["flashcards"]]))
    slides = [f for f in frames if f.get("ocr_text")]
    if slides:
        out.append(("স্লাইড / বোর্ডের লেখা (OCR)",
                    [f"{_mmss(f['t_ms'] // 1000)}  " + " | ".join(ln.strip() for ln in f["ocr_text"].splitlines() if ln.strip())
                     for f in slides]))
    if summary.get("unclear_points"):
        out.append(("Unclear (check by hand)", list(summary["unclear_points"])))
    if include_transcript:
        out.append(("Transcript", [f"{_mmss((t.get('start_ms') or 0) // 1000)}  {t['text']}" for t in transcript]))
    return out


def to_txt(meta: dict, secs) -> bytes:
    lines = [meta["title"], f"{meta['subtitle']}", ""]
    for h, items in secs:
        lines += [h, "-" * min(60, len(h) + 4)] + [f"• {x}" if len(items) > 1 else x for x in items] + [""]
    return "\n".join(lines).encode("utf-8-sig")


def to_md(meta: dict, secs) -> bytes:
    lines = [f"# {meta['title']}", f"_{meta['subtitle']}_", ""]
    for h, items in secs:
        lines += [f"## {h}"] + [f"- {x}" if len(items) > 1 else x for x in items] + [""]
    return "\n".join(lines).encode("utf-8")


def to_srt(transcript: list[dict]) -> bytes:
    def ts(ms):
        ms = int(ms or 0)
        h, rem = divmod(ms, 3_600_000)
        m, rem = divmod(rem, 60_000)
        s, ms = divmod(rem, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
    out = []
    for i, t in enumerate([t for t in transcript if t.get("start_ms") is not None], 1):
        out += [str(i), f"{ts(t['start_ms'])} --> {ts(t.get('end_ms') or t['start_ms'] + 3000)}", t["text"], ""]
    return "\n".join(out).encode("utf-8")


def to_json(meta: dict, summary: dict, transcript, frames) -> bytes:
    return json.dumps({"lecture": meta, "summary": summary, "transcript": transcript,
                       "slides": [{"t_ms": f["t_ms"], "ocr_text": f["ocr_text"], "kind": f.get("kind")} for f in frames]},
                      ensure_ascii=False, indent=1).encode("utf-8")


def to_docx(meta: dict, secs) -> bytes:
    try:
        from docx import Document
        from docx.shared import Pt
    except ImportError:
        raise PipelineError("DOCX export needs python-docx (pip install python-docx).") from None
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Nirmala UI"
    style.font.size = Pt(11)
    doc.add_heading(meta["title"], level=0)
    doc.add_paragraph(meta["subtitle"])
    for h, items in secs:
        doc.add_heading(h, level=1)
        for x in items:
            doc.add_paragraph(x, style="List Bullet" if len(items) > 1 else None)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def to_pdf(meta: dict, secs) -> bytes:
    try:
        from fpdf import FPDF
        from fpdf.enums import XPos, YPos
    except ImportError:
        raise PipelineError("PDF export needs fpdf2 and uharfbuzz.") from None
    fonts = {("lat", ""): "NotoSans-Regular.ttf", ("lat", "B"): "NotoSans-Bold.ttf",
             ("bn", ""): "NotoSansBengali-Regular.ttf", ("bn", "B"): "NotoSansBengali-Bold.ttf"}
    if not all((FONT_DIR / n).is_file() for n in fonts.values()):
        raise PipelineError("PDF fonts are missing in app/assets/fonts.")
    nxt = dict(new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    clean = lambda t: "".join(ch for ch in str(t or "") if ch >= " " or ch in "\n\t")
    pdf = FPDF(format="A4")
    for (family, style), name in fonts.items():
        pdf.add_font(family, style, str(FONT_DIR / name))
    pdf.set_text_shaping(True)
    pdf.set_fallback_fonts(["bn"])
    pdf.set_margins(16, 16, 16)
    pdf.set_auto_page_break(True, margin=16)
    pdf.add_page()
    pdf.set_font("lat", "B", 18)
    pdf.multi_cell(0, 9, clean(meta["title"]), **nxt)
    pdf.set_font("lat", "", 9.5)
    pdf.set_text_color(90, 110, 105)
    pdf.multi_cell(0, 5.5, clean(meta["subtitle"]), **nxt)
    for h, items in secs:
        pdf.ln(3)
        pdf.set_font("lat", "B", 12.5)
        pdf.set_text_color(8, 127, 120)
        pdf.multi_cell(0, 7, clean(h), **nxt)
        pdf.set_font("lat", "", 10.5)
        pdf.set_text_color(16, 42, 43)
        for x in items:
            pdf.set_x(pdf.l_margin + (4 if len(items) > 1 else 0))
            pdf.multi_cell(pdf.w - pdf.r_margin - pdf.get_x(), 5.6, ("• " if len(items) > 1 else "") + clean(x), **nxt)
            pdf.ln(0.6)
    return bytes(pdf.output())

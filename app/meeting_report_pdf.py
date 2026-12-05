"""Lecture report PDF: the keyframes in time order first, then the lecture summary."""
import io
from datetime import timedelta
from pathlib import Path
from typing import Any

from app.config import settings

_FONT_DIR = Path(__file__).resolve().parent / "assets" / "fonts"
TEAL = (8, 127, 120)
TEAL_SOFT = (230, 244, 239)
INK = (16, 42, 43)
MUTED = (85, 113, 109)
LINE = (200, 224, 213)
AMBER = (170, 104, 0)
AMBER_SOFT = (255, 246, 224)
ROW = (246, 251, 249)


def has_bn(text: Any) -> bool:
    return any("ঀ" <= ch <= "৿" for ch in str(text or ""))


def mmss(sec: float) -> str:
    s = max(0, int(sec or 0))
    h, m = divmod(s, 3600)
    m, s = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _clip(text: Any, limit: int) -> str:
    t = " ".join(str(text or "").split())
    return t if len(t) <= limit else t[: limit - 1].rsplit(" ", 1)[0] + " …"


def _clean(text: Any) -> str:
    return "".join(ch for ch in str(text or "") if ch >= " " or ch in "\n\t")


def _jpeg(path: Path):
    from PIL import Image
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((1400, 1400))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=86)
            return buf.getvalue(), im.size[0], im.size[1]
    except (OSError, ValueError):
        return None


def local_label(dt) -> str:
    if not dt:
        return ""
    off = float(getattr(settings, "REPORT_UTC_OFFSET_HOURS", 6.0))
    t = dt + timedelta(hours=off)
    hours = abs(off)
    zone = f"UTC{'+' if off >= 0 else '-'}{int(hours)}" + (f":{int(round((hours % 1) * 60)):02d}" if hours % 1 else "")
    return t.strftime("%d %b %Y, %I:%M %p") + f" ({zone})"


def build_pdf(data: dict, target: Path) -> None:
    try:
        from fpdf import FPDF
        from fpdf.enums import XPos, YPos
    except ImportError as exc:
        raise RuntimeError("PDF generation requires the fpdf2, uharfbuzz and pillow packages.") from exc
    fonts = {("lat", ""): "NotoSans-Regular.ttf", ("lat", "B"): "NotoSans-Bold.ttf",
             ("bn", ""): "NotoSansBengali-Regular.ttf", ("bn", "B"): "NotoSansBengali-Bold.ttf"}
    if not all((_FONT_DIR / name).is_file() for name in fonts.values()):
        raise RuntimeError("PDF fonts are missing: copy app/assets/fonts from the update package.")
    nxt = dict(new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    title = _clean(data.get("title") or "Lecture report")

    def use(doc, text: Any, style: str = "", size: float = 10) -> None:
        """Bangla lines are shaped as Bengali with the Bengali font (it also has Latin letters)."""
        if has_bn(text):
            doc.set_fallback_fonts(["lat"])
            doc.set_text_shaping(True, script="beng")
            doc.set_font("bn", style, size)
        else:
            doc.set_fallback_fonts(["bn"])
            doc.set_text_shaping(True)
            doc.set_font("lat", style, size)

    class Doc(FPDF):
        def footer(self):
            self.set_y(-11)
            self.set_draw_color(*LINE)
            self.line(self.l_margin, self.get_y() - 1, self.w - self.r_margin, self.get_y() - 1)
            self.set_text_color(*MUTED)
            left = _clip(f"LectureLens  ·  {title}", 90)
            use(self, left, "", 7.5)
            self.cell(0, 5, left, align="L")
            self.set_x(self.l_margin)
            use(self, "Page", "", 7.5)
            self.cell(0, 5, f"Page {self.page_no()} / {{nb}}", align="R")

    pdf = Doc(format="A4")
    for (family, style), name in fonts.items():
        pdf.add_font(family, style, str(_FONT_DIR / name))
    pdf.set_margins(16, 14, 16)
    pdf.set_auto_page_break(True, margin=16)
    pdf.alias_nb_pages()
    pdf.set_title(title[:120])
    pdf.set_author("LectureLens")
    W = pdf.w - pdf.l_margin - pdf.r_margin
    bottom = pdf.h - 16

    def text_h(width: float, line_h: float, text: str, size: float, style: str = "") -> float:
        use(pdf, text, style, size)
        return pdf.multi_cell(width, line_h, text, dry_run=True, output="HEIGHT")

    def ensure(space: float) -> None:
        if pdf.get_y() + space > bottom:
            pdf.add_page()

    def section(name: str, hint: str = "") -> None:
        ensure(24)
        pdf.ln(3)
        y = pdf.get_y()
        pdf.set_fill_color(*TEAL)
        pdf.rect(pdf.l_margin, y + 1, 1.6, 6.2, style="F")
        pdf.set_xy(pdf.l_margin + 4, y)
        pdf.set_text_color(*INK)
        use(pdf, name, "B", 13)
        pdf.cell(0, 8, name, **nxt)
        if hint:
            pdf.set_x(pdf.l_margin + 4)
            pdf.set_text_color(*MUTED)
            use(pdf, hint, "", 8.5)
            pdf.multi_cell(W - 4, 4.4, hint, **nxt)
        pdf.ln(2)

    def label(text: str, color=TEAL) -> None:
        pdf.set_text_color(*color)
        use(pdf, text, "B", 8)
        pdf.cell(0, 5, text.upper(), **nxt)

    def para(text: str, size: float = 10, color=INK, x: float = None, width: float = None) -> None:
        text = _clean(text)
        pdf.set_text_color(*color)
        use(pdf, text, "", size)
        if x is not None:
            pdf.set_x(x)
        pdf.multi_cell(width or W, size * 0.54, text, **nxt)

    def chip(x: float, y: float, text: str, fill=TEAL_SOFT, color=TEAL, size: float = 8) -> float:
        use(pdf, text, "B", size)
        w = pdf.get_string_width(text) + 5
        pdf.set_fill_color(*fill)
        pdf.rect(x, y, w, size * 0.62, style="F", round_corners=True, corner_radius=1.6)
        pdf.set_text_color(*color)
        pdf.set_xy(x, y)
        pdf.cell(w, size * 0.62, text, align="C")
        return w

    # ---------------- cover
    pdf.add_page()
    pdf.set_fill_color(*TEAL)
    pdf.rect(0, 0, pdf.w, 38, style="F")
    pdf.set_xy(pdf.l_margin, 9)
    pdf.set_text_color(200, 235, 225)
    use(pdf, "LECTURELENS", "B", 8.5)
    pdf.cell(0, 5, "LECTURELENS  ·  LECTURE REPORT", **nxt)
    pdf.set_text_color(255, 255, 255)
    use(pdf, title, "B", 20)
    pdf.multi_cell(W, 9, _clip(title, 120), **nxt)
    sub = "  ·  ".join(x for x in (data.get("date"), f"Host: {data['host']}" if data.get("host") else "") if x)
    pdf.set_text_color(220, 242, 236)
    use(pdf, sub, "", 9.5)
    pdf.cell(0, 6, sub, **nxt)
    pdf.set_y(44)

    parts = data.get("parts") or []
    stats = [("Duration", data.get("duration") or "-"), ("Participants", str(data.get("participants", 0))),
             ("Keyframes", str(sum(1 for p in parts if p.get("source") == "ai"))), ("Mode", data.get("mode") or "-")]
    box_w = (W - 3 * 4) / 4
    y = pdf.get_y()
    for i, (k, v) in enumerate(stats):
        x = pdf.l_margin + i * (box_w + 4)
        pdf.set_fill_color(*ROW)
        pdf.set_draw_color(*LINE)
        pdf.rect(x, y, box_w, 16, style="DF", round_corners=True, corner_radius=2.5)
        pdf.set_xy(x + 4, y + 2.2)
        pdf.set_text_color(*MUTED)
        use(pdf, k, "", 7.5)
        pdf.cell(box_w - 8, 4, k.upper())
        pdf.set_xy(x + 4, y + 7)
        pdf.set_text_color(*INK)
        use(pdf, v, "B", 11)
        pdf.cell(box_w - 8, 6, _clip(v, 22))
    pdf.set_y(y + 21)

    # ---------------- 1. keyframes, in time order, two per row
    if parts:
        section("Keyframes", "Every slide or board the AI kept, in the order it appeared. "
                             "Frames you captured yourself are marked in orange.")
        gap = 6
        cw = (W - gap) / 2
        max_h = 58.0
        for row_start in range(0, len(parts), 2):
            cells = []
            for n, part in enumerate(parts[row_start:row_start + 2], start=row_start + 1):
                img = _jpeg(part["image"])
                if not img:
                    continue
                _, pw, ph = img
                w, h = cw, cw * ph / pw
                if h > max_h:
                    h, w = max_h, max_h * pw / ph
                lines = (part.get("ocr") or "").strip().splitlines()
                cells.append((n, part, img, w, h, _clip(lines[0], 70) if lines else ""))
            if not cells:
                continue
            img_h = max(c[4] for c in cells)
            row_h = img_h + 15
            ensure(row_h + 2)
            top = pdf.get_y()
            for col, (n, part, img, w, h, cap) in enumerate(cells):
                x = pdf.l_margin + col * (cw + gap)
                manual = part.get("source") == "manual"
                pdf.set_draw_color(*(AMBER if manual else LINE))
                pdf.set_fill_color(*ROW)
                pdf.rect(x, top, cw, img_h + 0.6, style="DF")
                pdf.image(io.BytesIO(img[0]), x=x + (cw - w) / 2, y=top + 0.3 + (img_h - h) / 2, w=w, h=h)
                ty = top + img_h + 2.2
                end = part.get("end")
                rng = mmss(part["start"]) + (f" – {mmss(end)}" if end is not None and end > part["start"] else "")
                used = chip(x, ty, str(n), fill=AMBER if manual else TEAL, color=(255, 255, 255))
                used += chip(x + used + 1.5, ty, rng, fill=AMBER_SOFT if manual else TEAL_SOFT,
                             color=AMBER if manual else TEAL) + 1.5
                if manual:
                    chip(x + used + 1.5, ty, "captured by host", fill=AMBER_SOFT, color=AMBER)
                if cap:
                    pdf.set_text_color(*MUTED)
                    use(pdf, cap, "", 8)
                    pdf.set_xy(x, ty + 5.6)
                    pdf.cell(cw, 4.5, cap)
            pdf.set_y(top + row_h + 2)

    # ---------------- 2. summary
    s = data.get("summary") or {}
    body = s.get("detailed") or s.get("short") or ""
    if body or s.get("key_points"):
        if parts:
            pdf.add_page()
        section("Lecture summary", s.get("source") or "")
    if body:
        h = text_h(W - 10, 5.4, _clean(body), 10) + 8
        if h < bottom - pdf.get_y():
            y = pdf.get_y()
            pdf.set_fill_color(*TEAL_SOFT)
            pdf.rect(pdf.l_margin, y, W, h, style="F", round_corners=True, corner_radius=2.5)
            pdf.set_fill_color(*TEAL)
            pdf.rect(pdf.l_margin, y, 1.4, h, style="F")
            pdf.set_xy(pdf.l_margin + 5, y + 4)
            para(body, x=pdf.l_margin + 5, width=W - 10)
            pdf.set_y(y + h + 2)
        else:
            para(body)

    if s.get("key_points"):
        pdf.ln(2)
        label("Key points")
        for kp in s["key_points"]:
            ensure(10)
            y = pdf.get_y()
            if kp.get("time") is not None:
                chip(pdf.l_margin, y + 0.6, mmss(kp["time"]))
            para(kp["text"], x=pdf.l_margin + 17, width=W - 17)
            pdf.ln(1.2)

    if s.get("keywords"):
        ensure(14)
        pdf.ln(1)
        label("Keywords", MUTED)
        x, y = pdf.l_margin, pdf.get_y() + 0.5
        for kw in s["keywords"][:18]:
            use(pdf, kw, "B", 8)
            w = pdf.get_string_width(kw) + 5
            if x + w > pdf.l_margin + W:
                x, y = pdf.l_margin, y + 7
            chip(x, y, kw, fill=(240, 244, 243), color=INK)
            x += w + 2.5
        pdf.set_y(y + 9)

    minutes = [m for m in data.get("minutes") or [] if (m.get("text") or "").strip()]
    if minutes:
        section("Minute by minute", "The short summaries the class saw live during the lecture.")
        for i, m in enumerate(minutes):
            txt = _clean(m["text"])
            h = text_h(W - 30, 5, txt, 9.4) + 3
            ensure(h + 1)
            y = pdf.get_y()
            if i % 2 == 0:
                pdf.set_fill_color(*ROW)
                pdf.rect(pdf.l_margin, y, W, h, style="F")
            pdf.set_xy(pdf.l_margin + 2, y + 1.5)
            pdf.set_text_color(*TEAL)
            use(pdf, "00:00", "B", 8.5)
            pdf.cell(26, 5, f"{mmss(m['start'])}–{mmss(m['end'])}")
            pdf.set_xy(pdf.l_margin + 28, y + 1.5)
            pdf.set_text_color(*INK)
            use(pdf, txt, "", 9.4)
            pdf.multi_cell(W - 30, 5, txt, **nxt)
            pdf.set_y(y + h)

    ext = data.get("extracted") or {}
    for key, name in (("decisions", "Decisions"), ("action_items", "Action items"), ("questions", "Questions raised")):
        items = [i for i in ext.get(key) or [] if i]
        if not items:
            continue
        section(name)
        for it in items:
            ensure(9)
            para("•  " + it, x=pdf.l_margin + 2, width=W - 2)
            pdf.ln(0.6)

    notes = data.get("notes") or []
    if notes:
        section("Host notes")
        for n in notes:
            ensure(10)
            y = pdf.get_y()
            w = chip(pdf.l_margin, y + 0.6, n["kind"], fill=AMBER_SOFT, color=AMBER)
            para(n["text"] + ("  (pinned)" if n.get("pinned") else ""), x=pdf.l_margin + w + 3, width=W - w - 3)
            pdf.ln(1)

    if data.get("footnote"):
        pdf.ln(4)
        ensure(10)
        para(data["footnote"], size=8, color=MUTED)

    target.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(target))

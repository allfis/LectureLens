import json
import smtplib
import ssl
from email.message import EmailMessage
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from app.config import settings


def provider_configured() -> bool:
    return bool(settings.MEETING_AI_BASE_URL and settings.MEETING_AI_API_KEY and settings.MEETING_AI_MODEL)


def generate_meeting_summary(title: str, transcript: str, frames: list[tuple[str, bytes, str]]) -> dict[str, Any]:
    if not provider_configured():
        raise RuntimeError("Meeting AI provider is not configured.")
    content: list[dict[str, Any]] = [{
        "type": "text",
        "text": (
            "Analyze this meeting transcript and the attached representative frames. "
            "Return JSON with overview, topics, decisions, action_items, questions, "
            "conclusions, and visual_context. Do not invent facts; use empty arrays "
            "when evidence is absent. Meeting title: " + title + "\nTranscript:\n" + transcript
        ),
    }]
    for _, data, content_type in frames:
        import base64
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{content_type};base64,{base64.b64encode(data).decode('ascii')}"},
        })
    payload = {
        "model": settings.MEETING_AI_MODEL,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "user", "content": content}],
    }
    request = Request(
        settings.MEETING_AI_BASE_URL.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {settings.MEETING_AI_API_KEY}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=settings.MEETING_AI_TIMEOUT_SECONDS) as response:
            result = json.loads(response.read().decode("utf-8"))
        raw = result["choices"][0]["message"]["content"]
        parsed = json.loads(raw)
    except (OSError, KeyError, IndexError, TypeError, ValueError) as exc:
        raise RuntimeError("Meeting AI provider failed to return a valid summary.") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError("Meeting AI provider returned an invalid summary.")
    return parsed


_FONT_DIR = Path(__file__).resolve().parent / "assets" / "fonts"
_TEAL, _INK, _MUTED = (8, 127, 120), (16, 42, 43), (85, 113, 109)


def _pdf_lines(value: str) -> list[str]:
    """The route stores lists/dicts as JSON text. Turn that into readable lines (one per item)."""
    value = (value or "").strip()
    if not value or value in ("[]", "{}", "null", "None"):
        return ["None identified."]
    try:
        data = json.loads(value)
    except ValueError:
        return [value]

    def one(item: Any) -> str:
        if isinstance(item, dict):
            return "; ".join(f"{k.replace('_', ' ')}: {v}" for k, v in item.items() if v not in ("", None, [], {}))
        if isinstance(item, list):
            return ", ".join(str(x) for x in item)
        return str(item)

    if isinstance(data, list):
        return [one(i) for i in data] or ["None identified."]
    if isinstance(data, dict):
        return [one(data)]
    return [str(data)]


def create_pdf(report: dict[str, Any], frame_paths: list[Path], target: Path) -> None:
    """Meeting report PDF. Uses fpdf2 + HarfBuzz so Bangla conjuncts render correctly (Noto fonts bundled)."""
    try:
        from fpdf import FPDF
        from fpdf.enums import XPos, YPos
        import io
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("PDF generation requires the fpdf2, uharfbuzz and pillow packages.") from exc
    fonts = {("lat", ""): "NotoSans-Regular.ttf", ("lat", "B"): "NotoSans-Bold.ttf",
             ("bn", ""): "NotoSansBengali-Regular.ttf", ("bn", "B"): "NotoSansBengali-Bold.ttf"}
    if not all((_FONT_DIR / name).is_file() for name in fonts.values()):
        raise RuntimeError("PDF fonts are missing: copy app/assets/fonts from the update package.")

    nxt = dict(new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    clean = lambda t: "".join(ch for ch in str(t or "") if ch >= " " or ch in "\n\t")

    class Doc(FPDF):
        def footer(self):
            self.set_y(-12)
            self.set_font("lat", "", 8)
            self.set_text_color(*_MUTED)
            self.cell(0, 6, f"LectureLens  |  Page {self.page_no()}/{{nb}}", align="C")

    pdf = Doc(format="A4")
    for (family, style), name in fonts.items():
        pdf.add_font(family, style, str(_FONT_DIR / name))
    pdf.set_text_shaping(True)
    pdf.set_fallback_fonts(["bn"])
    pdf.set_margins(16, 16, 16)
    pdf.set_auto_page_break(True, margin=18)
    pdf.alias_nb_pages()
    pdf.set_title(clean(report.get("title", "Meeting report"))[:120])
    pdf.add_page()
    pdf.set_font("lat", "B", 19)
    pdf.set_text_color(*_INK)
    pdf.multi_cell(0, 9, clean(report.get("title", "Meeting report")), **nxt)
    pdf.set_font("lat", "", 10)
    pdf.set_text_color(*_MUTED)
    pdf.multi_cell(0, 6, clean(str(report.get("date", "")).split(".")[0]), **nxt)
    for heading, value in report.get("sections", []):
        pdf.ln(3)
        pdf.set_font("lat", "B", 12.5)
        pdf.set_text_color(*_TEAL)
        pdf.multi_cell(0, 7, clean(heading), **nxt)
        pdf.set_draw_color(*_TEAL)
        pdf.set_line_width(0.3)
        pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
        pdf.ln(2)
        pdf.set_font("lat", "", 10.5)
        pdf.set_text_color(*_INK)
        lines = _pdf_lines(str(value))
        for line in lines:
            bullet = len(lines) > 1 or (str(value).strip().startswith("[") and line != "None identified.")
            if bullet:
                pdf.set_x(pdf.l_margin + 4)
                pdf.multi_cell(pdf.w - pdf.r_margin - pdf.get_x(), 5.6, "\u2022 " + clean(line), **nxt)
                pdf.ln(0.8)
            else:
                pdf.multi_cell(0, 5.6, clean(line), **nxt)
    shown = 0
    for path in frame_paths:
        try:
            with Image.open(path) as im:
                im = im.convert("RGB")
                im.thumbnail((1400, 1400))
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=85)
                iw, ih = im.size
        except (OSError, ValueError):
            continue
        width = min(120.0, pdf.w - pdf.l_margin - pdf.r_margin)
        height = width * ih / iw
        if height > 90:
            height, width = 90.0, 90.0 * iw / ih
        if shown == 0:
            if pdf.get_y() > pdf.h - 70:
                pdf.add_page()
            pdf.ln(4)
            pdf.set_font("lat", "B", 12.5)
            pdf.set_text_color(*_TEAL)
            pdf.multi_cell(0, 7, "Representative frames", **nxt)
            pdf.ln(1)
        if pdf.get_y() + height + 18 > pdf.h - 18:
            pdf.add_page()
        pdf.image(io.BytesIO(buf.getvalue()), x=pdf.l_margin, y=pdf.get_y(), w=width, h=height)
        pdf.set_y(pdf.get_y() + height + 1.5)
        shown += 1
        pdf.set_font("lat", "", 9)
        pdf.set_text_color(*_MUTED)
        pdf.multi_cell(0, 5, f"Frame {shown}", **nxt)
        pdf.ln(2)
    target.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(target))


def smtp_password() -> str:
    """Gmail shows app passwords as 'abcd efgh ijkl mnop'; the spaces are not part of the password."""
    pw = (settings.SMTP_PASSWORD or "").strip().strip('"').strip("'")
    return pw.replace(" ", "") if "gmail" in (settings.SMTP_HOST or "").lower() else pw


def send_plain_email(recipient: str, subject: str, body: str) -> None:
    if not all((settings.SMTP_HOST, settings.SMTP_FROM)):
        raise RuntimeError("SMTP email delivery is not configured.")
    message = EmailMessage()
    message["From"] = settings.SMTP_FROM
    message["To"] = recipient
    message["Subject"] = subject
    message.set_content(body)
    try:
        with smtplib.SMTP(settings.SMTP_HOST, settings.SMTP_PORT, timeout=30) as server:
            if settings.SMTP_USE_TLS:
                server.starttls(context=ssl.create_default_context())
            if settings.SMTP_USERNAME:
                server.login(settings.SMTP_USERNAME.strip(), smtp_password())
            server.send_message(message)
    except smtplib.SMTPAuthenticationError as exc:
        raise RuntimeError("Gmail rejected the login: check SMTP_USERNAME and the 16-letter app password "
                           "(2-Step Verification must be on).") from exc
    except (smtplib.SMTPException, OSError) as exc:
        raise RuntimeError(f"The mail server refused or could not send the message ({type(exc).__name__}: {exc}).") from exc


def send_report_email(recipient: str, subject: str, body: str, pdf_path: Path) -> None:
    if not all((settings.SMTP_HOST, settings.SMTP_FROM)):
        raise RuntimeError("SMTP email delivery is not configured.")
    message = EmailMessage()
    message["From"] = settings.SMTP_FROM
    message["To"] = recipient
    message["Subject"] = subject
    message.set_content(body)
    message.add_attachment(pdf_path.read_bytes(), maintype="application", subtype="pdf", filename=pdf_path.name)
    context = ssl.create_default_context()
    try:
        with smtplib.SMTP(settings.SMTP_HOST, settings.SMTP_PORT, timeout=30) as server:
            if settings.SMTP_USE_TLS:
                server.starttls(context=context)
            if settings.SMTP_USERNAME:
                server.login(settings.SMTP_USERNAME.strip(), smtp_password())
            server.send_message(message)
    except (smtplib.SMTPException, OSError) as exc:
        raise RuntimeError(f"The mail server refused or could not send the message ({type(exc).__name__}).") from exc

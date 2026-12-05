"""Import of lecture bundles made by the Colab pipeline notebook (export cell).

A bundle is a zip with: <lecture>_bundle.json, optional <lecture>_summary_ocr.json and
<lecture>_summary_audio.json, and frames/*.png (or jpg/webp). Everything inside is untrusted:
- only known file types are accepted, names must be plain (no ../, no absolute paths, no symlinks)
- total size and file count are capped; every frame image must decode as a real image
- JSON must have the expected shape; nothing in the bundle is executed or used as a path
"""
import io
import re
from pathlib import Path

from PIL import Image, UnidentifiedImageError

MAX_MEMBERS = 3000
MAX_FRAMES = 400
MAX_IMAGE_PIXELS = 40_000_000
ALLOWED_EXT = {".json", ".csv", ".png", ".jpg", ".jpeg", ".webp"}
IMAGE_EXT = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}
EXAM_WORDS = ["exam", "mcq", "hsc", "পরীক্ষা", "সৃজনশীল", "গুরুত্বপূর্ণ", "important", "three star",
              "তিন স্টার", "প্রশ্ন", "varsity", "ভার্সিটি"]
STOP = {"এই", "করে", "হয়", "এবং", "একটি", "যে", "the", "and", "for", "with", "that", "this", "is", "are", "of"}
SUMMARY_RE = re.compile(r"_summary_(ocr|audio)\.json$")


class BundleError(ValueError):
    """The bundle is invalid. The message is safe to show to the user."""


def frame_name_ok(name: str) -> bool:
    return bool(name) and "/" not in name and "\\" not in name and Path(name).suffix.lower() in ALLOWED_EXT


def _safe_member_name(raw: str) -> str:
    name = raw.replace("\\", "/")
    parts = name.split("/")
    if (not name or name.startswith("/") or ":" in parts[0] or "\x00" in name
            or any(p in ("", ".", "..") for p in parts)):
        raise BundleError(f"Unsafe file name in the bundle: {raw[:80]}")
    return name


def read_members(path: Path, max_bytes: int) -> dict:
    import zipfile
    try:
        zf = zipfile.ZipFile(path)
    except zipfile.BadZipFile:
        raise BundleError("The file is not a valid zip.") from None
    out, total = {}, 0
    with zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        if len(infos) > MAX_MEMBERS:
            raise BundleError("The bundle has too many files.")
        for info in infos:
            name = _safe_member_name(info.filename)
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise BundleError("Symbolic links are not allowed in a bundle.")
            if Path(name).suffix.lower() not in ALLOWED_EXT:
                raise BundleError(f"File type not allowed in a bundle: {name[:80]}")
            depth = name.count("/")
            if depth > 1 or (depth == 1 and not name.startswith("frames/")):
                raise BundleError(f"Unexpected folder in the bundle: {name[:80]}")
            total += info.file_size
            if total > max_bytes:
                raise BundleError("The bundle is larger than the allowed size.")
            with zf.open(info) as fh:
                data = fh.read(info.file_size + 1)
            if len(data) != info.file_size:
                raise BundleError("The bundle is corrupt.")
            out[name] = data
    return out


def check_image(data: bytes):
    try:
        with Image.open(io.BytesIO(data)) as im:
            fmt, (w, h) = im.format, im.size
            im.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError):
        raise BundleError("A frame image is not a valid image.") from None
    if fmt not in IMAGE_EXT:
        raise BundleError("Frames must be PNG, JPEG or WEBP.")
    if w * h > MAX_IMAGE_PIXELS:
        raise BundleError("A frame image is too large.")
    return IMAGE_EXT[fmt], w, h


def _clean(value, limit: int) -> str:
    return " ".join(str(value or "").split())[:limit]


def verify_summary(summary: dict, chunk_text: dict) -> dict:
    """Same checks as the notebook verifier, run again on the server. Flags are for a human to read."""
    def check(items, kind):
        results = []
        for item in items or []:
            if not isinstance(item, dict):
                results.append({"point": _clean(item, 300), "flags": ["NOT_A_STRUCTURED_POINT"]})
                continue
            point = _clean(item.get("point"), 300)
            cites = [c for c in (item.get("evidence_chunks") or []) if isinstance(c, str)]
            flags = []
            if not cites:
                flags.append("NO_CITATION")
            if any(c not in chunk_text for c in cites):
                flags.append("UNKNOWN_CHUNK")
            cited = " ".join(chunk_text.get(c, "") for c in cites).lower()
            if cites and not cited.strip():
                flags.append("CITED_CHUNK_EMPTY")
            if kind == "exam" and not any(w in cited for w in EXAM_WORDS):
                flags.append("EXAM_CLAIM_NOT_IN_TRANSCRIPT")
            if kind == "key" and cited.strip():
                words = [w for w in re.findall(r"\w{3,}", point.lower()) if w not in STOP]
                if words and sum(1 for w in words if w in cited) / len(words) < 0.3:
                    flags.append("LOW_WORD_OVERLAP_CHECK_BY_HAND")
            results.append({"point": point, "flags": flags or ["ok"]})
        return results
    return {"key": check(summary.get("key_points"), "key"),
            "exam": check(summary.get("exam_important_points"), "exam")}


def parse_bundle(path: Path, max_bytes: int) -> dict:
    import json
    files = read_members(path, max_bytes)

    bundle_names = [n for n in files if n.endswith("_bundle.json") and "/" not in n]
    if len(bundle_names) != 1:
        raise BundleError("The zip must contain exactly one <lecture>_bundle.json file at its top level.")
    try:
        bundle = json.loads(files[bundle_names[0]].decode("utf-8-sig"))
    except (ValueError, UnicodeDecodeError):
        raise BundleError("The bundle JSON is not valid.") from None
    chunks = bundle.get("chunks") if isinstance(bundle, dict) else None
    if not isinstance(chunks, list) or not chunks:
        raise BundleError("The bundle has no chunks.")

    warnings, segments, chunk_text, chunk_times, bundle_chunks = [], [], {}, {}, []
    frames = {}
    for c in chunks:
        if not isinstance(c, dict):
            raise BundleError("Every chunk must be an object.")
        cf = _clean(c.get("chunk_file"), 200)
        try:
            start, end = float(c.get("start_seconds")), float(c.get("end_seconds"))
        except (TypeError, ValueError):
            raise BundleError(f"Bad timing in chunk {cf or '?'}.") from None
        if not cf:
            raise BundleError("A chunk has no chunk_file name.")
        text = _clean(c.get("asr_transcript"), 2000)
        chunk_text[cf] = text
        chunk_times[cf] = int(start * 1000)
        if cf not in {b["name"] for b in bundle_chunks[-1:]}:
            bundle_chunks.append({"name": cf, "start_ms": int(start * 1000), "end_ms": int(end * 1000), "text": text,
                                  "status": _clean(c.get("status"), 40) or ("success" if text else "empty")})
        if text:
            segments.append({"start_ms": int(start * 1000), "end_ms": int(end * 1000), "text": text})
        for sl in c.get("slide_changes") or []:
            if not isinstance(sl, dict):
                continue
            fn = _clean(sl.get("frame"), 120)
            if not frame_name_ok(fn):
                warnings.append(f"Skipped slide with a bad name: {fn[:60]}")
                continue
            if fn not in frames:
                try:
                    t_ms = int(float(sl.get("t", start)) * 1000)
                except (TypeError, ValueError):
                    t_ms = int(start * 1000)
                frames[fn] = {"t_ms": t_ms, "timestamp": _clean(sl.get("timestamp"), 20),
                              "ocr_text": _clean(sl.get("ocr_text"), 4000)}
    if len(frames) > MAX_FRAMES:
        raise BundleError(f"The bundle has more than {MAX_FRAMES} slides.")

    frame_items = []
    for fn, meta in frames.items():
        data = files.get(f"frames/{fn}")
        if data is None:
            warnings.append(f"Slide image missing from the zip: {fn}")
            continue
        ext, w, h = check_image(data)
        import hashlib
        frame_items.append({"name": fn, "data": data, "ext": ext, "width": w, "height": h,
                            "sha256": hashlib.sha256(data).hexdigest(), **meta})

    summaries = {}
    for name, raw in files.items():
        m = SUMMARY_RE.search(name)
        if not m or "/" in name:
            continue
        try:
            summary = json.loads(raw.decode("utf-8-sig"))
        except (ValueError, UnicodeDecodeError):
            warnings.append(f"Skipped {name}: not valid JSON.")
            continue
        if not isinstance(summary, dict):
            warnings.append(f"Skipped {name}: not a JSON object.")
            continue
        summaries[m.group(1)] = {"summary": summary, "flags": verify_summary(summary, chunk_text),
                                 "source": name}

    return {"lecture": _clean(bundle.get("lecture_id"), 40).lower(), "segments": segments, "chunks": bundle_chunks,
            "chunk_times": chunk_times, "frames": frame_items, "summaries": summaries, "warnings": warnings}

"""Timestamp alignment (objective 4) and fusion (objective 5).

A keyframe is on screen from t_start for `dwell` seconds. It is attached to every ASR chunk it overlaps
(the chunk's `active_slide`) and its appearance is marked once, in the chunk where it starts
(`slide_changes`). The resulting timeline has the same shape as the Colab bundle JSON, so bundles and
in-app runs are interchangeable.

Fusion builds the summariser input for each experimental configuration:
  E1  audio only:               transcript lines
  E2  keyframes + OCR only:     slide/whiteboard text with its time (the speech is NOT used)
  E3  full multimodal:          transcript lines + slide text + scene cues, grouped per keyframe
"""
from typing import Iterable


def fmt_ts(sec: float) -> str:
    sec = int(round(sec))
    return f"{sec // 3600}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"


def build_timeline(lecture_key: str, chunks: list[dict], frames: list[dict], place_tail: bool = True) -> dict:
    """place_tail=False while a lecture is still being processed: keyframes after the last chunk belong
    to the future and must not leak into the incremental summary."""
    frames = sorted(frames, key=lambda f: f["t_start"])
    out = []
    for c in sorted(chunks, key=lambda c: c["start"]):
        s, e = float(c["start"]), float(c["end"])
        starting, best, best_ov = [], None, 0.0
        for f in frames:
            fs, fe = float(f["t_start"]), float(f["t_start"]) + float(f.get("dwell") or 0)
            if s <= fs < e:
                starting.append(f)
            ov = min(e, fe) - max(s, fs)
            if ov > best_ov:
                best, best_ov = f, ov
        out.append({
            "chunk_file": c["name"], "start_seconds": s, "end_seconds": e,
            "asr_transcript": c.get("text") or "", "status": c.get("status") or "success",
            "active_slide": best["name"] if best else None,
            "slide_changes": [{"frame": f["name"], "t": float(f["t_start"]), "timestamp": fmt_ts(f["t_start"]),
                               "ocr_text": f.get("ocr_text") or "", "kind": f.get("kind") or "slide",
                               "dwell": round(float(f.get("dwell") or 0), 1),
                               "occluded_pct": float(f.get("occluded_pct") or 0)} for f in starting],
        })
    # slides that start before the first chunk or after the last one still have to appear somewhere
    placed = {sl["frame"] for c in out for sl in c["slide_changes"]}
    for f in frames:
        if f["name"] not in placed and out:
            if f["t_start"] >= out[0]["start_seconds"] and not place_tail:
                continue
            target = out[0] if f["t_start"] < out[0]["start_seconds"] else out[-1]
            target["slide_changes"].append({"frame": f["name"], "t": float(f["t_start"]),
                                            "timestamp": fmt_ts(f["t_start"]), "ocr_text": f.get("ocr_text") or "",
                                            "kind": f.get("kind") or "slide",
                                            "dwell": round(float(f.get("dwell") or 0), 1),
                                            "occluded_pct": float(f.get("occluded_pct") or 0)})
    return {"lecture_id": lecture_key, "chunks": out}


def _one_line(text: str, limit: int = 1200) -> str:
    return " ".join((text or "").split())[:limit]


def fuse(chunks: Iterable[dict], condition: str) -> str:
    """Summariser input for E1 / E2 / E3."""
    condition = condition.upper()
    lines = []
    for c in chunks:
        if condition in ("E2", "E3"):
            for sl in c.get("slide_changes") or []:
                kind = sl.get("kind") or "slide"
                head = f"[SLIDE CHANGE at {sl['t']:.0f}s: {sl['frame']}]"
                if condition == "E2":     # no speech in E2: the chunk name is the citation for this slide
                    head = f"{c['chunk_file']} [{c['start_seconds']:.0f}-{c['end_seconds']:.0f}s] SLIDE {sl['frame']} at {sl['t']:.0f}s"
                line = head
                if condition == "E3":
                    line += (f" [VISUAL: {kind}, on screen {sl.get('dwell', 0):.0f}s"
                             + (f", {sl.get('occluded_pct', 0):.0f}% hidden by the teacher" if sl.get("occluded_pct") else "")
                             + "]")
                if sl.get("ocr_text"):
                    line += " SLIDE TEXT: " + _one_line(sl["ocr_text"])
                lines.append(line)
        if condition != "E2" and c.get("asr_transcript"):
            lines.append(f"{c['chunk_file']} [{c['start_seconds']:.0f}-{c['end_seconds']:.0f}s]: "
                         f"{_one_line(c['asr_transcript'], 3000)}")
    return "\n".join(lines)


def keyframe_intervals(chunks: list[dict]) -> list[dict]:
    """One interval per keyframe: from the moment it appears (t_start) to the next keyframe (the last one runs
    to the end of the lecture). Every ASR chunk goes to the interval holding its midpoint, so no sentence is
    summarised twice. Speech before the first keyframe belongs to the first interval. A keyframe that was on
    screen for less than one ASR chunk also gets the chunk that played during most of its time, so every
    keyframe is summarised with what was said while it was visible."""
    chunks = sorted(chunks, key=lambda c: c["start_seconds"])
    frames = []
    for c in chunks:
        for sl in c.get("slide_changes") or []:
            frames.append(dict(sl))
    frames.sort(key=lambda f: f["t"])
    if not frames:
        return []
    end_all = max((float(c["end_seconds"]) for c in chunks), default=frames[-1]["t"])
    out = []
    for i, f in enumerate(frames):
        end = frames[i + 1]["t"] if i + 1 < len(frames) else max(end_all, f["t"])
        out.append({"frame": f["frame"], "t": float(f["t"]), "end": float(end), "timestamp": f.get("timestamp") or fmt_ts(f["t"]),
                    "kind": f.get("kind") or "slide", "ocr_text": f.get("ocr_text") or "",
                    "dwell": f.get("dwell", 0), "chunks": []})
    for c in chunks:
        mid = (float(c["start_seconds"]) + float(c["end_seconds"])) / 2
        idx = 0
        for i, iv in enumerate(out):
            if iv["t"] <= mid:
                idx = i
        out[idx]["chunks"].append(c)
    for iv in out:
        if iv["chunks"]:
            continue
        best, best_ov = None, 0.0
        for c in chunks:
            ov = min(iv["end"], float(c["end_seconds"])) - max(iv["t"], float(c["start_seconds"]))
            if ov > best_ov:
                best, best_ov = c, ov
        if best is not None:
            iv["chunks"].append(best)
    return out


def windows(chunks: list[dict], window_sec: int) -> list[list[dict]]:
    """Consecutive groups of chunks covering window_sec each (the incremental summary windows)."""
    groups: dict[int, list[dict]] = {}
    for c in chunks:
        groups.setdefault(int(c["start_seconds"] // max(1, window_sec)), []).append(c)
    return [groups[k] for k in sorted(groups)]


def _norm_line(line: str) -> str:
    return " ".join(line.split()).strip(" -•*·")


def boilerplate_lines(chunks: Iterable[dict]) -> set:
    """Lines repeated on most slides (course banner, university name, footer) are not content."""
    slides = [sl for c in chunks for sl in c.get("slide_changes") or []]
    if len(slides) < 3:
        return set()
    freq: dict = {}
    for sl in slides:
        for key in {_norm_line(x).casefold() for x in (sl.get("ocr_text") or "").splitlines() if _norm_line(x)}:
            freq[key] = freq.get(key, 0) + 1
    return {k for k, n in freq.items() if n >= max(2, 0.5 * len(slides))}


def slide_terms(chunks: Iterable[dict], skip: set = None) -> list[str]:
    """OCR lines, de-duplicated, in order of appearance, without repeated banner/footer lines."""
    chunks = list(chunks)
    skip = boilerplate_lines(chunks) if skip is None else skip
    seen, out = set(), []
    for c in chunks:
        for sl in c.get("slide_changes") or []:
            for line in (sl.get("ocr_text") or "").splitlines():
                t = _norm_line(line)
                key = t.casefold()
                if (len(t) >= 2 and key not in seen and key not in skip and "[UNCLEAR]" not in t
                        and not t.startswith("[MOCK]")):
                    seen.add(key)
                    out.append(t)
    return out

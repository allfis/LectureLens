"""
LectureLens improvements (ported from the team notebook shikhoai_improvements.py) (no heavy dependencies; stdlib only).

1. Alignment      : sentence re-segmentation + slide-interval attachment
2. ASR term fixes : glossary + phonetic skeleton + confusion map (confirmed vs uncertain)
3. OCR cleanup    : boilerplate removal + glossary normalisation
4. Summary        : term protection, evidence-quote verification, rule-based star extraction
"""
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher

# ======================================================================
# 1. ALIGNMENT
# ======================================================================
SENT_SPLIT = re.compile(r"(?<=[।?!])\s+")
JUNK_CHARS = dict.fromkeys(map(ord, "\u202b\u202c\u200e\u200f\u200c\u200d"), None)


def resegment(chunks):
    """
    Fixed 15s ASR chunks cut sentences mid-word. Merge all chunk text, split on
    sentence marks, and estimate each sentence's time by character proportion
    inside the chunk it came from.
    chunks: [{"start": 0, "end": 15, "text": "..."}]
    """
    full, spans = "", []
    for c in chunks:
        t = (c.get("text") or "").translate(JUNK_CHARS).strip()
        if not t:
            continue
        if full:
            full += " "
        s = len(full)
        full += t
        spans.append((s, len(full), c["start"], c["end"]))
    if not spans:
        return []

    def time_at(pos):
        for s, e, t0, t1 in spans:
            if s <= pos <= e:
                return t0 + (t1 - t0) * (pos - s) / max(e - s, 1)
        return spans[-1][3]

    out, pos = [], 0
    for sent in SENT_SPLIT.split(full):
        sent = sent.strip()
        if not sent:
            continue
        i = full.find(sent, pos)
        j = i + len(sent)
        pos = j
        out.append({"text": sent, "start": round(time_at(i), 1), "end": round(time_at(j), 1)})
    return out


def slide_intervals(frames, lecture_end):
    """
    frames: [{"name": "clean01.png", "t_start": 0, "text": "..."}]
    A slide is active from its t_start until the next slide's t_start.
    (Use t_start, NOT the capture timestamp: the slide was visible before capture.)
    """
    frames = sorted(frames, key=lambda f: f["t_start"])
    for i, f in enumerate(frames):
        f["active_start"] = f["t_start"]
        f["active_end"] = frames[i + 1]["t_start"] if i + 1 < len(frames) else lecture_end
    return frames


def attach_slides(sentences, frames, pad=2.0):
    """
    Give each sentence the slide with the largest time overlap. `pad` widens the
    slide window slightly because teachers often start speaking before the slide changes.
    """
    for s in sentences:
        best, best_ov = None, 0.0
        for f in frames:
            ov = min(s["end"], f["active_end"] + pad) - max(s["start"], f["active_start"] - pad)
            if ov > best_ov:
                best, best_ov = f, ov
        dur = max(s["end"] - s["start"], 1e-6)
        s["slide"] = best["name"] if best else None
        s["slide_overlap"] = round(min(best_ov / dur, 1.0), 2)
    return sentences


# ======================================================================
# 2. ASR TECHNICAL-TERM CORRECTION
# ======================================================================
# Phonetic skeleton: drop vowels/vowel signs so ওজনীকরণ / ওজোনীকরণ / উজনিকরণ collapse together.
_VOWEL_SIGNS = "\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c7\u09c8\u09cb\u09cc"  # া ি ী ু ূ ৃ ে ৈ ো ৌ
_INDEP_VOWELS = "অআইঈউঊঋএঐওঔ"
_SKEL_DROP = dict.fromkeys(map(ord, _VOWEL_SIGNS + _INDEP_VOWELS + "\u09cd\u0981\u0982\u0983"), None)
BN_SUFFIXES = ["গুলো", "গুলি", "দের", "এর", "রে", "কে", "টা", "টি", "র", "ে"]


def norm(s):
    return unicodedata.normalize("NFC", s).translate(JUNK_CHARS)


def skeleton(s):
    return norm(s).translate(_SKEL_DROP)


# Extend this from your own lectures. `bn` entries use skeleton matching;
# `en` entries use fuzzy Latin matching.
def _load_glossary():
    """Terms come from data/glossary.json (edit it per course). Falls back to a tiny built-in list."""
    import json
    from pathlib import Path
    for p in (Path(__file__).resolve().parents[2] / "data" / "glossary.json",):
        try:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
            rows = [g for g in data.get("terms", []) if g.get("canonical") and g.get("en")]
            if rows:
                for g in rows:
                    g.setdefault("bn", [g["canonical"]])
                return rows
        except (OSError, ValueError):
            pass
    return [{"canonical": "ওজোনীকরণ", "bn": ["ওজনীকরণ", "ওজোনীকরণ"], "en": "Ozonolysis"}]


GLOSSARY = _load_glossary()
LATIN_TERMS = {g["en"].lower(): g for g in GLOSSARY}

# Known ASR confusions seen in your L1 transcript. Pattern -> replacement.
# Context lookaheads keep them safe.
ASR_CONFUSIONS = [
    (r"\bseasonal(?= গুলো)", "সৃজনশীল", "confirmed"),
    (r"\bCMSEC\b", "CMCQ", "confirmed"),
    (r"উৎপাত(?= পাই)", "উৎপাদ", "confirmed"),
    (r"ওজনি গঠন", "ওজোনাইড গঠন", "uncertain"),  # plausible, needs human check
]


def _latin_candidates(token):
    t = token.lower()
    scored = sorted(
        ((SequenceMatcher(None, t, k).ratio(), k) for k in LATIN_TERMS), reverse=True
    )
    return scored


def correct_asr(text):
    """Returns (corrected_text, log). Each log row: (original, corrected, status, reason)."""
    text = norm(text)
    log = []

    # 2a. explicit confusion patterns
    for pat, rep, status in ASR_CONFUSIONS:
        for m in re.finditer(pat, text):
            log.append((m.group(0), rep, status, "confusion-map"))
        if status == "confirmed":
            text = re.sub(pat, rep, text)
        # "uncertain" rows are logged but NOT applied

    # 2b. Bangla terms by phonetic skeleton
    def fix_bn(tok):
        for suf in [""] + BN_SUFFIXES:
            stem = tok[: len(tok) - len(suf)] if suf and tok.endswith(suf) else (tok if not suf else None)
            if not stem or len(skeleton(stem)) < 4:
                continue
            for g in GLOSSARY:
                if skeleton(stem) in {skeleton(v) for v in g["bn"]}:
                    return g["canonical"] + suf, g
        return tok, None

    # 2c. Latin tokens: fix only when ONE glossary term is clearly closest
    def fix_latin(tok):
        if len(tok) < 5 or tok.lower() in LATIN_TERMS:
            return tok, "ok"
        sc = _latin_candidates(tok)
        best, second = sc[0], sc[1]
        if best[0] >= 0.8:
            if best[0] - second[0] < 0.05:  # e.g. "alkine": alkene vs alkyne -> ambiguous
                return tok, "ambiguous"
            return LATIN_TERMS[best[1]]["en"], "fixed"
        return tok, "ok"

    out = []
    for tok in re.findall(r"\s+|[^\s]+", text):
        if tok.isspace():
            out.append(tok)
            continue
        core = tok.strip("।?!,.;:()\"'")
        pre, post = tok[: tok.find(core)] if core else "", tok[tok.find(core) + len(core):] if core else ""
        if re.search(r"[\u0980-\u09FF]", core):
            new, g = fix_bn(core)
            if new != core:
                log.append((core, new, "confirmed", "bn-skeleton"))
            out.append(pre + new + post)
        elif re.fullmatch(r"[A-Za-z]+", core):
            new, st = fix_latin(core)
            if st == "fixed":
                log.append((core, new, "confirmed", "latin-fuzzy"))
            elif st == "ambiguous":
                log.append((core, None, "uncertain", "latin-tie: alkene vs alkyne?"))
            out.append(pre + new + post)
        else:
            out.append(tok)
    return "".join(out), log


def whisper_initial_prompt(glossary=GLOSSARY, extra=()):
    """
    Best fix is at the source: bias the decoder with your vocabulary when you re-run ASR.
    faster-whisper:  model.transcribe(audio, language="bn", initial_prompt=whisper_initial_prompt(),
                                      word_timestamps=True, vad_filter=True)
    """
    terms = [g["canonical"] + " (" + g["en"] + ")" for g in glossary] + list(extra)
    return "রসায়ন লেকচার। শব্দ: " + ", ".join(terms)


# ======================================================================
# 3. OCR CLEANUP
# ======================================================================
WATERMARK = re.compile(r"^(BacBon|QRS|ACADEMY|QRS ACADEMY|RS|DEMY|SION|[-– ]*SSC.*ADM\w*[-– ]*)$", re.I)


def clean_ocr(frame_texts, min_frac=0.6):
    """
    Remove lines that repeat on most frames (logos, channel names) and known watermarks.
    NOTE: do NOT strip chart labels such as 'HSC MCQ / HSC WRITTEN / ENGINEERING' on the
    importance slide. They are axis labels of the teacher's importance chart, not promo text.
    Read the chart's fill levels with a vision model instead (see prompt below).
    """
    n = len(frame_texts)
    cnt = Counter()
    for t in frame_texts:
        for line in {l.strip() for l in t.splitlines() if l.strip()}:
            cnt[line] += 1
    boiler = {l for l, c in cnt.items() if c / n >= min_frac and not re.search(r"MCQ|WRITTEN|ENGINEERING|MEDICAL", l)}
    cleaned = []
    for t in frame_texts:
        keep = []
        for line in t.splitlines():
            l = line.strip()
            if not l or l in boiler or WATERMARK.match(l):
                continue
            fixed, _ = correct_asr(l)  # same glossary normalises OCR spelling variants
            keep.append(fixed)
        cleaned.append("\n".join(keep))
    return cleaned


CHART_PROMPT = """This lecture slide shows beaker/bar charts of exam importance.
For each label (HSC MCQ, HSC WRITTEN, VARIETY, MEDICAL, ENGINEERING) report the fill level
as a number 0-100 read from the chart, or "unclear". Return JSON only. Do not guess."""

SLIDE_PROMPT = """Extract slide content as JSON: {"title":"","bullets":[],"reactions":[],"truncated_lines":[]}.
Keep Bangla and English exactly as written. Put any cut-off sentence in truncated_lines.
Mark unreadable text as [UNCLEAR]. Do not complete formulas or structures you cannot read."""


# ======================================================================
# 4. GROUNDED CODE-SWITCHED SUMMARY
# ======================================================================
STAR_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
EXAM_KEYS = {
    "MCQ": r"(?:MCQ|CMCQ|CMSEC)",
    "University": r"(?:ভার্সিটি|varsity|university)",
    "Written": r"(?:written|লিখিত)",
    "Engineering": r"(?:engineering|ইঞ্জিনিয়ারিং)",
}


def extract_star_ratings(sentences):
    """Deterministic: do not let an LLM guess exam importance."""
    found = {}
    for s in sentences:
        for exam, kp in EXAM_KEYS.items():
            m = re.search(kp + r"[^।?]{0,40}?\b(one|two|three|four|five)\s+star", s["text"], re.I)
            if m:
                found[exam] = {"stars": STAR_NUM[m.group(1).lower()], "evidence": s["text"], "t": s["start"]}
    return found


def protect_terms(text, glossary=GLOSSARY):
    """Swap technical terms for placeholders BEFORE the LLM sees them, so it cannot
    translate or corrupt them. Restore after generation."""
    mapping, i = {}, 0
    for g in glossary:
        for variant in {g["canonical"], g["en"], g["en"].capitalize(), *g["bn"]}:
            if variant in text:
                key = f"⟦T{i}⟧"
                mapping[key] = g
                text = text.replace(variant, key)
                i += 1
    return text, mapping


def restore_terms(text, mapping):
    """First mention: 'Ozonolysis (ওজোনীকরণ)'. Later mentions: English only."""
    seen = set()
    for key, g in mapping.items():
        def sub(_m, g=g):
            if g["en"] in seen:
                return g["en"]
            seen.add(g["en"])
            return f'{g["en"]} ({g["canonical"]})'
        text = re.sub(re.escape(key), sub, text)
    return text


def quote_support(quote, sentences):
    """Fraction of the quote found (fuzzily) inside the best-matching source sentence."""
    best = 0.0
    for s in sentences:
        m = SequenceMatcher(None, quote, s["text"], autojunk=False)
        matched = sum(b.size for b in m.get_matching_blocks())
        best = max(best, matched / max(len(quote), 1))
    return best


def verify_claims(claims, sentences, min_support=0.7):
    """claims: [{"point": "...", "quote": "exact words from transcript"}]
    Keeps supported claims, separates unsupported ones for review."""
    kept, dropped = [], []
    for c in claims:
        sup = quote_support(c.get("quote", ""), sentences) if c.get("quote") else 0.0
        (kept if sup >= min_support else dropped).append({**c, "support": round(sup, 2)})
    return kept, dropped


def build_extraction_prompt(sentences, ocr_slides, stars):
    src = "\n".join(
        f'[S{i}] ({s["start"]}-{s["end"]}s, slide={s.get("slide")}) {s["text"]}'
        for i, s in enumerate(sentences)
    )
    slides = "\n".join(f'[{k}] {v}' for k, v in ocr_slides.items())
    return f"""You extract facts from a Bangla lecture. Tokens like ⟦T3⟧ are protected technical terms:
copy them exactly, never translate or alter them.

RULES
- Use ONLY the transcript sentences [S#] and slide texts below.
- Every point needs a "quote": an exact span copied from one transcript sentence.
- Slide text alone proves the slide shows it, NOT that the teacher said it. Put it under "slide_only".
- Exam importance is supplied separately; do not output it.
- If unsure, put it under "uncertain" instead of guessing.

TEACHER EXAM STARS (already extracted): {stars}

TRANSCRIPT
{src}

SLIDES
{slides}

Return JSON only:
{{"points":[{{"point":"","quote":"","sentence_ids":[0]}}],
  "slide_only":[{{"slide":"","content":""}}],
  "uncertain":[""]}}"""


# Final rendering step: give the verified points to the LLM (or a template) and ask for
# "simple Banglish: Bangla sentence structure, English technical terms kept as-is", then
# restore_terms() so each term appears as English with its Bangla gloss on first mention.



def merge_overlap(prev_text: str, text: str, max_words: int = 14, min_words: int = 2) -> str:
    """Drop from the start of `text` the words that already end `prev_text`.

    Chunks are transcribed with a few seconds of extra audio on each side, so the end of one chunk and the start of the
    next usually say the same words. The longest word run that closes `prev_text` and opens `text` is removed once.
    """
    if not prev_text or not text:
        return text
    a, b = prev_text.split(), text.split()
    norm = lambda w: re.sub(r"[\W_]+", "", w, flags=re.UNICODE).casefold()
    for n in range(min(max_words, len(a), len(b)), min_words - 1, -1):
        if [norm(w) for w in a[-n:]] == [norm(w) for w in b[:n]]:
            return " ".join(b[n:])
    return text

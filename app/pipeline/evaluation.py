"""Evaluation (objective 8 / RQ1-RQ3): WER and CER, OCR CER, ROUGE-1/2/L, BERTScore, latency.

* Text is normalised the same way as in the Colab notebook (NFC, punctuation incl. । removed, lower case).
* WER/CER = total edits / reference length (Levenshtein; rapidfuzz's C version when installed, the same
  engine jiwer uses).
* ROUGE is computed here on Unicode word tokens. The common `rouge-score` package drops every non-Latin
  character by default, which gives 0 for Bangla; this implementation does not.
* BERTScore uses the `bert-score` package if it is installed (multilingual model, EVAL_BERTSCORE_MODEL).
"""
import re
import unicodedata
from collections import Counter
from typing import Optional

from app.config import settings

PUNCT = re.compile(r"[।॥.,?!;:\"'“”‘’()\[\]{}\-–—/\\|*_#=+<>~`]")


def norm(text: Optional[str]) -> str:
    t = unicodedata.normalize("NFC", str(text or ""))
    t = PUNCT.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip().lower()


def _edits(ref: list, hyp: list) -> int:
    if not ref:
        return len(hyp)
    try:  # C implementation (installed with jiwer / rapidfuzz): fast on whole-lecture transcripts
        from rapidfuzz.distance import Levenshtein
        return int(Levenshtein.distance(ref, hyp))
    except ImportError:
        pass
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def wer(ref: str, hyp: str) -> dict:
    r, h = norm(ref).split(), norm(hyp).split()
    e = _edits(r, h)
    return {"wer": round(e / max(1, len(r)), 4), "edits": e, "ref_words": len(r), "hyp_words": len(h)}


def cer(ref: str, hyp: str) -> dict:
    r, h = list(norm(ref).replace(" ", "")), list(norm(hyp).replace(" ", ""))
    e = _edits(r, h)
    return {"cer": round(e / max(1, len(r)), 4), "edits": e, "ref_chars": len(r)}


def _ngrams(toks: list[str], n: int) -> Counter:
    return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def _prf(overlap: int, ref_total: int, hyp_total: int) -> dict:
    p = overlap / hyp_total if hyp_total else 0.0
    r = overlap / ref_total if ref_total else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"p": round(p, 4), "r": round(r, 4), "f": round(f, 4)}


def _lcs(a: list, b: list) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge(ref: str, hyp: str) -> dict:
    r, h = norm(ref).split(), norm(hyp).split()
    out = {}
    for n in (1, 2):
        rn, hn = _ngrams(r, n), _ngrams(h, n)
        out[f"rouge{n}"] = _prf(sum((rn & hn).values()), sum(rn.values()), sum(hn.values()))
    out["rougeL"] = _prf(_lcs(r[:4000], h[:4000]), min(len(r), 4000), min(len(h), 4000))
    return out


def bertscore_available() -> bool:
    import importlib.util
    return importlib.util.find_spec("bert_score") is not None


def bertscore(refs: list[str], hyps: list[str]) -> Optional[list[float]]:
    """F1 per pair, or None when bert-score is not installed."""
    if not bertscore_available() or not refs:
        return None
    from bert_score import score
    kwargs = {}
    try:
        from bert_score.utils import model2layers
        if settings.EVAL_BERTSCORE_MODEL not in model2layers:
            kwargs["num_layers"] = 9
    except ImportError:
        pass
    _p, _r, f1 = score(hyps, refs, model_type=settings.EVAL_BERTSCORE_MODEL, verbose=False, **kwargs)
    return [round(float(x), 4) for x in f1]


def summary_text(summary: dict) -> str:
    """The text that is compared with the human reference summary."""
    parts = [summary.get("short_summary") or ""]
    parts += [kp.get("point", "") for kp in summary.get("key_points") or [] if isinstance(kp, dict)]
    return " ".join(p for p in parts if p)


def parse_ranges(text: str) -> list[tuple[int, int]]:
    """'1:20-2:05' per line -> [(80, 125)] seconds."""
    out = []
    for line in (text or "").splitlines():
        m = re.match(r"\s*(?:(\d+):)?(\d+):(\d+)\s*[-–]\s*(?:(\d+):)?(\d+):(\d+)", line)
        if not m:
            continue
        h1, m1, s1, h2, m2, s2 = m.groups()
        a = int(h1 or 0) * 3600 + int(m1) * 60 + int(s1)
        b = int(h2 or 0) * 3600 + int(m2) * 60 + int(s2)
        if b > a:
            out.append((a, b))
    return out


def segment_coverage(important: list[tuple[int, int]], cited_times: list[int]) -> Optional[float]:
    """Share of human-marked important segments that at least one summary point cites."""
    if not important:
        return None
    hit = sum(1 for a, b in important if any(a - 15 <= t <= b for t in cited_times))
    return round(hit / len(important), 4)

"""Merge the team's finished Colab/Drive results into the website (ASR + keyframes + OCR + summaries).

Inputs (all downloaded from your Google Drive; paths are arguments, nothing is hard-coded):
  --transcripts  all_transcripts.csv          chunk_file,start_seconds,end_seconds,transcript,status
  --predictions  predictions_all.csv          Video_ID,Frame_ID,Timestamp,Frame_Filename,t,t_start,unknown_pct
  --frames       Predictions_Clean/           folder with L1/clean01.png, L2/clean01.png ...
  --ocr          optional OCR csv(s)          lecture,frame_name,extracted_text   (e.g. L1_gemini_ocr_v2.csv)
  --summaries    optional folder              <lecture>_summary_ocr.json / _audio.json (the notebook's summaries)
  --videos       optional folder with L1.mp4 ... (needed only for --upload)

Step 1  build bundles (works offline):
    python tools/merge_colab_results.py --transcripts all_transcripts.csv --predictions predictions_all.csv \
        --frames Predictions_Clean --ocr L1_gemini_ocr_v2.csv --out bundles
Step 2  upload to the running website (creates the video if needed, then imports the bundle):
    python tools/merge_colab_results.py ... --out bundles --upload --base http://127.0.0.1:8000 \
        --email you@example.com --password ... --videos videos
Then open the lecture and press "Process" for the lectures that still have no OCR: the website runs your OCR backend
on the keyframes that came from the bundle and re-summarises (E1/E2/E3).
"""
import argparse
import csv
import io
import json
import re
import sys
import zipfile
from pathlib import Path

CHUNK_RE = re.compile(r"^(?:l|vid)(\d+)_chunk_", re.I)


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def lec_of(chunk_file: str) -> str | None:
    m = CHUNK_RE.match(chunk_file)
    return f"L{int(m.group(1))}" if m else None


def load_ocr(paths: list[Path]) -> dict:
    out = {}
    for p in paths:
        for r in read_csv(p):
            lec = (r.get("lecture") or r.get("Video_ID") or "").strip()
            fn = (r.get("frame_name") or r.get("Frame_Filename") or "").strip()
            txt = (r.get("extracted_text") or r.get("ocr_text") or "").strip()
            if lec and fn and txt and (r.get("status") or "success") == "success":
                out[(lec, fn)] = txt
    return out


def build(args) -> dict[str, Path]:
    chunks: dict[str, list[dict]] = {}
    for r in read_csv(Path(args.transcripts)):
        lec = lec_of(r["chunk_file"])
        if lec:
            chunks.setdefault(lec, []).append({
                "chunk_file": r["chunk_file"], "start_seconds": float(r["start_seconds"]),
                "end_seconds": float(r["end_seconds"]), "asr_transcript": (r.get("transcript") or "").strip(),
                "status": r.get("status") or "success"})
    frames: dict[str, list[dict]] = {}
    for r in read_csv(Path(args.predictions)):
        frames.setdefault(r["Video_ID"].strip(), []).append(r)
    ocr = load_ocr([Path(p) for p in args.ocr or []])
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    made = {}
    for lec in sorted(chunks, key=lambda x: int(x[1:])):
        cs = sorted(chunks[lec], key=lambda c: c["start_seconds"])
        fr = sorted(frames.get(lec, []), key=lambda r: float(r["t"]))
        frame_bytes = {}
        for r in fr:
            fname = r["Frame_Filename"].strip()
            src = Path(args.frames) / lec / fname if args.frames else None
            if src and src.is_file():
                # the same name can repeat across lectures (clean01.png), so it is unique inside one bundle only
                frame_bytes[fname] = src.read_bytes()
        placed = set()
        for r in fr:          # a slide belongs to the chunk that contains the moment it was captured
            fname, t = r["Frame_Filename"].strip(), float(r["t"])
            if fname not in frame_bytes:
                continue
            host = next((c for c in cs if c["start_seconds"] <= t < c["end_seconds"]), cs[-1] if t >= cs[-1]["end_seconds"] else cs[0])
            host.setdefault("slide_changes", []).append({
                "frame": fname, "t": t, "timestamp": r.get("Timestamp", ""),
                "ocr_text": ocr.get((lec, fname), "")})
            placed.add(fname)
        bundle = {"lecture_id": lec.lower(), "chunks": cs}
        zpath = out_dir / f"{lec}_bundle.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(f"{lec.lower()}_bundle.json", json.dumps(bundle, ensure_ascii=False, indent=1))
            for name in placed:
                zf.writestr(f"frames/{name}", frame_bytes[name])
            for kind in ("ocr", "audio"):
                sp = Path(args.summaries or ".") / f"{lec}_summary_{kind}.json" if args.summaries else None
                if sp and sp.is_file():
                    zf.writestr(f"{lec.lower()}_summary_{kind}.json", sp.read_text(encoding="utf-8-sig"))
        missing = len(fr) - len(placed)
        print(f"{lec:>4}: {len(cs):>3} chunks, {len(placed):>2} slides"
              + (f", {missing} slide image(s) not found in --frames" if missing else "")
              + f", OCR on {sum(1 for f in placed if (lec, f) in ocr)}")
        made[lec] = zpath
    return made


def upload(args, made: dict[str, Path]) -> None:
    import httpx
    hdr = {"X-Requested-With": "fetch"}
    with httpx.Client(base_url=args.base, timeout=600, headers=hdr) as c:
        r = c.post("/auth/api/login", json={"email": args.email, "password": args.password})
        r.raise_for_status()
        existing = {v["title"]: v["id"] for v in c.get("/api/videos").json()}
        for lec, zpath in made.items():
            vid = existing.get(lec)
            if vid is None:
                vp = next(iter(sorted(Path(args.videos or ".").glob(f"{lec}.*"))), None) if args.videos else None
                if vp is None:
                    print(f"{lec}: no video on the website and no {lec}.* file in --videos, skipped")
                    continue
                with open(vp, "rb") as fh:
                    r = c.post("/api/videos", data={"title": lec, "subject": args.subject, "config": "E2"},
                               files={"file": (vp.name, fh, "video/mp4")})
                r.raise_for_status()
                vid = r.json()["id"]
            with open(zpath, "rb") as fh:
                r = c.post(f"/api/learn/videos/{vid}/bundle", files={"file": (zpath.name, fh, "application/zip")})
            print(f"{lec}: video #{vid} bundle import -> HTTP {r.status_code}" + ("" if r.status_code < 300 else " " + r.text[:200]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--transcripts", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--frames")
    ap.add_argument("--ocr", nargs="*")
    ap.add_argument("--summaries")
    ap.add_argument("--out", default="bundles")
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--email")
    ap.add_argument("--password")
    ap.add_argument("--videos")
    ap.add_argument("--subject", default="cse")
    args = ap.parse_args()
    made = build(args)
    if args.upload:
        if not (args.email and args.password):
            print("--upload needs --email and --password", file=sys.stderr)
            return 2
        upload(args, made)
    return 0


if __name__ == "__main__":
    sys.exit(main())

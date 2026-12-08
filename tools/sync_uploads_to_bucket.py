"""Copy the files already in uploads/ to the shared bucket (one-time, safe to run again).

Usage (from the project folder):
    .\\venv\\Scripts\\python.exe tools\\sync_uploads_to_bucket.py          # dry run: what would be uploaded
    .\\venv\\Scripts\\python.exe tools\\sync_uploads_to_bucket.py --copy   # upload them

Files already in the bucket with the same size are skipped, so a second run only uploads what is missing.
Working folders (tmp, pipeline, live) are not uploaded: they are rebuilt by the app when needed.
Local files are never changed or deleted.
"""
import argparse
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.config import settings
from app import storage

SKIP_DIRS = {"tmp", "pipeline", "live"}


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--copy", action="store_true", help="actually upload")
    args = ap.parse_args()

    if not storage.enabled():
        print("S3_* settings are missing in .env, nothing to do.")
        return 1
    root = Path(settings.UPLOAD_DIR).resolve()
    if not root.is_dir():
        print(f"Upload folder not found: {root}")
        return 1

    s3 = storage._s3()
    bucket = settings.S3_BUCKET
    remote = {}
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket):
        for obj in page.get("Contents", []):
            remote[obj["Key"]] = obj["Size"]

    todo, skipped = [], 0
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        rel = p.relative_to(root)
        if rel.parts[0] in SKIP_DIRS:
            continue
        key = storage.key_for(p)
        if key is None:
            continue
        if remote.get(key) == p.stat().st_size:
            skipped += 1
            continue
        todo.append((p, key))

    total = sum(p.stat().st_size for p, _ in todo)
    print(f"Already in the bucket: {skipped} file(s)")
    print(f"To upload: {len(todo)} file(s), {human(total)}")
    by_folder = {}
    for p, key in todo:
        folder = key.split("/")[0] if "/" in key else "(videos)"
        n, b = by_folder.get(folder, (0, 0))
        by_folder[folder] = (n + 1, b + p.stat().st_size)
    for folder, (n, b) in sorted(by_folder.items()):
        print(f"  {folder:20} {n:5} file(s)  {human(b)}")

    if not args.copy:
        print("\nDry run only. Run again with --copy to upload.")
        return 0

    done, sent, failed = 0, 0, []
    for p, key in todo:
        try:
            s3.upload_file(str(p), bucket, key)
            done += 1
            sent += p.stat().st_size
            print(f"  [{done}/{len(todo)}] {key}  ({human(sent)} of {human(total)})", flush=True)
        except Exception as exc:
            failed.append(key)
            print(f"  FAILED {key}: {exc}", flush=True)

    print(f"\nUploaded {done} file(s), {human(sent)}.")
    if failed:
        print(f"{len(failed)} file(s) failed. Run the same command again to retry only those.")
        return 1
    print("All files are in the bucket.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

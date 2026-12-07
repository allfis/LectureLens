"""Copy every table from the local SQLite file (rbac_app.db) into the Neon Postgres database.

Usage (from the project folder):
    .\\venv\\Scripts\\python.exe tools\\migrate_to_neon.py            # dry run: only counts rows
    .\\venv\\Scripts\\python.exe tools\\migrate_to_neon.py --copy     # creates tables in Neon and copies the data

The SQLite file is only read, never changed. The Neon URL is read from NEON_DATABASE_URL in .env.
"""
import argparse
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from dotenv import dotenv_values
from sqlalchemy import create_engine, inspect, select, text

from app.database import Base
from app import models, models_community, models_learning, models_pipeline  # noqa: F401

BATCH = 500


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--copy", action="store_true", help="actually create tables and copy rows")
    ap.add_argument("--sqlite", default=str(BASE_DIR / "rbac_app.db"))
    ap.add_argument("--target", default="", help="Postgres URL (default: NEON_DATABASE_URL from .env)")
    args = ap.parse_args()

    target = args.target or dotenv_values(BASE_DIR / ".env").get("NEON_DATABASE_URL", "")
    if not target:
        print("NEON_DATABASE_URL is missing in .env")
        return 1
    if not Path(args.sqlite).is_file():
        print(f"SQLite file not found: {args.sqlite}")
        return 1

    src = create_engine(f"sqlite:///{args.sqlite}")
    dst = create_engine(target)

    src_tables = set(inspect(src).get_table_names())
    model_tables = Base.metadata.sorted_tables
    unknown = sorted(src_tables - {t.name for t in model_tables})
    if unknown:
        print("Tables in SQLite that the code no longer defines (skipped):", ", ".join(unknown))

    print(f"{'table':34}{'rows':>8}")
    plan = []
    with src.connect() as s:
        for table in model_tables:
            if table.name not in src_tables:
                print(f"{table.name:34}{'(new, empty)':>8}")
                continue
            n = s.execute(text(f'SELECT COUNT(*) FROM "{table.name}"')).scalar()
            plan.append(table)
            print(f"{table.name:34}{n:>8}")

    if not args.copy:
        print("\nDry run only. Run again with --copy to create the tables in Neon and copy the rows.")
        return 0

    Base.metadata.create_all(dst)

    with dst.connect() as d:
        filled = [t.name for t in model_tables if d.execute(select(t).limit(1)).first() is not None]
    if filled:
        print("\nNeon already has data in:", ", ".join(filled))
        print("Nothing was copied. Empty those tables first if you want to copy again.")
        return 1

    with src.connect() as s, dst.begin() as d:
        for table in plan:
            src_cols = {c["name"] for c in inspect(src).get_columns(table.name)}
            cols = [c for c in table.columns if c.name in src_cols]
            missing = [c.name for c in table.columns if c.name not in src_cols]
            if missing:
                print(f"  {table.name}: column(s) not in SQLite, left at default: {', '.join(missing)}")
            result = s.execute(select(*cols))
            copied = 0
            while True:
                rows = result.fetchmany(BATCH)
                if not rows:
                    break
                d.execute(table.insert(), [dict(r._mapping) for r in rows])
                copied += len(rows)
            print(f"  copied {table.name}: {copied}")

        for table in plan:
            pk = list(table.primary_key.columns)
            if len(pk) == 1 and pk[0].name == "id" and pk[0].type.python_type is int:
                d.execute(text(
                    f"SELECT setval(pg_get_serial_sequence('\"{table.name}\"', 'id'), "
                    f"COALESCE((SELECT MAX(id) FROM \"{table.name}\"), 1), "
                    f"(SELECT MAX(id) FROM \"{table.name}\") IS NOT NULL)"
                ))

    print("\nDone. All rows were copied in one transaction.")
    with src.connect() as s, dst.connect() as d:
        bad = []
        for table in plan:
            a = s.execute(text(f'SELECT COUNT(*) FROM "{table.name}"')).scalar()
            b = d.execute(text(f'SELECT COUNT(*) FROM "{table.name}"')).scalar()
            if a != b:
                bad.append(f"{table.name} ({a} vs {b})")
        print("Row counts match for every table." if not bad else "Count mismatch: " + ", ".join(bad))
    return 0


if __name__ == "__main__":
    sys.exit(main())

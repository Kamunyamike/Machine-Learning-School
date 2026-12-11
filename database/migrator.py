"""Schema migrations: discover, lint, build schema.sql, and report pending migrations.

All schema changes live in ordered files under database/migrations/:

    migration_001_initial_schema.sql
    migration_002_dataset_workspace.sql
    migration_003_decision_journal.sql
    migration_004_portfolio_projects.sql
    ...

Rules (enforced by lint() and the test suite):

* file name ``migration_NNN_<snake_name>.sql``, versions contiguous from 001;
* wrapped in ``begin; ... commit;`` and idempotent (``if not exists``, ``on conflict``);
* records itself: ``insert into public.schema_migrations (version, name) values (N, '<name>')``;
* preserves learner data: no DROP TABLE/COLUMN, TRUNCATE or DELETE;
* never edited after release: fix forward with a new migration.

database/schema.sql is GENERATED from the migrations (one paste for a brand
new project). Regenerate it with:

    python -m database.migrator build

Other commands:

    python -m database.migrator list                 # versions and names
    python -m database.migrator check                # lint + schema.sql up to date (exit 1 on problems)
    python -m database.migrator pending --applied 1,2,3   # SQL to paste for what is missing

There is no direct database connection (V1 uses the Supabase SQL Editor):
the app reads public.schema_migrations to show applied and pending versions in
Settings > System Diagnostics, with the SQL to copy.
"""

from __future__ import annotations

import hashlib
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"
SCHEMA_FILE = Path(__file__).resolve().parent / "schema.sql"
TRACKING_TABLE = "schema_migrations"
FILE_PATTERN = re.compile(r"^migration_(\d{3})_([a-z0-9_]+)\.sql$")
DESTRUCTIVE = re.compile(r"\b(drop\s+table|drop\s+column|truncate|delete\s+from|alter\s+table\s+\S+\s+drop)\b",
                         re.IGNORECASE)
HEADER = """-- =============================================================================
-- ML Mentor AI: complete database schema (GENERATED FILE, do not edit)
--
-- Built from database/migrations/ by `python -m database.migrator build`.
-- To change the schema, add a new migration file instead (see docs/MIGRATIONS.md).
--
-- New project: paste this whole file into Supabase > SQL Editor > New query > Run.
-- Existing project: run only the migrations that Settings > System Diagnostics
-- lists as pending (or `python -m database.migrator pending --applied ...`).
-- Every migration is idempotent and preserves learner data, so re-running this
-- file is also safe.
--
-- Migrations included: {versions}
-- =============================================================================
"""


@dataclass(frozen=True)
class Migration:
    """One migration file."""

    version: int
    name: str
    path: Path
    sql: str

    @property
    def checksum(self) -> str:
        """Short SHA-256 of the file, to spot edits to released migrations."""
        return hashlib.sha256(self.sql.encode("utf-8")).hexdigest()[:12]

    @property
    def label(self) -> str:
        """'004 portfolio_projects'."""
        return f"{self.version:03d} {self.name}"


def discover(directory: Path = MIGRATIONS_DIR) -> list[Migration]:
    """All migrations in version order (files not matching the pattern are reported by lint)."""
    out = []
    for path in sorted(directory.glob("*.sql")):
        m = FILE_PATTERN.match(path.name)
        if m:
            out.append(Migration(int(m.group(1)), m.group(2), path, path.read_text(encoding="utf-8")))
    return sorted(out, key=lambda m: m.version)


def latest_version(migrations: list[Migration] | None = None) -> int:
    """Highest migration version in the repository."""
    migrations = migrations if migrations is not None else discover()
    return migrations[-1].version if migrations else 0


def _code_only(sql: str) -> str:
    return re.sub(r"--[^\n]*", "", sql)


def lint(directory: Path = MIGRATIONS_DIR) -> list[str]:
    """Problems with the migration files (empty list = all rules hold)."""
    problems = []
    for path in sorted(directory.glob("*.sql")):
        if not FILE_PATTERN.match(path.name):
            problems.append(f"{path.name}: name must be migration_NNN_<snake_name>.sql")
    migrations = discover(directory)
    versions = [m.version for m in migrations]
    if versions != list(range(1, len(versions) + 1)):
        problems.append(f"Versions must be contiguous from 001; found {versions}")
    for m in migrations:
        code = _code_only(m.sql).strip().lower()
        if not code.startswith("begin;") or not code.endswith("commit;"):
            problems.append(f"{m.path.name}: wrap the migration in begin; ... commit;")
        record = re.search(rf"insert\s+into\s+public\.{TRACKING_TABLE}\s*\(version,\s*name\)\s*values\s*"
                           rf"\(\s*{m.version}\s*,\s*'{m.name}'\s*\)\s*on\s+conflict", code)
        if not record:
            problems.append(f"{m.path.name}: must record itself with insert into public.{TRACKING_TABLE} "
                            f"(version, name) values ({m.version}, '{m.name}') on conflict (version) do nothing")
        destructive = DESTRUCTIVE.search(code)
        if destructive:
            problems.append(f"{m.path.name}: '{destructive.group(0)}' would remove learner data; "
                            "migrations must preserve data")
        for stmt in re.findall(r"create\s+(table|index)\s+(?!if\s+not\s+exists)", code):
            problems.append(f"{m.path.name}: use 'create {stmt} if not exists' so the migration is idempotent")
    return problems


def build_schema(migrations: list[Migration] | None = None) -> str:
    """The full schema.sql: header plus every migration in order."""
    migrations = migrations if migrations is not None else discover()
    parts = [HEADER.format(versions=", ".join(m.label for m in migrations))]
    for m in migrations:
        parts.append(f"\n-- >>> {m.path.name}\n{m.sql.strip()}\n")
    return "".join(parts)


def schema_is_current() -> bool:
    """True when schema.sql equals what build_schema() produces."""
    return SCHEMA_FILE.exists() and SCHEMA_FILE.read_text(encoding="utf-8") == build_schema()


OBJECT_PATTERNS = {
    "table": re.compile(r"create\s+table\s+if\s+not\s+exists\s+(?:public\.)?(\w+)", re.IGNORECASE),
    "function": re.compile(r"create\s+or\s+replace\s+function\s+(?:public\.)?(\w+)", re.IGNORECASE),
}
ALTER_ADD = re.compile(r"alter\s+table\s+(?:public\.)?(\w+)\s+add\s+column\s+if\s+not\s+exists\s+(\w+)",
                       re.IGNORECASE)
BUCKET_INSERT = re.compile(r"insert\s+into\s+storage\.buckets[^;]*?values(.*?);", re.IGNORECASE | re.DOTALL)


def created_objects(migration: Migration) -> dict[str, set[str]]:
    """Tables, functions, columns ('table.column') and buckets a migration creates."""
    code = _code_only(migration.sql)
    out = {kind: {m.lower() for m in pattern.findall(code)} for kind, pattern in OBJECT_PATTERNS.items()}
    out["column"] = {f"{t.lower()}.{c.lower()}" for t, c in ALTER_ADD.findall(code)}
    out["bucket"] = {b.lower() for values in BUCKET_INSERT.findall(code)
                     for b in re.findall(r"\(\s*'([\w-]+)'", values)}
    return out


def created_by(kind: str, name: str, migrations: list[Migration] | None = None) -> Migration | None:
    """The migration that creates a table, function, column ('table.column') or bucket, if any."""
    for m in migrations if migrations is not None else discover():
        if name.lower() in created_objects(m).get(kind, set()):
            return m
    return None


def setup_fix(kind: str | None = None, name: str | None = None) -> str:
    """The instruction for a missing database object: always the migration workflow, never schema recreation."""
    m = created_by(kind, name) if kind and name else None
    where = (f" The {kind} '{name}' is created by migration {m.label}." if m else "")
    return ("Apply pending migration(s) in System Diagnostics." + where + " Open Settings, System Diagnostics, "
            "Migrations, copy the SQL shown there into the Supabase SQL Editor and run it. Migrations only add "
            "what is missing and keep all existing data.")


def pending(applied: Iterable[int] | None, migrations: list[Migration] | None = None) -> list[Migration]:
    """Migrations not in ``applied``. ``None`` (no tracking table yet) means none are recorded."""
    migrations = migrations if migrations is not None else discover()
    done = set(applied or [])
    return [m for m in migrations if m.version not in done]


def pending_sql(applied: Iterable[int] | None) -> str:
    """The SQL to paste into the Supabase SQL Editor to bring a database up to date."""
    todo = pending(applied)
    if not todo:
        return "-- Nothing to do: every migration is applied.\n"
    return "".join(f"-- >>> {m.path.name}\n{m.sql.strip()}\n\n" for m in todo)


def applied_versions(client: Any) -> list[int] | None:
    """Versions recorded in public.schema_migrations, or None if the table does not exist yet."""
    from database.errors import describe

    try:
        rows = client.table(TRACKING_TABLE).select("version").order("version").execute().data
    except Exception as exc:
        if describe(exc).category == "missing_table":
            return None
        raise
    return [int(r["version"]) for r in rows]


def main(argv: list[str] | None = None) -> int:
    """CLI: list | build | check | pending --applied 1,2,3"""
    args = list(sys.argv[1:] if argv is None else argv)
    command = args[0] if args else "list"
    if command == "list":
        for m in discover():
            print(f"{m.label:40} {m.checksum}")
        return 0
    if command == "build":
        SCHEMA_FILE.write_text(build_schema(), encoding="utf-8")
        print(f"Wrote {SCHEMA_FILE.relative_to(SCHEMA_FILE.parent.parent)} from {len(discover())} migrations.")
        return 0
    if command == "check":
        problems = lint()
        if not schema_is_current():
            problems.append("database/schema.sql is out of date: run python -m database.migrator build")
        print("\n".join(problems) if problems else f"OK: {len(discover())} migrations, schema.sql is current.")
        return 1 if problems else 0
    if command == "pending":
        applied: list[int] = []
        if "--applied" in args:
            raw = args[args.index("--applied") + 1] if len(args) > args.index("--applied") + 1 else ""
            applied = [int(v) for v in raw.split(",") if v.strip()]
        print(pending_sql(applied), end="")
        return 0
    print(main.__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())

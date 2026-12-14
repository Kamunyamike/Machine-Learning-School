"""Schema Consistency Check: compare database/schema.sql against the code.

Prevents table-name and column drift between the SQL schema and the Python
data layer. Pure static analysis: no database connection, nothing executed.

    python -m database.schema_consistency        # prints a report; exit code 1 on drift

It is also run by the test suite (tests/test_schema_consistency.py), so drift
fails CI. What it compares:

* Migrations: lint rules hold and schema.sql is the build of database/migrations/
* Tables:    CREATE TABLE (and ALTER TABLE ... ADD COLUMN) statements in schema.sql
             vs models.TABLES (REQUIRED_TABLES + FEATURE_TABLES)
             vs every .table("...") call in database/models.py
             vs the in-memory store (memory_client CHILD_TABLES, DEFAULTS, UNIQUE)
* Columns:   every column the code filters, orders, upserts on, inserts or
             updates (literal dicts) must exist in that table in schema.sql
* Functions: every .rpc("...") call must have a CREATE FUNCTION in schema.sql
* Buckets:   models.BUCKETS vs the storage.buckets INSERT in schema.sql

The live database is checked separately at startup (components/schema_guard.py)
and in Settings > System Diagnostics.
"""

from __future__ import annotations

import ast
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = ROOT / "database" / "schema.sql"
CODE_FILES = [ROOT / "database" / "models.py", ROOT / "database" / "workspace_store.py",
              ROOT / "database" / "coach_store.py", ROOT / "database" / "analytics_store.py",
              ROOT / "database" / "ai_usage_store.py",
              ROOT / "database" / "diagnostics.py"]
FILTER_METHODS = {"eq", "neq", "gt", "gte", "lt", "lte", "like", "ilike", "is_", "in_", "order"}
WRITE_METHODS = {"insert", "upsert", "update"}
NOT_COLUMNS = {"primary", "unique", "constraint", "check", "foreign", "exclude"}


# ---------------------------------------------------------------------------
# schema.sql
# ---------------------------------------------------------------------------

@dataclass
class SqlSchema:
    """What schema.sql defines."""

    tables: dict[str, set[str]] = field(default_factory=dict)   # table -> columns
    functions: set[str] = field(default_factory=set)
    buckets: set[str] = field(default_factory=set)


def _strip_sql_comments(sql: str) -> str:
    return re.sub(r"--[^\n]*", "", sql)


def _split_top_level(body: str) -> list[str]:
    """Split a CREATE TABLE body on commas outside parentheses and quotes (one item per column)."""
    parts, current, depth, quoted = [], [], 0, False
    for ch in body:
        if ch == "'":
            quoted = not quoted
        elif not quoted and ch == "(":
            depth += 1
        elif not quoted and ch == ")":
            depth -= 1
        elif not quoted and ch == "," and depth == 0:
            parts.append("".join(current))
            current = []
            continue
        current.append(ch)
    parts.append("".join(current))
    return [p for p in parts if p.strip()]


def parse_schema(sql: str) -> SqlSchema:
    """Extract tables (with columns), functions and storage buckets from schema SQL."""
    sql = _strip_sql_comments(sql)
    out = SqlSchema()
    for m in re.finditer(r"create\s+table\s+(?:if\s+not\s+exists\s+)?(?:public\.)?(\w+)\s*\((.*?)\n\);",
                         sql, re.IGNORECASE | re.DOTALL):
        columns: set[str] = set()
        for part in _split_top_level(m.group(2)):
            word = re.match(r"\s*(\w+)", part)
            if word and word.group(1).lower() not in NOT_COLUMNS:
                columns.add(word.group(1).lower())
        out.tables[m.group(1).lower()] = columns
    for table, column in re.findall(
            r"alter\s+table\s+(?:if\s+exists\s+)?(?:only\s+)?(?:public\.)?(\w+)\s+add\s+column\s+"
            r"(?:if\s+not\s+exists\s+)?(\w+)", sql, re.IGNORECASE):
        out.tables.setdefault(table.lower(), set()).add(column.lower())
    out.functions = {f.lower() for f in re.findall(
        r"create\s+(?:or\s+replace\s+)?function\s+(?:public\.)?(\w+)", sql, re.IGNORECASE)}
    for bucket_block in re.finditer(r"insert\s+into\s+storage\.buckets.*?values(.*?)on\s+conflict", sql,
                                    re.IGNORECASE | re.DOTALL):
        out.buckets |= set(re.findall(r"\(\s*'([\w-]+)'", bucket_block.group(1)))
    return out


# ---------------------------------------------------------------------------
# Python code
# ---------------------------------------------------------------------------

@dataclass
class CodeUsage:
    """Tables, columns, functions referenced by the data-layer code."""

    tables: dict[str, list[str]] = field(default_factory=dict)              # table -> "file:line"
    columns: dict[tuple[str, str], list[str]] = field(default_factory=dict)  # (table, col) -> sites
    functions: dict[str, list[str]] = field(default_factory=dict)


def _module_constants(tree: ast.Module) -> dict[str, str]:
    """Top-level NAME = "string" assignments (e.g. UPLOADS_TABLE)."""
    consts = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) \
                and isinstance(node.value.value, str):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    consts[target.id] = node.value.value
    return consts


def _str(node: ast.AST | None, consts: dict[str, str]) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return consts.get(node.id)
    return None


def _chain(call: ast.Call) -> list[ast.Call]:
    """Calls of a method chain, innermost first: client.table(x).select().eq() -> [table, select, eq]."""
    calls = []
    node: ast.AST = call
    while isinstance(node, ast.Call):
        calls.append(node)
        func = node.func
        node = func.value if isinstance(func, ast.Attribute) else None
    return list(reversed(calls))


def _literal_keys(node: ast.AST | None) -> list[str]:
    if isinstance(node, ast.Dict):
        return [k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)]
    return []


def _assigned_keys(func: ast.AST) -> dict[str, list[str]]:
    """name -> dict keys from ``name = {...}``, ``name: T = {...}`` and ``name["k"] = ...`` in a function."""
    keys: dict[str, list[str]] = {}
    for n in ast.walk(func):
        targets, value = [], None
        if isinstance(n, ast.Assign):
            targets, value = n.targets, n.value
        elif isinstance(n, ast.AnnAssign):
            targets, value = [n.target], n.value
        for t in targets:
            if isinstance(t, ast.Name):
                keys.setdefault(t.id, []).extend(_literal_keys(value))
            elif (isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name)
                  and isinstance(t.slice, ast.Constant) and isinstance(t.slice.value, str)):
                keys.setdefault(t.value.id, []).append(t.slice.value)
    return keys


def _dict_keys(node: ast.AST, assigned: dict[str, list[str]]) -> list[str]:
    if isinstance(node, ast.Name):
        return assigned.get(node.id, [])
    return _literal_keys(node)


def scan_code(path: Path) -> CodeUsage:
    """Find .table(...) chains, their columns, and .rpc(...) calls in one Python file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    shared = ROOT / "database" / "core.py"   # table-name constants imported from database.core
    consts = {**_module_constants(ast.parse(shared.read_text(encoding="utf-8"))), **_module_constants(tree)}
    usage = CodeUsage()
    for func in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
        assigns = _assigned_keys(func)
        seen: set[int] = set()
        for node in ast.walk(func):
            if not isinstance(node, ast.Call) or id(node) in seen:
                continue
            chain = _chain(node)
            seen.update(id(c) for c in chain)
            site = f"{path.name}:{node.lineno}"
            names = [c.func.attr if isinstance(c.func, ast.Attribute) else "" for c in chain]
            if "rpc" in names:
                fn = _str(chain[names.index("rpc")].args[0], consts) if chain[names.index("rpc")].args else None
                if fn:
                    usage.functions.setdefault(fn, []).append(site)
            if "table" not in names:
                continue
            table_call = chain[names.index("table")]
            table = _str(table_call.args[0], consts) if table_call.args else None
            if table is None:   # dynamic table name (e.g. a loop in diagnostics): checked via models.TABLES
                continue
            usage.tables.setdefault(table, []).append(site)
            for call, name in zip(chain, names):
                cols: list[str] = []
                if name in FILTER_METHODS and call.args:
                    col = _str(call.args[0], consts)
                    cols = [col] if col else []
                if name in WRITE_METHODS and call.args:
                    cols = _dict_keys(call.args[0], assigns)
                for kw in call.keywords:
                    if kw.arg == "on_conflict":
                        value = _str(kw.value, consts) or ""
                        cols += [c.strip() for c in value.split(",") if c.strip()]
                for col in cols:
                    usage.columns.setdefault((table, col.split(".")[0]), []).append(site)
    return usage


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def check(schema_sql: str | None = None) -> list[str]:
    """All drift problems found (empty list = consistent)."""
    from database import memory_client, models

    schema = parse_schema(schema_sql if schema_sql is not None else SCHEMA.read_text(encoding="utf-8"))
    problems: list[str] = []
    sql_tables = set(schema.tables) - set(models.INFRA_TABLES)
    declared = set(models.TABLES)

    for t in sorted(declared - sql_tables):
        problems.append(f"Table '{t}' is in models.TABLES but not created in schema.sql.")
    for t in sorted(sql_tables - declared):
        problems.append(f"Table '{t}' is created in schema.sql but missing from models.TABLES "
                        "(REQUIRED_TABLES or FEATURE_TABLES).")
    overlap = set(models.REQUIRED_TABLES) & set(models.FEATURE_TABLES)
    if overlap:
        problems.append(f"Tables listed as both required and feature tables: {sorted(overlap)}.")

    usage = CodeUsage()
    for path in CODE_FILES:
        u = scan_code(path)
        for k, v in u.tables.items():
            usage.tables.setdefault(k, []).extend(v)
        for k, v in u.columns.items():
            usage.columns.setdefault(k, []).extend(v)
        for k, v in u.functions.items():
            usage.functions.setdefault(k, []).extend(v)

    for t, sites in sorted(usage.tables.items()):
        if t not in sql_tables:
            problems.append(f"Code uses table '{t}' ({', '.join(sites)}) but schema.sql does not create it.")
    for (t, col), sites in sorted(usage.columns.items()):
        if t in schema.tables and col not in schema.tables[t]:
            problems.append(f"Code uses column '{t}.{col}' ({', '.join(sites)}) but schema.sql does not "
                            "define it.")
    for fn, sites in sorted(usage.functions.items()):
        if fn.lower() not in schema.functions:
            problems.append(f"Code calls function '{fn}' ({', '.join(sites)}) but schema.sql does not "
                            "create it.")

    for b in sorted(set(models.BUCKETS) - schema.buckets):
        problems.append(f"Bucket '{b}' is in models.BUCKETS but not created in schema.sql.")
    for b in sorted(schema.buckets - set(models.BUCKETS)):
        problems.append(f"Bucket '{b}' is created in schema.sql but missing from models.BUCKETS.")

    memory_tables = set(memory_client.CHILD_TABLES) | set(memory_client.DEFAULTS) | set(memory_client.UNIQUE)
    for t in sorted(memory_tables - sql_tables):
        problems.append(f"The in-memory store (memory_client.py) knows table '{t}' but schema.sql does not.")
    for t in sorted(memory_client.CHILD_TABLES):
        if t in schema.tables and "student_id" not in schema.tables[t]:
            problems.append(f"memory_client.CHILD_TABLES has '{t}', which has no student_id in schema.sql.")
    for column, emulated in (("created_at", memory_client.CREATED_AT_TABLES),
                             ("updated_at", memory_client.UPDATED_AT_TABLES)):
        expected = {t for t, cols in schema.tables.items() if column in cols}
        for t in sorted(expected - set(emulated)):
            problems.append(f"Table '{t}' has {column} in schema.sql but memory_client.py does not fill it "
                            "(demo mode would raise KeyError).")
        for t in sorted(set(emulated) - expected):
            problems.append(f"memory_client.py fills {column} for '{t}', which schema.sql does not define.")
    for t in sorted(sql_tables - {"users_profile", "student_id_counters"}):
        if "student_id" in schema.tables[t] and t not in memory_client.CHILD_TABLES:
            problems.append(f"Table '{t}' has student_id in schema.sql but is not in "
                            "memory_client.CHILD_TABLES (cascade delete would not be emulated).")
    return problems


def check_all() -> list[str]:
    """Migration rules + schema.sql generated from them + schema/code consistency."""
    from database import migrator

    problems = [f"Migrations: {p}" for p in migrator.lint()]
    if not migrator.schema_is_current():
        problems.append("database/schema.sql is out of date with database/migrations: run "
                        "python -m database.migrator build")
    return problems + check()


def report() -> str:
    """Human-readable result."""
    from database import models

    schema = parse_schema(SCHEMA.read_text(encoding="utf-8"))
    problems = check_all()
    lines = ["Schema Consistency Check: database/migrations -> schema.sql vs database/models.py",
             f"Tables in schema.sql:  {', '.join(sorted(schema.tables))}",
             f"Required tables:       {', '.join(models.REQUIRED_TABLES)}",
             f"Feature tables:        {', '.join(f'{t} ({f})' for t, f in models.FEATURE_TABLES.items())}",
             f"Functions:             {', '.join(sorted(schema.functions))}",
             f"Buckets:               {', '.join(sorted(schema.buckets))}", ""]
    lines += ([f"DRIFT: {p}" for p in problems] if problems else
              ["OK: schema.sql and the code agree on every table, column, function and bucket."])
    return "\n".join(lines)


def main() -> int:
    """CLI entry point: print the report; exit 1 on drift."""
    print(report())
    return 1 if check_all() else 0


if __name__ == "__main__":
    sys.exit(main())

"""Only compile aggregate plans. No raw model SQL enters a driver."""
import json
import os
import random
import re
import sqlite3
from dataclasses import dataclass

from rag import catalog, ollama

TEXT = {"Sex", "Department", "Category"}
OPS = {"count": "COUNT", "average": "AVG", "sum": "SUM", "minimum": "MIN", "maximum": "MAX"}
PII = re.compile(r"@|(?:\d[ ().+\-/]*){7,}|\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]){11,30}\b|"
                 r"\b(?:ssn|dob|email|phone|address|patient[ _-]?(?:id|name))\b", re.I)


def screen(question):
    if not question.strip() or len(question) > 500 or PII.search(question):
        raise ValueError("Ask a short aggregate question without personal identifiers.")
    return question.strip()


def mask(value):
    return "[REDACTED]" if isinstance(value, str) and PII.search(value) else value


@dataclass(frozen=True)
class Proposal:
    table: str
    sql: str


def compile_plan(plan, allowed):
    if not isinstance(plan, dict) or set(plan) != {"table", "operation", "column", "group_by"}:
        raise ValueError("Unexpected plan")
    table, op, col, group = (plan[k] for k in ("table", "operation", "column", "group_by"))
    if not all(isinstance(v, str) for v in (table, op, col, group)):
        raise ValueError("Invalid field")
    if table not in allowed or op not in OPS:
        raise ValueError("Unsupported request")
    columns = catalog()[table]["columns"]
    if group and group not in columns:
        raise ValueError("Unknown group")
    if op == "count":
        if col != "*":
            raise ValueError("Expected row count")
        target = "*"
    else:
        if col not in columns or col in TEXT:
            raise ValueError("Expected numeric measure")
        target = f"\x60{col}\x60"
    prefix = f"\x60{group}\x60, " if group else ""
    suffix = f" GROUP BY \x60{group}\x60 ORDER BY \x60{group}\x60" if group else ""
    return Proposal(table, f"SELECT {prefix}{OPS[op]}({target}) AS metric FROM \x60{table}\x60{suffix} LIMIT 100")


def propose(question, retriever, mode="hybrid"):
    question = screen(question)
    hits = retriever.search(question, mode)[:2]
    if not hits:
        raise ValueError("No matching schema")
    schemas = {name: retriever.docs[name] for name, _ in hits}
    prompt = (
        'Return JSON only with keys table, operation, column, group_by. '
        'Use exact schema identifiers. operation is count, average, sum, minimum or maximum. '
        'For count use "*" as column. For no grouping use "" as group_by. '
        'Reject filters, joins, personal details and unsupported questions with {}. '
        'Schemas: ' + json.dumps(schemas) + '\nQuestion: ' + json.dumps(question)
    )
    answer = ollama("generate", model="gemma3", prompt=prompt, format="json",
                    stream=False, options={"temperature": 0})
    return compile_plan(json.loads(answer["response"]), schemas), hits


def demo():
    rng = random.Random(1507)
    conn = sqlite3.connect(":memory:")
    generators = {
        "heart_data": lambda: (rng.randint(20, 85), rng.choice("MF"), rng.randint(85, 180),
                               rng.randint(120, 330), rng.randrange(2)),
        "diabetes_data": lambda: (rng.randint(20, 85), rng.randint(60, 220),
                                  round(rng.uniform(17, 42), 1), rng.randrange(2)),
        "visits": lambda: (rng.choice(["Dental", "Eye", "General"]), rng.randrange(90), rng.randrange(200)),
        "pharmacy": lambda: (rng.choice(["A", "B", "C"]), rng.randrange(300), rng.randrange(80)),
    }
    for table, gen in generators.items():
        cols = list(catalog()[table]["columns"])
        conn.execute(f"CREATE TABLE {table} ({', '.join(cols)})")
        conn.executemany(f"INSERT INTO {table} VALUES ({','.join('?' for _ in cols)})",
                         [gen() for _ in range(250)])
    conn.commit()
    conn.execute("PRAGMA query_only=ON")
    return conn


def connect(source):
    if source == "Demo":
        return demo()
    if source != "MySQL":
        raise ValueError("Invalid source")
    import pymysql
    from dotenv import load_dotenv
    load_dotenv()
    conn = pymysql.connect(host=os.environ["DB_HOST"], user=os.environ["DB_USER"],
                           password=os.environ["DB_PASSWORD"], database=os.environ["DB_NAME"],
                           read_timeout=15, connect_timeout=5)
    with conn.cursor() as cur:
        cur.execute("START TRANSACTION READ ONLY")
    return conn


def execute(proposal, source, *, approved=False):
    if approved is not True:
        raise PermissionError("Approval required")
    conn = connect(source)
    try:
        cur = conn.cursor()
        cur.execute(proposal.sql)
        keys = [field[0] for field in cur.description]
        return [dict(zip(keys, map(mask, row))) for row in cur.fetchall()]
    finally:
        conn.close()

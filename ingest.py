"""Read the five MWI data sources and retain the original evidence locators."""

import csv
import json
import os
import re
import sqlite3
import subprocess
import tempfile
from bisect import bisect_left
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import NamedTuple
from xml.etree import ElementTree
from zipfile import ZipFile


class Evidence(NamedTuple):
    source: str
    citation: str
    title: str
    body: str
    origin: str = ""
    parent: str = ""
    position: int = 0
    timestamp: str = ""
    status: str = ""


SOURCE_TYPES = ("SQL", "DOC", "EMAIL", "SLACK", "LOG")
DATABASE_PATH = Path("database/mwi_enterprise.db")
TIMESTAMP_FIELDS = (
    "timestamp_utc", "timestamp", "ts", "sent_at", "created_at", "paid_at", "event_time", "date",
)
STATUS_FIELDS = ("status", "state", "approval_status", "result", "action")


def field_text(record, fields):
    return next((str(record[field]) for field in fields if record.get(field) not in (None, "")), "")


def record_evidence(source, citation, title, record, origin="", parent="", position=0):
    timestamp = field_text(record, TIMESTAMP_FIELDS)
    status = field_text(record, STATUS_FIELDS)
    for chunk in chunks(describe(record)):
        yield Evidence(source, citation, title, chunk, origin, parent, position, timestamp, status)


def describe(record):
    return "\n".join(
        f"{key}: {value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)}"
        for key, value in record.items()
        if value is not None and not isinstance(value, bytes)
    )


def chunks(text, size=1600, overlap=200):
    text = " ".join(text.split())
    while len(text) > size:
        end = text.rfind(" ", size // 2, size + 1)
        end = size if end == -1 else end
        yield text[:end]
        next_start = text.find(" ", end - overlap, end)
        text = text[next_start + 1 if next_start != -1 else end:].lstrip()
    if text:
        yield text


def pages_or_sections(path):
    if path.suffix.lower() == ".pdf":
        output = subprocess.run(
            ["pdftotext", "-layout", str(path.resolve()), "-"],
            capture_output=True, check=True, text=True, encoding="utf-8",
        ).stdout
        yield from ((f"p{page}", text) for page, text in enumerate(output.split("\f"), 1))
        return

    if path.suffix.lower() == ".docx":
        namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        with ZipFile(path) as archive:
            root = ElementTree.fromstring(archive.read("word/document.xml"))
        paragraphs = []
        section = "body"
        for paragraph in root.iter(f"{namespace}p"):
            text = "".join(node.text or "" for node in paragraph.iter(f"{namespace}t"))
            style = paragraph.find(f"{namespace}pPr/{namespace}pStyle")
            if style is not None and style.get(f"{namespace}val", "").lower().startswith("heading") and text:
                yield section, "\n".join(paragraphs)
                section, paragraphs = text, []
            paragraphs.append(text)
        yield section, "\n".join(paragraphs)
        return

    section = "body"
    paragraphs = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        heading = re.match(r"^#{1,6}\s+(.+?)\s*#*\s*$", line) if path.suffix.lower() == ".md" else None
        if heading:
            yield section, "\n".join(paragraphs)
            section, paragraphs = heading[1], []
        paragraphs.append(line)
    yield section, "\n".join(paragraphs)


def documents(directory):
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".pdf", ".docx", ".md", ".txt"}:
            continue
        for position, (section, text) in enumerate(pages_or_sections(path), 1):
            title = f"{path.name} {section}"
            citation = f"[DOC: {path.name}#{section}]"
            for chunk in chunks(text):
                yield Evidence("DOC", citation, title, chunk, str(path), str(path), position)


def json_records(path, fields):
    records = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(records, dict):
        for field in fields:
            if isinstance(records.get(field), list):
                records = records[field]
                break
    if not isinstance(records, list) or any(not isinstance(record, dict) for record in records):
        raise ValueError(f"Expected an array of objects in {path}")
    return records


def communications(path, source, names, id_fields):
    records = json_records(path, (*names, "data", "records", "items"))
    for position, record in enumerate(records, 1):
        record_id = next((record[field] for field in id_fields if record.get(field)), None)
        if record_id is None:
            raise ValueError(f"Record is missing its {source} citation ID in {path}")
        title = " ".join(
            str(record[field])
            for field in ("subject", "channel", "channel_name", "sender", "from")
            if record.get(field)
        )
        thread = field_text(record, ("thread_id", "thread_ts", "conversation_id"))
        channel = field_text(record, ("channel_id", "channel", "channel_name"))
        parent = "/".join(part for part in (channel, thread) if part)
        yield from record_evidence(
            source, f"[{source}: {record_id}]", title, record, str(path), parent, position
        )


def json_log_records(path):
    raw = path.read_text(encoding="utf-8-sig")
    if not raw.lstrip().startswith("["):
        for line, text in enumerate(raw.splitlines(), 1):
            if text.strip():
                try:
                    record = json.loads(text)
                except json.JSONDecodeError:
                    record = text
                yield line, record
        return

    newlines = [match.start() for match in re.finditer("\n", raw)]
    decoder = json.JSONDecoder()
    json.loads(raw)
    offset = raw.index("[") + 1
    while True:
        while raw[offset] in " \t\r\n,":
            offset += 1
        if raw[offset] == "]":
            break
        line = bisect_left(newlines, offset) + 1
        record, offset = decoder.raw_decode(raw, offset)
        yield line, record


def log_records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if path.suffix.lower() == ".csv":
            reader = csv.reader(stream)
            header = next(reader, [])
            line = reader.line_num + 1
            for row in reader:
                if row:
                    yield line, dict(zip(header, row))
                line = reader.line_num + 1
        else:
            yield from enumerate(stream, 1)


def logs(directory):
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".json", ".jsonl", ".csv", ".log", ".txt"}:
            continue
        records = json_log_records(path) if path.suffix.lower() in {".json", ".jsonl"} else log_records(path)
        for line, record in records:
            citation = f"[LOG: {path.name}:{line}]"
            if isinstance(record, dict):
                parent = field_text(record, ("request_id", "trace_id", "correlation_id")) or str(path)
                yield from record_evidence("LOG", citation, path.name, record, str(path), parent, line)
            else:
                for chunk in chunks(str(record)):
                    timestamp = re.search(r"\b\d{4}-\d{2}-\d{2}T[^\s,]+", chunk)
                    yield Evidence(
                        "LOG", citation, path.name, chunk, str(path), str(path), line,
                        timestamp[0] if timestamp else "",
                    )


def quote_identifier(identifier):
    return '"' + identifier.replace('"', '""') + '"'


def database_rows(path):
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        tables = connection.execute(
            "SELECT name FROM pragma_table_list WHERE schema = 'main' "
            "AND type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        for (table,) in tables:
            columns = connection.execute(
                "SELECT name FROM pragma_table_info(?) WHERE pk > 0 ORDER BY pk", (table,)
            ).fetchall()
            if not columns:
                continue
            for row in connection.execute(f"SELECT * FROM {quote_identifier(table)}"):
                yield from sql_evidence(path, table, tuple(column for (column,) in columns), dict(row))


def sql_evidence(path, table, keys, record):
    key = "/".join(str(record[column]) for column in keys)
    yield from record_evidence("SQL", f"[SQL: {table}:{key}]", table, record, str(path), table)


def load_dataset(root: Path):
    required = (
        root / DATABASE_PATH,
        root / "emails/emails.json",
        root / "slack/messages.json",
    )
    for path in required:
        if not path.is_file():
            raise ValueError(f"Missing dataset file {path}")
    for directory in (root / "documents", root / "logs"):
        if not directory.is_dir():
            raise ValueError(f"Missing dataset directory {directory}")

    yield from database_rows(required[0])
    yield from communications(required[1], "EMAIL", ("emails", "messages"), ("email_id", "id", "message_id"))
    yield from communications(required[2], "SLACK", ("messages",), ("message_id", "id", "slack_id", "msg_id"))
    yield from documents(root / "documents")
    yield from documents(root / "emails")
    yield from logs(root / "logs")


def build_index(dataset, index):
    dataset, index = dataset.resolve(), index.resolve()
    if index.is_relative_to(dataset):
        raise ValueError("Choose an index path outside the dataset directory.")
    if index.exists():
        with closing(sqlite3.connect(f"{index.as_uri()}?mode=ro", uri=True)) as connection:
            existing = connection.execute(
                "SELECT sql FROM sqlite_schema WHERE type = 'table' AND name = 'evidence'"
            ).fetchone()
        if not existing or "USING fts5" not in existing[0]:
            raise ValueError(f"Cannot replace {index} because it is not an evidence index.")
    index.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=index.parent, prefix=".index-", delete=False) as temporary:
        temporary_path = Path(temporary.name)

    counts = Counter()

    def counted_rows():
        for row in load_dataset(dataset):
            counts[row.source] += 1
            yield row

    try:
        with closing(sqlite3.connect(temporary_path)) as connection, connection:
            connection.execute(
                "CREATE VIRTUAL TABLE evidence USING fts5("
                "source UNINDEXED, citation, title, body, origin UNINDEXED, parent UNINDEXED, "
                "position UNINDEXED, timestamp UNINDEXED, status UNINDEXED, tokenize='porter unicode61')"
            )
            connection.execute("CREATE TABLE index_metadata (dataset_path TEXT NOT NULL)")
            connection.execute("INSERT INTO index_metadata VALUES (?)", (str(dataset),))
            connection.executemany("INSERT INTO evidence VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", counted_rows())
            missing = set(SOURCE_TYPES) - counts.keys()
            if missing:
                raise ValueError(f"No citable evidence indexed for {', '.join(sorted(missing))}")
        os.replace(temporary_path, index)
    finally:
        temporary_path.unlink(missing_ok=True)
    return counts

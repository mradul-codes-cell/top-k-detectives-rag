"""Keyword retrieval, exact identifier follow-ups, and source context."""

import heapq
import json
import math
import re
import sqlite3
from array import array
from collections import Counter
from contextlib import closing
from urllib.request import Request, urlopen

from ingest import SOURCE_TYPES, Evidence

WORDS = re.compile(r"[^\W_]+", re.UNICODE)
IDENTIFIERS = re.compile(
    r"\b[A-Z]{2,12}(?:[-_][A-Z0-9]+)*[-_]\d{2,}\b"
    r"|\b[\w.-]+\.(?:csv|json|zip|pdf|docx|tar\.gz|tgz|log)\b"
    r"|\b[a-z0-9]+(?:[-_][a-z0-9]+){2,}\b"
)
RECORD_ID = re.compile(r"[A-Z]{2,12}(?:[-_][A-Z0-9]+)*[-_]\d{2,}$")
RESOURCE = re.compile(r"\bs3://([a-z0-9.-]+)", re.IGNORECASE)
STOP_WORDS = set(
    "a an and are as at be by caused did do does for from had has have how i in inside is it"
    " its me of on or the that their them these this to was were what when where which"
    " who why will with would which how despite".split()
)
ALIASES = {
    "onboarding": ("checklist", "KYC", "verification"),
    "payout": ("disbursement", "payment", "settlement"),
    "approved": ("approval", "authorized", "signoff"),
    "failed": ("incomplete", "missing", "pending", "waiver"),
    "exposure": ("exposed", "public", "incident", "ACL"),
    "pii": ("personal data", "personally identifiable information"),
    "standard": ("policy", "configuration", "controls"),
    "q3": ("third quarter",),
}

FIELDS = "source, citation, title, body, origin, parent, position, timestamp, status"


def terms(text):
    return list(dict.fromkeys(word for word in WORDS.findall(text.lower()) if word not in STOP_WORDS))


def phrase(text):
    return '"' + " ".join(WORDS.findall(text)) + '"'


def query_parts(question):
    primary = terms(question)[:24]
    if not primary:
        return []
    queries = [" OR ".join(map(phrase, primary))]
    for part in re.split(r"[?;,.]|\b(?:and|despite)\b", question, flags=re.IGNORECASE)[:5]:
        words = terms(part)
        if len(words) >= 2:
            queries.append(" OR ".join(map(phrase, words)))
    anchors = [word for word in primary if word in ALIASES]
    if len(anchors) >= 2:
        queries.append(" OR ".join(
            f"({phrase(left)} AND {phrase(right)})" for left, right in zip(anchors, anchors[1:])
        ))
    if anchors:
        queries.append(" OR ".join(phrase(alias) for anchor in anchors for alias in ALIASES[anchor]))
    return list(dict.fromkeys(queries))


def identifiers(text):
    values = list(dict.fromkeys(IDENTIFIERS.findall(text)))
    return sorted(values, key=lambda value: (not bool(RECORD_ID.fullmatch(value)), len(value)))


def search_rows(connection, query, limit, source=None):
    filter_source = " AND source = ?" if source else ""
    params = (query, source, limit) if source else (query, limit)
    rows = connection.execute(
        f"SELECT rowid, {FIELDS} FROM evidence WHERE evidence MATCH ?{filter_source} "
        "ORDER BY bm25(evidence, 0, 0.2, 1.6, 1), rowid LIMIT ?", params,
    )
    return [(rowid, Evidence(*fields)) for rowid, *fields in rows]


def exact_rows(connection, anchor, limit=12):
    boundary = re.compile(rf"(?<![\w-]){re.escape(anchor)}(?![\w-])", re.IGNORECASE)
    return [
        (rowid, row) for rowid, row in search_rows(connection, phrase(anchor), limit)
        if boundary.search(f"{row.citation}\n{row.title}\n{row.body}")
    ]


def neighbors(connection, item):
    if not item.parent or item.source not in {"EMAIL", "LOG", "SLACK"}:
        return []
    # Keep contextual messages and log events separately citable.
    rows = connection.execute(
        f"SELECT {FIELDS} FROM evidence WHERE source = ? AND origin = ? AND parent = ? "
        "AND (position != ? OR body != ?) "
        "AND (? != 'LOG' OR ? != ? OR abs(position - ?) <= 3) "
        "ORDER BY abs(position - ?), rowid LIMIT 2",
        (item.source, item.origin, item.parent, item.position, item.body,
         item.source, item.parent, item.origin, item.position, item.position),
    )
    return [Evidence(*row) for row in rows]


def retrieve(index, question, limit, semantic_hits=()):
    if not index.is_file():
        raise ValueError(f"Index not found at {index}. Run the index command first.")
    queries = query_parts(question)
    if not queries:
        return []

    hits, scores = {}, Counter()
    selected, per_citation = [], Counter()

    def add(row):
        if len(selected) < limit and row not in selected and per_citation[row.citation] < 2:
            selected.append(row)
            per_citation[row.citation] += 1

    def score(rows, weight=1):
        for rank, (rowid, row) in enumerate(rows, 1):
            hits[rowid] = row
            scores[rowid] += weight / (20 + rank)

    with closing(sqlite3.connect(f"{index.resolve().as_uri()}?mode=ro", uri=True)) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(evidence)")}
        if "origin" not in columns:
            raise ValueError("This evidence index is out of date. Rebuild it with the index command.")

        explicit = identifiers(question)
        requested_records = [value for value in explicit if RECORD_ID.fullmatch(value)]
        direct = [hit for anchor in requested_records for hit in exact_rows(connection, anchor)]
        if requested_records and not direct:
            return []
        for number, query in enumerate(queries):
            score(search_rows(connection, query, max(18, limit)), 2 if number == 0 else 1)

        combined = " OR ".join(f"({query})" for query in queries)
        by_source = {
            source: search_rows(connection, combined, 4, source)
            for source in SOURCE_TYPES
        }
        for source_hits in by_source.values():
            score(source_hits)
        score(semantic_hits, 2)
        score(direct, 3)

        seeds = [hits[rowid] for rowid, _ in scores.most_common(5)]
        seed_texts = [f"{row.title} {row.body}" for row in seeds]
        resources = list(dict.fromkeys(RESOURCE.findall(" ".join(seed_texts))))
        strongest_sql = next((hits[rowid] for rowid, _ in scores.most_common() if hits[rowid].source == "SQL"), None)
        focus = [*resources, *(requested_records or (identifiers(strongest_sql.citation) if strongest_sql else []))]
        anchors = Counter(
            anchor for text in seed_texts for anchor in identifiers(text)
            if not anchor.startswith(("EM-", "SL-"))
        )
        pending = list(dict.fromkeys([*explicit, *focus, *(value for value, _ in anchors.most_common())]))
        searched = set()
        linked = []
        resource_events = []
        for _ in range(2):
            next_rows = []
            for anchor in pending[:4]:
                searched.add(anchor.casefold())
                rows = exact_rows(connection, anchor)
                score(rows, 2)
                next_rows.extend(row for _, row in rows[:3] if row not in seeds and row not in linked)
                if anchor in resources:
                    resource_events.extend(row for _, row in rows[:3] if row.source == "LOG")
            if not next_rows:
                break
            linked.extend(next_rows)
            pending = [
                value for value in identifiers(" ".join(row.title + " " + row.body for row in next_rows))
                if value.casefold() not in searched
            ]
            if not pending:
                break

        ranked = [hits[rowid] for rowid, _ in scores.most_common()]
        for row in ranked[:max(1, limit // 4)]:
            add(row)
        if resource_events and set(terms(question)).intersection({"bucket", "exposure", "storage", "acl", "object"}):
            add(resource_events[0])
        if limit >= 8 and focus:
            exact_terms = {value.casefold() for value in focus}
            matching_email = next((
                row for row in ranked
                if row.source == "EMAIL"
                and exact_terms.intersection(value.casefold() for value in identifiers(f"{row.title} {row.body}"))
            ), None)
            if matching_email:
                add(matching_email)
                for related in neighbors(connection, matching_email)[:1]:
                    add(related)
        if limit >= 8:
            for source in ("EMAIL", "DOC", "SLACK", "SQL", "LOG"):
                candidates = [row for row in ranked if row.source == source]
                for row in candidates[:2]:
                    add(row)
        for row in selected[:limit // 4]:
            for adjacent in neighbors(connection, row)[:1]:
                add(adjacent)
        for row in ranked:
            add(row)
    return selected


EMBED_URL = "http://127.0.0.1:11434/api/embed"


def embed_texts(model, texts):
    request = Request(
        EMBED_URL,
        data=json.dumps({"model": model, "input": texts}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=120) as response:
        vectors = json.load(response).get("embeddings")
    if not isinstance(vectors, list) or len(vectors) != len(texts):
        raise ValueError("The embedding endpoint returned the wrong number of vectors.")
    normalized = []
    for vector in vectors:
        if not isinstance(vector, list) or not vector or any(
            type(value) not in (int, float) or not math.isfinite(value) for value in vector
        ):
            raise ValueError("The embedding endpoint returned an invalid vector.")
        magnitude = math.hypot(*vector)
        if not magnitude:
            raise ValueError("The embedding endpoint returned a zero-length vector.")
        normalized.append(array("f", (value / magnitude for value in vector)))
    if len({len(vector) for vector in normalized}) > 1:
        raise ValueError("The embedding endpoint returned inconsistent dimensions.")
    return normalized


def build_embeddings(index, model):
    if not index.is_file():
        raise ValueError("Run the index command before building embeddings.")
    with closing(sqlite3.connect(f"{index.resolve().as_uri()}?mode=rw", uri=True)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS semantic_vectors (evidence_id INTEGER PRIMARY KEY, vector BLOB)")
        db.execute("CREATE TABLE IF NOT EXISTS semantic_model (name TEXT NOT NULL, dimensions INTEGER NOT NULL)")
        db.execute("DELETE FROM semantic_vectors")
        db.execute("DELETE FROM semantic_model")
        rows = db.execute("SELECT rowid, title, body FROM evidence WHERE source IN ('DOC', 'EMAIL', 'SLACK') ORDER BY rowid")
        count, dimension = 0, None
        while batch := rows.fetchmany(32):
            vectors = embed_texts(model, [f"{title}\n{body}" for _, title, body in batch])
            if dimension is None:
                dimension = len(vectors[0])
            if any(len(vector) != dimension for vector in vectors):
                raise ValueError("Embedding dimensions changed while indexing.")
            db.executemany(
                "INSERT INTO semantic_vectors VALUES (?, ?)",
                ((row[0], vector.tobytes()) for row, vector in zip(batch, vectors)),
            )
            count += len(batch)
        if not count:
            raise ValueError("No documents, emails, or Slack messages are available to embed.")
        db.execute("INSERT INTO semantic_model VALUES (?, ?)", (model, dimension))
    return count


def semantic_search(index, question, limit=20):
    if not index.is_file():
        raise ValueError("Run the index command before using hybrid search.")
    with closing(sqlite3.connect(f"{index.resolve().as_uri()}?mode=ro", uri=True)) as db:
        if not db.execute("SELECT 1 FROM sqlite_schema WHERE name = 'semantic_model'").fetchone():
            raise ValueError("Run the embed command before using --hybrid.")
        model, dimensions = db.execute("SELECT name, dimensions FROM semantic_model").fetchone()
        (query,) = embed_texts(model, [question])
        if len(query) != dimensions:
            raise ValueError("The embedding model dimensions changed. Rebuild embeddings.")
        scores = (
            (sum(a * b for a, b in zip(query, array("f", blob))), rowid)
            for rowid, blob in db.execute("SELECT evidence_id, vector FROM semantic_vectors")
        )
        best = heapq.nlargest(limit, scores)
        return [
            (rowid, Evidence(*db.execute(f"SELECT {FIELDS} FROM evidence WHERE rowid = ?", (rowid,)).fetchone()))
            for _, rowid in best
        ]

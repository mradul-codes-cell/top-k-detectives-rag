"""Keyword retrieval, exact identifier follow-ups, and source context."""

import re
import sqlite3
from collections import Counter
from contextlib import closing

from ingest import SOURCE_TYPES, Evidence

WORDS = re.compile(r"[^\W_]+", re.UNICODE)
IDENTIFIERS = re.compile(
    r"\b[A-Z]{2,12}(?:[-_][A-Z0-9]+)*[-_]\d{2,}\b"
    r"|\b[a-z0-9]+(?:[-_][a-z0-9]+){2,}\b"
    r"|\b[\w.-]+\.(?:csv|json|zip|pdf|docx|tar\.gz|tgz|log)\b"
)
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
    return sorted(values, key=lambda value: (-bool(re.search(r"\d", value)), -len(value)))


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
        "AND position != ? AND (? != 'LOG' OR ? != ? OR abs(position - ?) <= 3) "
        "ORDER BY abs(position - ?), rowid LIMIT 2",
        (item.source, item.origin, item.parent, item.position,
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

        seeds = [hits[rowid] for rowid, _ in scores.most_common(5)]
        pending = list(dict.fromkeys([*identifiers(question), *identifiers(" ".join(r.title + " " + r.body for r in seeds))]))
        searched = set()
        linked = []
        for _ in range(2):
            next_rows = []
            for anchor in pending[:4]:
                searched.add(anchor.casefold())
                rows = exact_rows(connection, anchor)
                score(rows, 2)
                next_rows.extend(row for _, row in rows[:3] if row not in seeds and row not in linked)
            if not next_rows:
                break
            linked.extend(next_rows)
            for row in next_rows:
                if row.source in {"DOC", "EMAIL", "SLACK"}:
                    by_source[row.source].append((-1, row))
            pending = [
                value for value in identifiers(" ".join(row.title + " " + row.body for row in next_rows))
                if value.casefold() not in searched
            ]
            if not pending:
                break

        ranked = [hits[rowid] for rowid, _ in scores.most_common()]
        for row in ranked[:max(1, limit // 4)]:
            add(row)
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

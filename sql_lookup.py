"""Parameterized lookups over the original SQLite database."""

import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from ingest import Evidence, quote_identifier, sql_evidence

AMOUNT_COLUMNS = ("net_inr", "amount_inr", "amount", "total_amount", "payout_amount", "net_amount")
DATE_COLUMNS = ("paid_at", "payout_date", "transaction_date", "created_at", "detected_at", "date", "timestamp")
TABLE_TERMS = {
    "payout": ("payout", "settlement", "disbursement", "pay"),
    "creator": ("creator", "streamer", "partner", "cr"),
    "employee": ("employee", "staff", "emp"),
    "transaction": ("transaction", "payment", "txn"),
    "incident": ("incident", "inc"),
    "project": ("project", "prj"),
    "agency": ("agency", "ag"),
    "strike": ("strike", "dmca"),
}


@dataclass(frozen=True)
class Lookup:
    evidence: tuple[Evidence, ...] = ()
    calculation: str = ""
    exact_answer: str = ""


def schema(connection):
    tables = connection.execute(
        "SELECT name FROM pragma_table_list WHERE schema = 'main' "
        "AND type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    )
    return {
        table: connection.execute("SELECT name, pk FROM pragma_table_info(?) ORDER BY cid", (table,)).fetchall()
        for (table,) in tables
    }


def primary_key(columns):
    return tuple(column for column, key in sorted(columns, key=lambda item: item[1]) if key)


def choose_table(tables, question):
    words = set(re.findall(r"[a-z]+", question.lower()))
    matches = []
    for table, columns in tables.items():
        if not primary_key(columns):
            continue
        tokens = {token.rstrip("s") for token in table.lower().split("_")}
        exact = tokens & {word.rstrip("s") for word in words}
        equivalent = any(token in TABLE_TERMS and words.intersection(TABLE_TERMS[token]) for token in tokens)
        if exact or equivalent:
            score = 2 * len(exact) + int(equivalent)
            if tokens.intersection({"payout", "transaction"}) and words.intersection(
                {"paid", "amount", "approved", "settlement", "largest", "total"}
            ):
                score += 1
            if "payout" in tokens and "creator" in words and "settlement" in words:
                score += 2
            matches.append((score, table))
    matches.sort(reverse=True)
    if matches and (len(matches) == 1 or matches[0][0] > matches[1][0]):
        return matches[0][1]
    return None


def period(connection, table, date_column, question):
    quarter = re.search(
        r"\b(?:in|during)\s+(q\s*([1-4])|(?:first|second|third|fourth) quarter)\b", question
    )
    if not quarter:
        return None
    year = re.search(r"\b20\d{2}\b", question)
    if year:
        year = int(year[0])
    else:
        column = quote_identifier(date_column)
        bounds = connection.execute(
            f"SELECT min(substr({column}, 1, 4)), max(substr({column}, 1, 4)) "
            f"FROM {quote_identifier(table)} WHERE {column} GLOB '20[0-9][0-9]-*'"
        ).fetchone()
        if bounds[0] is None or bounds[0] != bounds[1]:
            return None
        year = int(bounds[0])
    ordinal = {"first": 1, "second": 2, "third": 3, "fourth": 4}
    number = int(quarter[2]) if quarter[2] else ordinal[quarter[1].split()[0]]
    month = 3 * number - 2
    return f"{year}-{month:02}-01", f"{year + (number == 4)}-{(month + 2) % 12 + 1:02}-01"


def linked_rows(connection, tables, table, row):
    foreign_keys = connection.execute(
        'SELECT "table", "from", "to" FROM pragma_foreign_key_list(?) '
        'GROUP BY id HAVING count(*) = 1', (table,)
    )
    for target, source_column, target_column in foreign_keys:
        keys = primary_key(tables.get(target, []))
        if len(keys) != 1 or target_column not in (None, keys[0]) or row[source_column] is None:
            continue
        record = connection.execute(
            f"SELECT * FROM {quote_identifier(target)} WHERE {quote_identifier(keys[0])} = ?",
            (row[source_column],),
        ).fetchone()
        if record is not None:
            yield target, keys, record


def payout_approver(connection, path, tables, question):
    match = re.fullmatch(
        r"(?:who|which employee)\s+(?:approved|authorized|authorised)\s+(?:the\s+)?payout\s+(pay-\d+)[?.\s]*",
        question,
    )
    if not match:
        return None
    payout_columns = {column for column, _ in tables.get("payouts", [])}
    employee_columns = {column for column, _ in tables.get("employees", [])}
    if not {"payout_id", "approved_by"} <= payout_columns or not {"emp_id", "name"} <= employee_columns:
        return None
    payout = connection.execute(
        "SELECT * FROM payouts WHERE payout_id = ?", (match[1].upper(),)
    ).fetchone()
    if payout is None or payout["approved_by"] is None:
        return None
    employee = connection.execute(
        "SELECT * FROM employees WHERE emp_id = ?", (payout["approved_by"],)
    ).fetchone()
    if employee is None or not employee["name"]:
        return None
    evidence = (
        *sql_evidence(path, "payouts", ("payout_id",), dict(payout)),
        *sql_evidence(path, "employees", ("emp_id",), dict(employee)),
    )
    text = f"{employee['name']} ({employee['emp_id']}) approved payout {payout['payout_id']}."
    return Lookup(evidence, exact_answer=text)


def lookup_evidence(path: Path, question: str, identifiers=(), limit=8):
    if not path.is_file() or limit < 1:
        return Lookup()
    question = question.lower()
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        tables = schema(connection)
        exact = payout_approver(connection, path, tables, question)
        if exact is not None:
            return exact
        table = choose_table(tables, question)
        if table is None:
            return Lookup()
        keys = primary_key(tables[table])
        columns = {column for column, _ in tables[table]}
        amount = next((column for column in AMOUNT_COLUMNS if column in columns), None)
        date = next((column for column in DATE_COLUMNS if column in columns), None)
        dates = period(connection, table, date, question) if date else None
        quarter_word = r"(?:q\s*[1-4]|(?:first|second|third|fourth) quarter)"
        if re.search(r"\b(?:in|during)\s+" + quarter_word + r"\b", question) and not dates:
            return Lookup()

        filters, params = [], []
        if dates:
            column = quote_identifier(date)
            filters.append(f"{column} >= ? AND {column} < ?")
            params.extend(dates)

        # Aggregates are emitted only for explicit whole-table payout questions
        # with a recognized period and small enough scope to cite every row.
        scope = r"(?:\s+(?:in|during)\s+q\s*[1-4](?:\s+20\d{2})?)?"
        count = re.fullmatch(r"\s*how many payouts(?: were there)?" + scope + r"[?.\s]*", question)
        total = re.fullmatch(r"\s*(?:what (?:is|was) the )?total payout amount" + scope + r"[?.\s]*", question)
        requested_aggregate = table.casefold() == "payouts" and bool(count or (total and amount))

        ids = tuple(dict.fromkeys(identifiers))[:8]
        if ids and len(keys) == 1 and not requested_aggregate:
            id_columns = [keys[0], *sorted(column for column in columns if column != keys[0] and column.endswith("_id"))]
            placeholders = ", ".join("?" for _ in ids)
            filters.append("(" + " OR ".join(
                f"{quote_identifier(column)} COLLATE NOCASE IN ({placeholders})"
                for column in id_columns
            ) + ")")
            params.extend(ids * len(id_columns))
        if table.casefold() == "payouts" and "status" in columns and re.search(r"\bpaid payouts?\b", question):
            filters.append("status COLLATE NOCASE = ?")
            params.append("paid")
        if not (filters or requested_aggregate or (amount and re.search(r"\b(?:largest|highest|smallest|lowest)\b", question))):
            return Lookup()

        table_sql = quote_identifier(table)
        where = " WHERE " + " AND ".join(filters) if filters else ""
        order = ", ".join(map(quote_identifier, keys))
        if amount and re.search(r"\b(?:largest|highest|smallest|lowest|major)\b", question):
            direction = "ASC" if re.search(r"\b(?:smallest|lowest)\b", question) else "DESC"
            order = f"{quote_identifier(amount)} {direction} NULLS LAST, {order}"

        rows = connection.execute(
            f"SELECT * FROM {table_sql}{where} ORDER BY {order} LIMIT ?", (*params, limit + 1)
        ).fetchall()
        calculation = ""
        if requested_aggregate and 0 < len(rows) <= limit:
            expression = "COUNT(*)" if count else f"SUM({quote_identifier(amount)})"
            value = connection.execute(f"SELECT {expression} FROM {table_sql}{where}", params).fetchone()[0]
            if value is not None:
                label = "payout row count" if count else f"total {amount}"
                interval = f" from {dates[0]} inclusive to {dates[1]} exclusive" if dates else " across the table"
                calculation = f"SQLite {label}{interval} = {value}. All contributing rows are included."

        evidence = []
        for row in rows[:limit]:
            evidence.extend(sql_evidence(path, table, keys, dict(row)))
            if not calculation:
                for target, target_keys, record in linked_rows(connection, tables, table, row):
                    evidence.extend(sql_evidence(path, target, target_keys, dict(record)))
        return Lookup(tuple(dict.fromkeys(evidence))[:limit], calculation)

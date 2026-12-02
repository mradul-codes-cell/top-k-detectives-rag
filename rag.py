"""Build a local evidence index and answer investigation questions from it."""

import argparse
import os
import re
import shlex
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from answer import describe_service_error, format_answer, format_calculation, generate
from ingest import DATABASE_PATH, build_index
from search import build_embeddings, identifiers, retrieve, semantic_search
from sql_lookup import Lookup, lookup_evidence


MODEL_ENV_KEYS = ("RAG_BASE_URL", "RAG_MODEL", "RAG_API_KEY")
DEFAULT_MODEL_URL = "http://127.0.0.1:11434/v1"


def model_settings(path):
    """Read model settings as data and give shell environment variables priority."""
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError:
        lines = []
    local = {}
    for number, line in enumerate(lines, 1):
        key, _, value = line.strip().removeprefix("export ").partition("=")
        key = key.strip()
        if key in MODEL_ENV_KEYS:
            try:
                values = shlex.split(value, comments=True)
            except ValueError:
                raise ValueError(f"Invalid {key} setting in {path.name} on line {number}.") from None
            if len(values) > 1:
                raise ValueError(f"Invalid {key} setting in {path.name} on line {number}.")
            local[key] = values[0] if values else ""
    settings = {key: os.environ.get(key, local.get(key, "")) for key in MODEL_ENV_KEYS}
    local_url = local.get("RAG_BASE_URL") or DEFAULT_MODEL_URL
    selected_url = settings["RAG_BASE_URL"] or DEFAULT_MODEL_URL
    if local_url.rstrip("/") != selected_url.rstrip("/") and "RAG_API_KEY" not in os.environ:
        settings["RAG_API_KEY"] = ""
    return settings


def structured_lookup(index, question, ranked):
    with closing(sqlite3.connect(f"{index.resolve().as_uri()}?mode=ro", uri=True)) as connection:
        source = connection.execute("SELECT dataset_path FROM index_metadata").fetchone()
    if not source:
        return Lookup()
    anchors = identifiers(question)
    if not re.search(r"\b(?:largest|highest|smallest|lowest)\b", question, re.IGNORECASE):
        anchors += identifiers(" ".join(f"{row.title} {row.body}" for row in ranked[:6]))
    return lookup_evidence(Path(source[0]) / DATABASE_PATH, question, anchors, limit=6)


def merge_evidence(ranked, structured, limit, structured_first=False):
    """Place related SQL rows beside the strongest search results."""
    selected, seen = [], set()
    anchor_count = 0 if structured_first else 4
    for row in [*ranked[:anchor_count], *structured[:4], *ranked[anchor_count:]]:
        key = (row.citation, row.body)
        if key not in seen:
            selected.append(row)
            seen.add(key)
        if len(selected) >= limit:
            break
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("data/evidence.sqlite3"))
    commands = parser.add_subparsers(dest="command", required=True)
    index_command = commands.add_parser("index", help="Build the evidence index")
    index_command.add_argument("dataset", type=Path)
    embed = commands.add_parser("embed", help="Build optional local Ollama embeddings")
    embed.add_argument("--model", default="embeddinggemma")
    ask = commands.add_parser("ask", help="Retrieve evidence and generate a cited answer")
    ask.add_argument("question")
    ask.add_argument("--evidence", action="store_true", help="Print evidence without calling a model")
    ask.add_argument("--limit", type=int, choices=range(1, 31), default=14, metavar="1-30")
    ask.add_argument("--model", help="Override RAG_MODEL for this answer")
    ask.add_argument("--hybrid", action="store_true", help="Combine text search with local embeddings")

    args = parser.parse_args()
    api_key = ""
    try:
        if args.command == "index":
            counts = build_index(args.dataset, args.index)
            print("Indexed " + ", ".join(f"{source} {count:,}" for source, count in sorted(counts.items())))
            return 0
        if args.command == "embed":
            print(f"Embedded {build_embeddings(args.index, args.model):,} evidence chunks.")
            return 0

        question = args.question.strip()
        if not question:
            raise ValueError("Enter a question.")
        semantic_hits = semantic_search(args.index, question) if args.hybrid else ()
        ranked = retrieve(args.index, question, args.limit, semantic_hits)
        lookup = structured_lookup(args.index, question, ranked)
        numeric_rank = bool(re.search(r"\b(?:largest|highest|smallest|lowest)\b", question, re.IGNORECASE))
        evidence = merge_evidence(ranked, lookup.evidence, args.limit, numeric_rank)
        direct_answer = lookup.exact_answer or lookup.calculation
        if direct_answer:
            evidence = list(lookup.evidence)
        if not evidence:
            print("No matching evidence found.")
        elif args.evidence:
            for row in evidence:
                print(f"{row.citation} {row.title}\n{row.body}\n")
        elif direct_answer:
            print(format_calculation(direct_answer, evidence))
        else:
            settings = model_settings(Path(__file__).resolve().with_name(".env"))
            model = args.model or settings["RAG_MODEL"]
            if not model:
                raise ValueError("Set RAG_MODEL in .env or use --model. For search only, add --evidence.")
            base_url = settings["RAG_BASE_URL"] or DEFAULT_MODEL_URL
            api_key = settings["RAG_API_KEY"]
            if urlsplit(base_url).hostname == "api.groq.com" and not api_key:
                raise ValueError("Set RAG_API_KEY in .env or the environment to use Groq.")
            print(format_answer(generate(question, evidence, model, base_url, api_key=api_key), evidence))
    except HTTPError as error:
        print(describe_service_error(error, api_key), file=sys.stderr)
        return 1
    except (URLError, OSError, ValueError, sqlite3.Error, subprocess.CalledProcessError, BadZipFile, ParseError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Measure retrieved citation coverage against a local set of verified cases."""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--index", type=Path, default=Path("data/evidence.sqlite3"))
    parser.add_argument("--hybrid", action="store_true")
    args = parser.parse_args()
    cli = Path(__file__).resolve().parents[1] / "rag.py"
    cases = json.loads(args.cases.read_text(encoding="utf-8"))

    found, expected, passed = 0, 0, 0
    start = perf_counter()
    for case in cases:
        command = [
            sys.executable, str(cli), "--index", str(args.index), "ask", case["question"], "--evidence",
        ]
        if args.hybrid:
            command.append("--hybrid")
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        citations = set(re.findall(r"^\[(?:DOC|EMAIL|LOG|SLACK|SQL): [^\]\n]+\]", result.stdout, re.MULTILINE))
        groups = case["evidence_groups"]
        recovered = sum(bool(citations.intersection(group)) for group in groups)
        found += recovered
        expected += len(groups)
        ok = recovered == len(groups) if groups else not citations
        passed += ok
        print(f"{'PASS' if ok else 'MISS'} {case['question']}")
        if not ok:
            for group in groups:
                if not citations.intersection(group):
                    print(f"  Missing one of: {', '.join(group)}")
    elapsed = perf_counter() - start
    print(f"Passed {passed}/{len(cases)} cases and retrieved {found}/{expected} evidence groups in {elapsed:.2f}s.")
    return int(passed != len(cases))


if __name__ == "__main__":
    raise SystemExit(main())

# SPDX-License-Identifier: Apache-2.0
"""Convert a generated JSON array to JSONL after structural checks."""
import argparse
import json
from pathlib import Path

from common import check_record


def convert(source, output):
    records = json.loads(Path(source).read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("Expected a nonempty JSON array")
    rules = json.loads((Path(__file__).resolve().parent.parent / "socrule.json").read_text())
    ids = set()
    for record in records:
        if record.get("error") or record.get("is_incomplete"):
            raise ValueError(f"Record {record.get('id')} is incomplete; inspect it before conversion")
        check_record(record, rules["strategies"])
        if record["id"] in ids:
            raise ValueError("Duplicate record ID")
        ids.add(record["id"])
    with Path(output).open("x", encoding="utf-8") as handle:
        for record in sorted(records, key=lambda r: r["id"]):
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return len(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(f"Converted {convert(args.input, args.output)} records; text and annotations unchanged.")

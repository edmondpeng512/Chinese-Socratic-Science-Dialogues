# SPDX-License-Identifier: Apache-2.0
"""Extract a dialogue record by ID."""
import argparse
from pathlib import Path
from common import read_jsonl, write_new

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--id", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    matches = [r for r in read_jsonl(args.data_dir / "dialogues_zh.jsonl") if r["id"] == args.id]
    if len(matches) != 1:
        parser.error("Expected exactly one matching record")
    write_new(args.output, matches[0])

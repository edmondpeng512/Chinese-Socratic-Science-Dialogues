# SPDX-License-Identifier: Apache-2.0
"""Export validated dialogue reviews to a new CSV file."""
import argparse
import csv
import json
from pathlib import Path
from common import digest

RATINGS = ["naturalness", "coherence", "scaffolding", "grade_fit", "teaching_progression",
           "student_reasoning", "response_alignment"]
LANGUAGE = ["fluency_comprehensibility", "situated_style_naturalness"]
FIELDS = (["id"] + RATINGS + ["stage_" + s for s in "abcde"] + ["functional_total"]
          + [d + "_" + role for d in LANGUAGE for role in ("student", "teacher", "mean")]
          + ["science", "answer", "closure", "question", "persona_artificiality", "persistent_repetition", "task_outcome"])


def flatten(record_id, review):
    """Keep null scores blank and compute aggregates only when all components are present."""
    row = {"id": record_id}
    row.update({key: review["ratings"][key]["score"] for key in RATINGS})
    stages = [review["stage_functions"][s]["score"] for s in "abcde"]
    row.update({"stage_" + s: value for s, value in zip("abcde", stages)})
    row["functional_total"] = sum(stages) if all(x is not None for x in stages) else None
    for dimension in LANGUAGE:
        values = [review["language_dimensions"][dimension][role]["score"] for role in ("student", "teacher")]
        row.update({dimension + "_" + role: value for role, value in zip(("student", "teacher"), values)})
        row[dimension + "_mean"] = sum(values) / 2 if all(x is not None for x in values) else None
    row.update({k: review["core"][k]["verdict"] for k in ("science", "answer", "closure", "question")})
    row["persona_artificiality"] = review["persona_artificiality"]["verdict"]
    turns = set(review["ineffective_repetition_turns"])
    row["persistent_repetition"] = str(len(turns) >= 3 or any(i + 1 in turns for i in turns)).lower()
    row["task_outcome"] = (review.get("task_outcome") or {}).get("kind", "")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True,
                        help="JSON array of {record_file, result_file}, paths relative to this manifest")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pairs = json.loads(args.pairs.read_text(encoding="utf-8"))
    if not isinstance(pairs, list) or not pairs:
        parser.error("Provide a nonempty record/result manifest")
    rows, seen = [], set()
    from prepare_request import prepare
    from extract_result import validate
    for pair in pairs:
        record = json.loads((args.pairs.parent / pair["record_file"]).read_text(encoding="utf-8"))
        result = json.loads((args.pairs.parent / pair["result_file"]).read_text(encoding="utf-8"))
        if (result["task"] != "review" or result["id"] != record["id"]
                or result["record_sha256"] != digest(record) or record["id"] in seen):
            raise ValueError("Review/record mismatch or duplicate ID")
        # Match evidence-reference ranges to the dialogue length.
        schema = prepare("review", record, {"grade_label_zh": "", "question_type": ""})["response_format"]["json_schema"]["schema"]
        validate(result["result"], schema)
        turns = result["result"]["ineffective_repetition_turns"]
        if len(turns) != len(set(turns)) or any(not 1 <= i <= len(record["dialogue"]) for i in turns):
            raise ValueError("Invalid repetition-turn references")
        rows.append(flatten(record["id"], result["result"]))
        seen.add(record["id"])
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["id"]))
    print(f"Exported {len(rows)} reviews to a new CSV. No scores were inferred or regenerated.")


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
"""Build one teacher target per round using the frozen dialogue-level split."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from teacher_prompt import inference_prompt

HERE = Path(__file__).resolve().parent


def build(data_dir, output_dir):
    source = Path(data_dir) / "dialogues_zh.jsonl"
    raw = source.read_bytes()
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    by_id = {row["id"]: row for row in records}
    if len(by_id) != len(records):
        raise ValueError("Duplicate dialogue ID")
    splits = json.loads((HERE / "splits/split_ids.json").read_text())
    ids = [i for values in splits.values() for i in values]
    if len(ids) != len(set(ids)) or set(ids) != by_id.keys():
        raise ValueError("Input IDs must match the frozen, disjoint split")
    with (HERE / "splits/source_groups.csv").open(newline="", encoding="utf-8") as handle:
        groups = {int(row["dialogue_id"]): row for row in csv.DictReader(handle)}
    seen_groups = set()
    for split, split_ids in splits.items():
        group_set = {groups[i]["source_group"] for i in split_ids}
        if group_set & seen_groups or any(groups[i]["split"] != split for i in split_ids):
            raise ValueError("Source-group overlap or incorrect split assignment")
        seen_groups.update(group_set)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    counts = {}
    dataset_info = {}
    for split, split_ids in splits.items():
        n = 0
        with (output_dir / f"{split}.jsonl").open("x", encoding="utf-8") as out:
            for record_id in split_ids:
                record = by_id[record_id]
                for turn_no, turn in enumerate(record["dialogue"], 1):
                    if not all(isinstance(turn.get(k), str) and turn[k].strip()
                               for k in ("student", "teacher", "evaluation", "action")):
                        raise ValueError(f"Missing input/target: {record_id}:{turn_no}")
                    prompt = inference_prompt(record, turn_no)
                    row = {**prompt, "messages": prompt["messages"] + [
                        {"role": "assistant", "content": turn["teacher"]}]}
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n += 1
        counts[split] = {"dialogues": len(split_ids), "teacher_targets": n,
                         "source_groups": len({groups[i]["source_group"] for i in split_ids})}
        dataset_info[f"conditioned_repaired_{split}"] = {
            "file_name": f"{split}.jsonl", "formatting": "sharegpt",
            "columns": {"messages": "messages", "system": "system"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user",
                     "assistant_tag": "assistant", "system_tag": "system"},
        }
    manifest = {"source_sha256": hashlib.sha256(raw).hexdigest(), "counts": counts,
                "cross_split_source_group_overlap": 0,
                "input_fields": ["problem", "history", "current_student",
                                 "advisor_evaluation", "instructional_action"],
                "target": "current teacher reply"}
    for name, value in (("dataset_info.json", dataset_info), ("manifest.json", manifest)):
        (output_dir / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.data_dir, args.output_dir), ensure_ascii=False, indent=2))

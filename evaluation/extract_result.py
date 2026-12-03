# SPDX-License-Identifier: Apache-2.0
"""Validate an API response against its request schema and dialogue record."""
import argparse
import json
from pathlib import Path
from common import check_record, digest, write_new


def validate(value, schema, path="$result"):
    """Validate the schema keywords used by the review and revision protocols."""
    supported = {"type", "properties", "required", "additionalProperties", "items",
                 "enum", "minimum", "maximum", "maxItems"}
    if set(schema) - supported:
        raise ValueError(f"{path}: unsupported schema keywords")
    types = schema.get("type", [])
    types = [types] if isinstance(types, str) else types
    predicates = {"object": lambda x: isinstance(x, dict),
                  "array": lambda x: isinstance(x, list),
                  "string": lambda x: isinstance(x, str),
                  "integer": lambda x: type(x) is int,
                  "number": lambda x: type(x) in (int, float),
                  "null": lambda x: x is None,
                  "boolean": lambda x: type(x) is bool}
    if types and not any(predicates[t](value) for t in types):
        raise ValueError(f"{path}: wrong type")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{path}: value outside permitted enum")
    if type(value) in (int, float):
        if "minimum" in schema and value < schema["minimum"]:
            raise ValueError(f"{path}: below minimum")
        if "maximum" in schema and value > schema["maximum"]:
            raise ValueError(f"{path}: above maximum")
    if isinstance(value, dict):
        if set(schema.get("required", [])) - value.keys():
            raise ValueError(f"{path}: missing required fields")
        properties = schema.get("properties", {})
        if schema.get("additionalProperties") is False and value.keys() - properties.keys():
            raise ValueError(f"{path}: unexpected fields")
        for key, item in value.items():
            if key in properties:
                validate(item, properties[key], f"{path}.{key}")
    if isinstance(value, list):
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise ValueError(f"{path}: too many items")
        for i, item in enumerate(value):
            validate(item, schema["items"], f"{path}[{i}]")


def extract(task, record, request, response):
    rules = json.loads((Path(__file__).resolve().parent.parent / "socrule.json").read_text(encoding="utf-8"))
    check_record(record, rules["strategies"])
    user = json.loads(request["messages"][1]["content"])
    if task == "review":
        expected = [dict(turn_id=i, student=t["student"], teacher=t["teacher"],
                         student_id=f"S{i:02}", teacher_id=f"T{i:02}")
                    for i, t in enumerate(record["dialogue"], 1)]
        if user.get("dialogue") != expected:
            raise ValueError("Request text does not match the supplied record")
    elif task == "repair":
        expected = dict(record, dialogue=[dict(t, turn_id=i, student_id=f"S{i:02}", teacher_id=f"T{i:02}")
                                        for i, t in enumerate(record["dialogue"], 1)])
        if user.get("record") != expected:
            raise ValueError("Repair request does not match the supplied record")
    else:
        raise ValueError("Unknown task")
    if response.get("error") or len(response.get("choices", [])) != 1:
        raise ValueError("Expected one successful completion")
    choice = response["choices"][0]
    message = choice.get("message", {})
    if choice.get("finish_reason") != "stop" or message.get("refusal"):
        raise ValueError("Incomplete, refused or non-text completion; do not silently repair or retry")
    content = message.get("content")
    if not isinstance(content, str):
        raise ValueError("Missing textual JSON content")
    result = json.loads(content, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    schema = request["response_format"]["json_schema"]["schema"]
    expected_keys = {"core", "ratings", "stage_functions"} if task == "review" else {"decision", "patches", "remove_turns"}
    if not expected_keys <= schema.get("properties", {}).keys():
        raise ValueError("Request schema does not match task")
    validate(result, schema)
    if task == "review":
        turns = result["ineffective_repetition_turns"]
        if len(turns) != len(set(turns)) or any(not 1 <= i <= len(record["dialogue"]) for i in turns):
            raise ValueError("Invalid repetition-turn references")
    return {"task": task, "id": record["id"], "record_sha256": digest(record),
            "request_sha256": digest(request), "response_sha256": digest(response), "result": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["review", "repair"], required=True)
    for name in ("record", "request", "response", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    read = lambda p: json.loads(p.read_text(encoding="utf-8"))
    write_new(args.output, extract(args.task, read(args.record), read(args.request), read(args.response)))
    print("Validated and saved a record-bound result. No API call.")

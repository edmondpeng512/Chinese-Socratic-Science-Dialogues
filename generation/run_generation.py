# SPDX-License-Identifier: Apache-2.0
"""Configure and run three-role dialogue generation."""
import argparse
import asyncio
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
ROLES = ("consultant", "teacher", "student")


async def generate(config, seeds, output_dir, concurrency):
    # Load the SDK only when generation is requested.
    from generator_core import SocraticTeachingSystem
    kwargs = {"max_teaching_rounds": config["max_teaching_rounds"]}
    for role in ROLES:
        settings = config[role]
        kwargs.update({
            role + "_api_key": os.environ[settings["api_key_env"]],
            role + "_base_url": settings["base_url"],
            role + "_model_name": settings["model"],
            role + "_temperature": settings["temperature"],
        })
    output_dir.mkdir(parents=True, exist_ok=False)
    original_cwd = Path.cwd()
    system = None
    try:
        os.chdir(output_dir)  # Resolve relative output paths within the run directory.
        (output_dir / "config_used.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (output_dir / "selected_ids.json").write_text(
            json.dumps([s["id"] for s in seeds]) + "\n", encoding="utf-8")
        system = SocraticTeachingSystem(**kwargs)
        await system.generate_dataset_async(seeds, output_file="generated.json", concurrency=concurrency)
    finally:
        if system is not None:
            await asyncio.gather(*(getattr(system, r + "_client").close() for r in ROLES))
        os.chdir(original_cwd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, default=HERE / "source_questions.jsonl")
    parser.add_argument("--ids", required=True, help="Comma-separated source IDs; no implicit full run")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--allow-paid", action="store_true")
    parser.add_argument("--confirm-provider", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    ids = [int(i.strip()) for i in args.ids.split(",")]
    if not ids or len(ids) != len(set(ids)) or args.concurrency < 1:
        parser.error("Choose unique source IDs and positive concurrency")
    seeds_by_id = {}
    for line in args.inputs.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            if item["id"] in seeds_by_id:
                parser.error("Duplicate source ID in input")
            seeds_by_id[item["id"]] = item
    if set(ids) - seeds_by_id.keys():
        parser.error("Some selected IDs are missing")
    if type(config.get("max_teaching_rounds")) is not int or config["max_teaching_rounds"] < 1:
        parser.error("Invalid max_teaching_rounds")
    for role in ROLES:
        item = config[role]
        if not item["model"] or not isinstance(item["temperature"], (int, float)):
            parser.error("Invalid role model/temperature")
    output_dir = args.output_dir.resolve()
    plan = {
        "mode": "execute" if args.allow_paid and args.confirm_provider else "dry_run",
        "ids": ids, "dialogues": len(ids), "concurrency": args.concurrency,
        "max_teaching_rounds": config["max_teaching_rounds"],
        "roles": {r: {k: config[r][k] for k in ("model", "temperature")} for r in ROLES},
        "output_directory": str(output_dir), "automatic_retries": 0,
    }
    if plan["mode"] == "dry_run":
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        print("Dry plan only: no credential read, network request or output directory created.")
        return
    for role in ROLES:
        item = config[role]
        url = urlsplit(item["base_url"])
        if url.scheme != "https" or not url.hostname or url.username or url.password or url.query:
            parser.error("Set an explicit HTTPS base_url without embedded credentials")
        if "yunwu" in url.hostname.lower() or "云雾" in url.hostname:
            parser.error("This provider is prohibited for this project")
        if not os.environ.get(item["api_key_env"]):
            parser.error("A configured credential environment variable is missing")
    if output_dir.exists():
        parser.error("Output directory already exists; refusing duplicate execution or overwrite")
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    asyncio.run(generate(config, [seeds_by_id[i] for i in ids], output_dir, args.concurrency))


if __name__ == "__main__":
    main()

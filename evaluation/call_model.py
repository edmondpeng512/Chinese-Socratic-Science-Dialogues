# SPDX-License-Identifier: Apache-2.0
"""Send a prepared review or revision request to the configured API."""
import argparse
import copy
import json
import os
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from common import digest, write_new


def transport_request(request, config):
    """Adapt API parameters while retaining the original schema for validation."""
    body = copy.deepcopy(request)
    body["model"] = config["model"]
    for key in config.get("remove_parameters", []):
        if key in {"messages", "model"}:
            raise ValueError("Cannot remove messages or model")
        body.pop(key, None)
    if config.get("schema_mode", "json_schema") == "prompt":
        schema = request["response_format"]["json_schema"]["schema"]
        body.pop("response_format", None)
        body["messages"][0]["content"] += (
            "\n\nReturn only a JSON object conforming to this schema, without Markdown:\n"
            + json.dumps(schema, ensure_ascii=False)
        )
    elif config.get("schema_mode", "json_schema") != "json_schema":
        raise ValueError("schema_mode must be json_schema or prompt")
    extra = config.get("parameters", {})
    if {"messages", "model", "response_format"} & extra.keys():
        raise ValueError("Reserved API parameters cannot be replaced")
    body.update(extra)
    return body


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-paid", action="store_true")
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding="utf-8"))
    config = json.loads(args.config.read_text(encoding="utf-8"))
    body = transport_request(request, config)
    url = urlsplit(config["endpoint"])
    if (url.scheme != "https" or not url.hostname or url.username or url.password
            or url.query or url.fragment):
        parser.error("Use an HTTPS endpoint without embedded credentials")
    if "yunwu" in url.hostname.lower() or "云雾" in url.hostname:
        parser.error("This provider is prohibited for this project")
    if not args.allow_paid:
        print(json.dumps({"mode": "dry_run", "model": body["model"],
                          "endpoint": config["endpoint"], "automatic_retries": 0}))
        return
    key = os.environ.get(config["api_key_env"])
    if not key:
        parser.error("The configured API key environment variable is missing")
    sidecar = lambda suffix: Path(str(args.output) + suffix)
    paths = [args.output, sidecar(".request.json"), sidecar(".started.json"), sidecar(".failure.json")]
    if any(p.exists() for p in paths):
        parser.error("This output has already been used; choose a new output for a separate request")
    write_new(sidecar(".started.json"), {
        "status": "started", "prepared_request_sha256": digest(request),
        "transport_request_sha256": digest(body), "automatic_retries": 0,
    })
    write_new(sidecar(".request.json"), body)
    http_request = urllib.request.Request(
        config["endpoint"], data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key}, method="POST",
    )
    try:
        with urllib.request.urlopen(http_request, timeout=config.get("timeout_seconds", 600)) as response:
            result = json.loads(response.read().decode("utf-8"))
    except Exception as error:
        write_new(sidecar(".failure.json"), {"error_type": type(error).__name__,
                  "status": "failed_or_unknown", "automatic_retries": 0})
        raise SystemExit("Request failed; the failure record was saved. No retry was sent.")
    write_new(args.output, result)
    print("Saved one API response and its request.")


if __name__ == "__main__":
    main()

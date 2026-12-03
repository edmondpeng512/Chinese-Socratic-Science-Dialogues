# SPDX-License-Identifier: Apache-2.0
"""JSON record I/O, checksums and structural validation."""
import json,hashlib
from pathlib import Path
def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:return [json.loads(l) for l in f if l.strip()]
def digest(record):
    return hashlib.sha256(json.dumps(record,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def write_new(path,obj):
    with Path(path).open("x",encoding="utf-8") as f:json.dump(obj,f,ensure_ascii=False,indent=2);f.write("\n")
def check_record(row,codes):
    assert set(row)=={"id","personality","dialogue"}
    assert type(row["id"]) is int and row["id"]>0
    assert set(row["personality"])==set("OCEAN")
    assert all(type(v)is int and v in(1,2) for v in row["personality"].values())
    assert isinstance(row["dialogue"],list) and row["dialogue"]
    for t in row["dialogue"]:
        assert set(t)=={"student","evaluation","state","action","teacher"}
        assert all(isinstance(v,str) and v.strip() for v in t.values())
        assert t["state"] in codes

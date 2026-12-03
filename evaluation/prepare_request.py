# SPDX-License-Identifier: Apache-2.0
"""Build a review or revision request from a dialogue record."""
import argparse,copy,csv,json,re
from pathlib import Path
from common import read_jsonl,write_new,check_record
HERE=Path(__file__).resolve().parent
def resize_schema(schema,n,path=()):
    if isinstance(schema,dict):
        vals=schema.get("enum")
        if vals and all(isinstance(v,str) and(v==""or re.fullmatch(r"[ST]\d+",v)) for v in vals):
            empty=""in vals;nonempty=[v for v in vals if v]
            kinds=sorted({v[0]for v in nonempty})
            start={r:min(int(v[1:])for v in nonempty if v[0]==r)for r in kinds}
            schema["enum"]=([""]if empty else [])+[f"{r}{i:02}"for r in kinds for i in range(start[r],n+1)]
        if vals and all(type(v)is int for v in vals):
            if "remove_turns"in path:schema["enum"]=list(range(2,n))
            elif "turn_id"in path:schema["enum"]=list(range(1,n+1))
        for k,v in schema.items():resize_schema(v,n,path+(k,))
    elif isinstance(schema,list):
        for x in schema:resize_schema(x,n,path)
def prepare(task,row,meta,context=None):
    rules=json.loads((HERE.parent/"socrule.json").read_text());check_record(row,rules["strategies"])
    body=json.loads((HERE.parent/f"protocols/{task}_dialogue_focus_v1.json").read_text())
    system=body.pop("system_prompt");n=len(row["dialogue"])
    resize_schema(body["response_format"]["json_schema"]["schema"],n)
    turns=[dict(turn_id=i,student=t["student"],teacher=t["teacher"],student_id=f"S{i:02}",teacher_id=f"T{i:02}")for i,t in enumerate(row["dialogue"],1)]
    source={"question":row["dialogue"][0]["student"],"grade":meta["grade_label_zh"],"mission":meta["question_type"],"answer_status":"not_supplied_not_gold"}
    if task=="review":
        user={"dialogue":turns,"grade":meta["grade_label_zh"],"source_reference":source,"fact_notes":[],"input_protocol_version":"dialogue-focus-v1-20261102"}
    else:
        annotated=copy.deepcopy(row)
        annotated["dialogue"]=[dict(t,turn_id=i,student_id=f"S{i:02}",teacher_id=f"T{i:02}")for i,t in enumerate(row["dialogue"],1)]
        user={"record":annotated,"source_reference":source,"socrule":rules,"original_turn_count":n,"max_removed_turns":4,
              "annotation_path":[{"turn_id":i,"code":t["state"]}for i,t in enumerate(row["dialogue"],1)],
              "fact_notes":[],"issue_hints":{},"lexical_hints":{},"structural_flags":[],"residue_flags":[],
              "prepared_question_recovery":None,"repair_targets":{},"input_protocol_version":"dialogue-focus-v1-20261102"}
    if context:
        allowed={"fact_notes","source_reference"}|({"repair_targets","structural_flags","residue_flags"}if task=="repair"else set())
        assert set(context)<=allowed,"Unsupported contextual fields"
        user.update(context)
    body["messages"]=[{"role":"system","content":system},{"role":"user","content":json.dumps(user,ensure_ascii=False,sort_keys=True)}]
    return body
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--task",choices=["review","repair"],required=True)
    selector=p.add_mutually_exclusive_group(required=True);selector.add_argument("--id",type=int);selector.add_argument("--record",type=Path)
    p.add_argument("--data-dir",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--context",type=Path)
    a=p.parse_args()
    if a.record:row=json.loads(a.record.read_text(encoding="utf-8"))
    else:
        matches=[r for r in read_jsonl(a.data_dir/"dialogues_zh.jsonl") if r["id"]==a.id]
        if len(matches)!=1:p.error("Expected exactly one record")
        row=matches[0]
    with(a.data_dir/"dialogue_metadata.csv").open(encoding="utf-8",newline="")as f:ms={int(r["id"]):r for r in csv.DictReader(f)}
    write_new(a.output,prepare(a.task,row,ms[row["id"]],json.loads(a.context.read_text())if a.context else None))
    print("Prepared one request offline; no API call.")

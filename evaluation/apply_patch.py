# SPDX-License-Identifier: Apache-2.0
"""Apply field edits and turn removals to a dialogue record."""
import argparse,copy,json
from pathlib import Path
from common import write_new,check_record,digest
FIELDS={"student","teacher","evaluation","state","action"}
def apply(row,patch,codes):
    check_record(row,codes);n=len(row["dialogue"]);decision=patch["decision"]
    assert decision in("keep","edit","quarantine")
    edits=patch.get("patches",[]);remove=patch.get("remove_turns",[])
    assert isinstance(edits,list)and isinstance(remove,list)
    if decision!="edit":
        assert not edits and not remove
        return copy.deepcopy(row),{"decision":decision,"applied":False,"requires_quality_review":decision=="quarantine"}
    assert edits or remove
    assert not patch.get("unresolved"),"Unresolved defects; retain for separate review"
    assert len(remove)<=4 and len(remove)==len(set(remove))
    assert all(type(i)is int and 1<i<n for i in remove)
    out=copy.deepcopy(row);seen=set()
    for edit in edits:
        i=edit["turn_id"];k=edit["field"];value=edit["replacement"]
        assert type(i)is int and 1<=i<=n and i not in remove
        assert k in FIELDS and(i,k)not in seen;seen.add((i,k))
        assert not(i==1 and k=="student"),"Initial question is immutable"
        assert isinstance(value,str)and value.strip()
        assert value!=row["dialogue"][i-1][k],"Unchanged field"
        assert isinstance(edit.get("reason"),str)and edit["reason"].strip()
        if k=="state":assert value in codes
        out["dialogue"][i-1][k]=value
    out["dialogue"]=[t for i,t in enumerate(out["dialogue"],1)if i not in remove]
    assert out["id"]==row["id"]and out["personality"]==row["personality"]
    check_record(out,codes)
    return out,{"decision":"edit","applied":True,"modified_fields":len(edits),"removed_turns":remove,"requires_quality_review":True}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--record",type=Path,required=True);p.add_argument("--patch",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();rules=json.loads((Path(__file__).resolve().parent.parent / "socrule.json").read_text())
    row=json.loads(a.record.read_text());patch=json.loads(a.patch.read_text())
    if "result" in patch:
        if patch.get("task")!="repair" or patch.get("id")!=row["id"] or patch.get("record_sha256")!=digest(row):
            raise ValueError("Patch is bound to a different record or task")
        patch=patch["result"]
    result,audit=apply(row,patch,rules["strategies"])
    write_new(a.output,result);print(json.dumps(audit,ensure_ascii=False))

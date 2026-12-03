# SPDX-License-Identifier: Apache-2.0
"""Validate released dialogues, metadata and quality scores."""
import argparse, collections, csv, hashlib, json
from pathlib import Path
from common import read_jsonl, digest, check_record, write_new
HERE = Path(__file__).resolve().parent

def validate(root, checksums=True):
    root = Path(root).resolve()
    def csvrows(p):
        with p.open(encoding='utf-8', newline='') as f:
            return list(csv.DictReader(f))
    schema = json.loads((HERE.parent/'support/dialogue.schema.json').read_text())
    codes = schema['properties']['dialogue']['items']['properties']['state']['enum']
    assert len(codes) == 34
    rows = read_jsonl(root/'dialogues_zh.jsonl')
    scores = csvrows(root/'quality_scores.csv')
    context = csvrows(root/'dialogue_metadata.csv')
    provenance = csvrows(HERE.parent/'support/assessment_metadata.csv')
    assert len(rows) == len(scores) == len(context) == len(provenance) == 6803
    ids = {r['id'] for r in rows}
    assert ids == set(range(1,6804))
    assert all({int(r['id']) for r in table} == ids for table in (scores,context,provenance))
    source = {int(r['id']):r for r in provenance}
    for row in rows:
        check_record(row,codes)
        assert digest(row) == source[row['id']]['record_sha256']
    rounds = sum(len(r['dialogue']) for r in rows)
    assert rounds == 54745
    numeric = ['naturalness','coherence','scaffolding','grade_fit','teaching_progression','student_reasoning','response_alignment']
    language = ['fluency_comprehensibility','situated_style_naturalness']
    judgments = {'pass','minor','major','uncertain'}
    outcomes = {'','direct_answer','conditional_answer','multiple_answers','defective_question_explained','incomplete'}
    for q in scores:
        for k in numeric:
            v = float(q[k]); assert v.is_integer() and 1 <= v <= 5
        for stage in 'abcde':
            v = float(q['stage_'+stage]); assert v.is_integer() and 0 <= v <= 2
        assert float(q['functional_total']) == sum(float(q['stage_'+stage]) for stage in 'abcde')
        for dim in language:
            for role in ('student','teacher'):
                v = float(q[dim+'_'+role]); assert v.is_integer() and 1 <= v <= 5
            assert float(q[dim+'_mean']) == (float(q[dim+'_student'])+float(q[dim+'_teacher']))/2
        for k in ('science','answer','closure','question','persona_artificiality'):
            assert q[k] in judgments
        assert q['persistent_repetition'] in ('true','false')
        assert q['task_outcome'] in outcomes
    for m in context:
        assert 1 <= int(m['grade']) <= 6 and m['semester'] in ('first','second')
        assert m['question_type'] in ('选择题','判断题')
        assert m['primary_domain'] in ('生命科学','物质科学','地球与宇宙科学','技术与工程')
    assert dict(collections.Counter(r['primary_domain'] for r in context)) == {'生命科学':2209,'物质科学':2299,'地球与宇宙科学':1213,'技术与工程':1082}
    assert dict(collections.Counter(r['review_group'] for r in provenance)) == {'legacy':6219,'dialogue_focus':584}
    assert dict(collections.Counter(r['grade_fit_group'] for r in provenance)) == {'legacy':5237,'dialogue_focus':546,'grade_fit_supplement':1020}
    assert sum(q['task_outcome']=='' for q in scores) == 6219
    major = sum(any(q[k]=='major' for k in ('science','answer','closure')) for q in scores)
    assert major == 8  # Expected count in the released quality scores.
    verified = 0
    if checksums:
        manifest = json.loads((HERE.parent/'support/FILE_CHECKSUMS.json').read_text())
        for section,base in [('data_files',root)]:
            for name,expected in manifest[section].items():
                path = (base/name).resolve()
                assert path.is_relative_to(base) and path.is_file()
                assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, name
                verified += 1
    return {'passed':True,'dialogues':len(rows),'rounds':rounds,'scores_joined':len(scores),
            'record_hashes_matched':len(rows),'records_with_major_core_judgments':major,
            'files_checksum_verified':verified,'requires_detailed_judgment_archive':False,
            'new_api_calls':0,'human_audit_performed':False}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--skip-checksums',action='store_true')
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    result = validate(args.data_dir,not args.skip_checksums)
    if args.output: write_new(args.output,result)
    print(json.dumps(result,ensure_ascii=False))

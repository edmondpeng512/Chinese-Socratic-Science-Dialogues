# Quality review and revision

The workflow prepares a request from a dialogue, calls the selected model, validates the returned JSON, and exports scores. Repair uses a separate request and writes a revised record to a new file.

## Review one dialogue

Copy `configs/json_schema.example.json` to `configs/model.local.json` and fill in `endpoint` and `model`. Use `configs/prompt_schema.example.json` when the output schema must be included in the prompt. Set the credential in the `MODEL_API_KEY` environment variable. The configuration fields `parameters` and optional `remove_parameters` adapt the request to the selected model.

```bash
mkdir -p work/review
python evaluation/extract_record.py --data-dir data --id 1   --output work/review/record.json
python evaluation/prepare_request.py --task review --data-dir data --id 1   --output work/review/request.json
python evaluation/call_model.py --request work/review/request.json   --config evaluation/configs/model.local.json   --output work/review/response.json
```

The last command previews the configuration. Add `--allow-paid` to send one request. The request and response are saved together; no automatic retries are made.

After receiving a response:

```bash
python evaluation/extract_result.py --task review   --record work/review/record.json --request work/review/request.json   --response work/review/response.json --output work/review/result.json
```

Use the original prepared `request.json` for validation. The extractor checks the schema, score ranges, evidence references and correspondence with the assessed text.

## Local revision and reassessment

Prepare a request with `--task repair`, send it with the same caller, and extract its result with `--task repair`. Then apply the proposed edits:

```bash
python evaluation/apply_patch.py --record work/review/record.json   --patch work/review/repair_result.json --output work/review/revised.json
python evaluation/prepare_request.py --task review --data-dir data   --record work/review/revised.json --output work/review/revised_request.json
```

The revision preserves the record ID, personality conditions and initial student question. Reassessment uses the revised text. Optional `--context` supplies a JSON file with `fact_notes` or `source_reference`; repair also accepts `repair_targets`, `structural_flags` and `residue_flags`.

## Export scores

Create `work/review/pairs.json`:

```json
[{"record_file": "record.json", "result_file": "result.json"}]
```

Paths are relative to the pairs file. Export with:

```bash
python evaluation/export_scores.py --pairs work/review/pairs.json   --output work/review/quality_scores.csv
```

The CSV follows the released score-column layout. Raw responses and extracted evidence remain in their request directories.

## Protocol and release files

`protocols/review_dialogue_focus_v1.json` and `repair_dialogue_focus_v1.json` contain the executable prompts and output schemas. The accompanying contract texts document the language, stage-function and supplementary age-appropriateness criteria used during assessment. `support/assessment_metadata.csv` links released records to the assessment groups and assessed-text checksums.

Validate the deposited dataset with:

```bash
python evaluation/validate_release.py --data-dir data
```

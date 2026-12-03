# Dialogue generation

`run_generation.py` runs the three-role generator. The advisor selects a teaching state, SocRule maps it to an action, the teacher responds, and the student continues under its OCEAN conditions. `generator_core.py` retains the available batch implementation; this repository provides a representative generation template and configurable entry point.

`source_questions.jsonl` contains the 6,803 source records with `id`, `question`, `options`, `hint`, `knowledgePoint` and `problemSolvingApproach`. The generator uses the last three fields as reference material for the advisor and teacher. The role prompts are in `prompts/`; the executable core contains the corresponding prompt constants.

## Run

Copy `config.example.json` to `config.local.json` and fill in the endpoint and model for each role. The example provides separate configuration fields for the advisor, teacher and student.

Set `GENERATION_CONSULTANT_API_KEY`, `GENERATION_TEACHER_API_KEY` and `GENERATION_STUDENT_API_KEY` in your environment. First inspect the execution plan:

```bash
python generation/run_generation.py   --config generation/config.local.json --ids 1   --output-dir work/generated
```

To execute the selected generation task, add `--allow-paid --confirm-provider`. Requests are not automatically retried. Use a new output directory for each run.

The output directory contains `generated.json`, the selected IDs and the configuration used. Failed or incomplete dialogues retain their error fields for inspection. Generation is followed by the review and revision workflow described in [evaluation](../evaluation/README.md).

Convert a completed JSON array to the record format used by the review tools:

```bash
python evaluation/format_records.py --input work/generated/generated.json --output work/generated/dialogues_zh.jsonl
```

The converter checks record fields and strategy codes, preserves the texts and annotations, and reports incomplete records rather than dropping them.

`generate_personality()` in this template samples each OCEAN dimension at level 1 or 2. The released dataset's actual conditions are stored in each dialogue's `personality` field.

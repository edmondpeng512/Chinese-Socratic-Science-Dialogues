# Chinese Socratic Dialogues for Primary School Science

Code accompanying **A Chinese Socratic dialogue dataset with turn-level pedagogical annotations for primary school science**.

The dataset contains 6,803 Chinese tutoring dialogues and 54,745 paired student–teacher rounds. A student, a teacher and an advisor generate dialogues under five-stage SocRule guidance, with OCEAN student conditions and turn-level `evaluation`, `state` and `action` annotations.

**Authors:** Chengzhe Peng, Xian Peng, Zhi Liu, Junlong Cheng, Dong Li, Zongkai Yang, Sannyuya Liu.

**Dataset:** Zenodo — `[DATASET DOI TO BE ADDED]`  
**Paper:** `[ARTICLE DOI TO BE ADDED]`

## Repository contents

| Path | Contents |
| --- | --- |
| `generation/` | Three-role generator, role prompts, source questions and configuration example. |
| `evaluation/` | Dialogue review, response validation, local revision and score export. |
| `protocols/` | Review/repair schemas and scoring criteria used in the quality workflow. |
| `examples/` | Conditional teacher SFT input builder, training configuration and inference example. |
| `support/` | Record schema, assessment metadata and checksums for validating the released files. |
| `socrule.json` | Five stages and 34 teaching strategies. |

Download `dialogues_zh.jsonl`, `dialogue_metadata.csv` and `quality_scores.csv` from Zenodo into a local `data/` directory. The complete dialogue corpus is hosted on Zenodo. For the reuse example, obtain the Qwen3-8B base model and train an adapter using the supplied configuration.

## Setup and quick start

Use Python 3.11 or 3.12. Run commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python evaluation/validate_release.py --data-dir data
```

Review and training-input preparation use the Python standard library. The OpenAI-compatible SDK is used by the dialogue generator; GPU training has its own environment requirements.

- [Generate dialogues](generation/README.md)
- [Review, revise and export scores](evaluation/README.md)
- [Prepare SFT inputs and generate teacher replies](examples/README.md)

Configure the selected model using the examples in each module. Credentials are read from environment variables.

## License and sources

The code is released under the [Apache License 2.0](LICENSE). The released dataset is licensed under **CC BY 4.0**; its data citation and source attribution are provided with the Zenodo deposit. Source-question material and reference texts retain their respective attribution and licensing terms.

SocRule follows [KELE](https://doi.org/10.18653/v1/2025.findings-emnlp.888). The science-question resources are described in [CSQ](https://doi.org/10.1038/s41597-026-06618-4) and its [data deposit](https://doi.org/10.57760/sciencedb.22816).

When reusing the dataset, please cite its Zenodo record and the accompanying article once their DOIs are available.

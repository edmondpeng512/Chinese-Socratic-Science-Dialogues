# Conditional teacher-response reuse

The task generates the next teacher reply from the source problem, preceding dialogue, current student response and advisor guidance. Training and inference share `teacher_prompt.py`.

## Inputs and split

Each training example contains one user message with `problem`, `history`, `current_student`, `advisor_evaluation` and `instructional_action`, followed by the current teacher reply as the assistant target. These inputs come from `dialogues_zh.jsonl`. History contains only preceding rounds; the current teacher reply is the supervised target. Source solutions and knowledge-point files are not used by this example.

`evaluation` and `action` are supplied teaching guidance. In an interactive deployment, the advisor produces this guidance before teacher generation.

The frozen split contains 5,441 training, 680 validation and 682 test dialogues. `splits/source_groups.csv` records the original source-group assignments; groups are disjoint across splits. Build the training view:

```bash
python examples/prepare_sft.py --data-dir data --output-dir work/conditioned_data
```

This creates `train.jsonl`, `validation.jsonl`, `test.jsonl`, `dataset_info.json` and a manifest with the input checksum and actual counts. Use a new output directory for each build.

The paper's recorded run used the 2026-11-10 training text snapshot (SHA-256 `c333d881268abc0d7cc8d6cccc9b915cd5ceaa27dd205677c019c51d9bebe23c`). This builder uses the supplied dataset text with the same dialogue split and input format; the Zenodo release includes subsequent text revisions.

## Training configuration

Use Python 3.11. The recorded training environment used PyTorch 2.6.0+cu118 and LLaMA-Factory 0.9.5, commit `7af909522a951e3ad9f022ea6f88b6755257eaa5`. Install a CUDA-compatible PyTorch build and LLaMA-Factory in a separate environment, using the dependency versions in `requirements.txt`.

For the recorded CUDA 11.8 environment:

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r examples/requirements.txt
```

`configs/qwen3_8b_lora.yaml` retains the recorded training settings, with portable paths:

| Setting | Value |
| --- | --- |
| Base model | Qwen3-8B; revision `b968826d9c46dd6066d109eabc6255188de91218` |
| Adapter | LoRA, all linear targets; rank 32, alpha 64, dropout 0.05 |
| Learning rate / schedule | 5e-5 / cosine; warmup ratio 0.03 |
| Batch / accumulation | 2 per device / 16 steps; effective batch 32 on one GPU |
| Sequence length / epochs | 4,096 tokens / 3 |
| Precision / loss | BF16; loss on the teacher target only |
| Chat template | Qwen3, thinking disabled |

```bash
llamafactory-cli train examples/configs/qwen3_8b_lora.yaml
```

Set `model_name_or_path` to a local model directory if the weights are already downloaded. Choose the adapter checkpoint explicitly when running inference.

## Inference

Prepare an input without loading model weights:

```bash
python examples/generate_teacher.py --data-dir data --id 1 --turn 2   --output work/teacher_input.json
```

For GPU generation, add `--generate --model /path/to/Qwen3-8B`. Add `--adapter /path/to/checkpoint` for the fine-tuned model or `--one-shot` for the fixed training-set demonstration in `fixed_1shot.json`. The inference code uses the same LLaMA-Factory Qwen3 template, greedy decoding and a maximum of 512 new tokens.

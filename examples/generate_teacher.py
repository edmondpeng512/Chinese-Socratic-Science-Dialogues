# SPDX-License-Identifier: Apache-2.0
"""Prepare or generate a teacher reply with the same conditioned input as SFT."""
import argparse
import json
from pathlib import Path

from teacher_prompt import inference_prompt

HERE = Path(__file__).resolve().parent


def prepare(record, turn_no, one_shot=False):
    if not 1 <= turn_no <= len(record["dialogue"]):
        raise ValueError("Turn number is outside the dialogue")
    prompt = inference_prompt(record, turn_no)
    if one_shot:
        demo = json.loads((HERE / "fixed_1shot.json").read_text(encoding="utf-8"))
        prompt["messages"] = demo["messages"] + prompt["messages"]
    return prompt


def generate(prompt, model_path, adapter_path=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    from llamafactory.hparams import DataArguments
    from llamafactory.data.template import get_template_and_fix_tokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    template = get_template_and_fix_tokenizer(tokenizer, DataArguments(
        template="qwen3", enable_thinking=False, preserve_thinking=False))
    messages = prompt["messages"] + [{"role": "assistant", "content": ""}]
    token_ids, _ = template.encode_oneturn(tokenizer, messages, prompt["system"], "")
    if not torch.cuda.is_available():
        raise RuntimeError("This BF16 inference example requires a CUDA GPU")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False, torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"}, attn_implementation="sdpa")
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path, local_files_only=True)
    model.eval()
    inputs = torch.tensor([token_ids], device=model.device)
    config = GenerationConfig(
        do_sample=False, num_beams=1, max_new_tokens=512, repetition_penalty=1.0,
        eos_token_id=template.get_stop_token_ids(tokenizer), pad_token_id=tokenizer.pad_token_id,
    )
    with torch.inference_mode():
        output = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                generation_config=config, use_model_defaults=False)
    tokens = output[0, len(token_ids):].tolist()
    return {"teacher": tokenizer.decode(tokens, skip_special_tokens=True).strip(),
            "input_tokens": len(token_ids), "output_tokens": len(tokens),
            "generation": config.to_diff_dict()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--id", type=int, required=True)
    parser.add_argument("--turn", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--one-shot", action="store_true")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    if args.generate and (not args.model or not args.model.is_dir()):
        parser.error("Provide a local model directory for generation")
    if args.adapter and not args.adapter.is_dir():
        parser.error("Adapter directory does not exist")
    matches = []
    with (args.data_dir / "dialogues_zh.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                if record["id"] == args.id:
                    matches.append(record)
    if len(matches) != 1:
        parser.error("Expected exactly one matching dialogue")
    prompt = prepare(matches[0], args.turn, args.one_shot)
    result = {"dialogue_id": args.id, "turn": args.turn, "prompt": prompt,
              "mode": "generation" if args.generate else "prepared_input"}
    if args.generate:
        result.update(generate(prompt, args.model, args.adapter))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("Saved " + result["mode"])


if __name__ == "__main__":
    main()

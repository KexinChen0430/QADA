#!/usr/bin/env python3
"""Generate RTLLM-v2.0 candidates with a Llama-3 model/LoRA adapter.

The output layout intentionally matches the earlier REPAO experiments:

  <output_dir>/
    command.txt
    RTLLM_v2.0/
      adder_8bit/
        prompt.txt
        adder_8bit_0.v
        ...
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


DESIGN_NAMES = [
    "adder_8bit", "adder_16bit", "adder_32bit", "adder_pipe_64bit", "adder_bcd",
    "sub_64bit", "multi_8bit", "multi_16bit", "multi_booth_8bit", "multi_pipe_4bit",
    "multi_pipe_8bit", "div_16bit", "radix2_div", "comparator_3bit", "comparator_4bit",
    "accu", "fixed_point_adder", "fixed_point_substractor", "float_multi", "asyn_fifo",
    "LIFObuffer", "right_shifter", "LFSR", "barrel_shifter", "fsm", "sequence_detector",
    "counter_12", "JC_counter", "ring_counter", "up_down_counter", "signal_generator",
    "square_wave", "clkgenerator", "instr_reg", "ROM", "RAM", "alu", "pe", "freq_div",
    "freq_divbyeven", "freq_divbyodd", "freq_divbyfrac", "calendar", "traffic_light",
    "width_8to16", "synchronizer", "edge_detect", "pulse_detect", "parallel2serial",
    "serial2parallel",
]


def read_description(design_dir: Path) -> str:
    path = design_dir / "design_description.txt"
    if not path.exists():
        raise FileNotFoundError(f"missing RTLLM description: {path}")
    return path.read_text(encoding="utf-8", errors="ignore").strip()


def discover_design_dirs(rtllm_root: Path) -> dict[str, Path]:
    found = {}
    for desc in rtllm_root.rglob("design_description.txt"):
        found[desc.parent.name] = desc.parent
    missing = [name for name in DESIGN_NAMES if name not in found]
    if missing:
        raise FileNotFoundError(
            "Missing RTLLM design directories for: " + ", ".join(missing)
        )
    return found


def build_user_prompt(description: str) -> str:
    return (
        "Please act as a professional verilog designer.\n\n"
        f"{description}\n\n"
        "Give me the complete code."
    )


def llama3_prompt_text(tokenizer, user_prompt: str) -> str:
    messages = [{"role": "user", "content": user_prompt}]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def extract_verilog(text: str) -> str:
    text = text.replace("\r\n", "\n")

    fenced = re.search(r"```(?:systemverilog|verilog)?\s*(.*?)```", text, re.I | re.S)
    if fenced:
        text = fenced.group(1)

    module_start = text.find("module")
    if module_start >= 0:
        text = text[module_start:]

    last_endmodule = text.rfind("endmodule")
    if last_endmodule >= 0:
        text = text[: last_endmodule + len("endmodule")]

    return text.strip() + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rtllm-root", required=True, help="Path to a local RTLLM-v2.0 benchmark copy.")
    parser.add_argument("--base-model", required=True, help="Base Llama-3-8B-Instruct model path.")
    parser.add_argument("--lora-adapter", default=None, help="Optional LoRA adapter path.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-name", default="Llama3_lora_sft_cpursv_current")
    parser.add_argument("--benchmark", default="RTLLM_v2.0")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--prompt-type", default="1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--bf16", action="store_true", default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    rtllm_root = Path(args.rtllm_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    bench_dir = output_dir / args.benchmark
    bench_dir.mkdir(parents=True, exist_ok=True)
    design_dirs = discover_design_dirs(rtllm_root)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if args.bf16 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    if args.lora_adapter:
        model = PeftModel.from_pretrained(model, args.lora_adapter)
    model.eval()

    command = {
        "benchmark": [args.benchmark],
        "gpt": False,
        "max_new_tokens": args.max_new_tokens,
        "model": args.lora_adapter or args.base_model,
        "n": args.n,
        "no_evaluation": False,
        "no_generation": False,
        "overwrite": args.overwrite,
        "prompt_type": args.prompt_type,
        "temperature": args.temperature,
        "tmp_output_file": "./tmp_output/test_llama3_count_matched.vvp",
        "translated": False,
        "base_model": args.base_model,
        "seed": args.seed,
        "top_p": args.top_p,
    }
    (output_dir / "command.txt").write_text(repr(command), encoding="utf-8")

    for design_name in DESIGN_NAMES:
        design_dir = design_dirs[design_name]

        out_design_dir = bench_dir / design_name
        out_design_dir.mkdir(parents=True, exist_ok=True)
        description = read_description(design_dir)
        user_prompt = build_user_prompt(description)
        prompt_text = llama3_prompt_text(tokenizer, user_prompt)
        (out_design_dir / "prompt.txt").write_text(prompt_text, encoding="utf-8")

        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        input_len = inputs["input_ids"].shape[-1]

        for idx in range(args.n):
            out_file = out_design_dir / f"{design_name}_{idx}.v"
            if out_file.exists() and not args.overwrite:
                continue

            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_new_tokens=args.max_new_tokens,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            completion = tokenizer.decode(generated[0, input_len:], skip_special_tokens=True)
            out_file.write_text(extract_verilog(completion), encoding="utf-8")
            print(json.dumps({"design": design_name, "sample": idx, "file": str(out_file)}), flush=True)


if __name__ == "__main__":
    main()

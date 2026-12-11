#!/usr/bin/env python3
"""Evaluate RTLLM-v2.0 generations and emit REPAO-style Pass@k JSONL."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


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


def pass_at_k(total: int, correct: int, k: int) -> float:
    if correct <= 0:
        return 0.0
    if total - correct < k:
        return 100.0
    return round((1.0 - math.comb(total - correct, k) / math.comb(total, k)) * 100.0, 2)


def metric_block(total: int, correct: int) -> dict:
    return {
        "correct_num": correct,
        "pass@1": pass_at_k(total, correct, 1),
        "pass@5": pass_at_k(total, correct, 5),
        "pass@10": pass_at_k(total, correct, 10),
    }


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


def run(cmd: list[str], cwd: Path, timeout: int) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout
    except subprocess.TimeoutExpired as exc:
        return 124, (exc.stdout or "") + "\n[TIMEOUT]\n"


def copy_design_fixture(src: Path, dst: Path) -> None:
    for item in src.iterdir():
        if item.name in {"simv", "csrc", "simv.daidir", "output.txt", "a.out"}:
            continue
        target = dst / item.name
        if item.is_dir():
            shutil.copytree(item, target, ignore=shutil.ignore_patterns("simv", "csrc", "*.vcd"))
        else:
            shutil.copy2(item, target)


def makefile_test_design_token(makefile: Path, candidate: Path) -> str:
    content = makefile.read_text(encoding="utf-8", errors="ignore")
    candidate_no_suffix = str(candidate.resolve().with_suffix(""))
    candidate_with_suffix = str(candidate.resolve())
    if "${TEST_DESIGN}" in content:
        return candidate_no_suffix
    return candidate_with_suffix


def evaluate_one_iverilog(rtllm_design_dir: Path, candidate: Path, timeout: int, keep_work: Path | None) -> tuple[bool, bool, str]:
    work_parent = keep_work if keep_work else Path(tempfile.mkdtemp(prefix="rtllm_eval_"))
    work = work_parent / f"{rtllm_design_dir.name}_{candidate.stem}"
    work.mkdir(parents=True, exist_ok=True)
    copy_design_fixture(rtllm_design_dir, work)

    candidate_text = candidate.read_text(encoding="utf-8", errors="ignore")
    (work / "LLM_generated_verilog.v").write_text(candidate_text, encoding="utf-8")

    testbench = work / "testbench.v"
    if not testbench.exists():
        return False, False, "missing testbench.v"

    # Match the RTLLM makefile contract: compile the candidate design with
    # the official testbench. Do not include verified_*.v, otherwise the DUT
    # module can be defined twice and syntax results are no longer comparable.
    verilog_files = ["LLM_generated_verilog.v", "testbench.v"]
    compile_cmd = ["iverilog", "-g2012", "-I", str(work), "-o", "test.vvp", *verilog_files]
    code, compile_out = run(compile_cmd, work, timeout)
    syntax_ok = code == 0 and (work / "test.vvp").exists()
    if not syntax_ok:
        return False, False, compile_out

    code, sim_out = run(["vvp", "test.vvp"], work, timeout)
    text = compile_out + "\n" + sim_out
    lower = text.lower()
    func_ok = code == 0 and ("pass" in lower) and ("fail" not in lower) and ("error" not in lower)
    return True, func_ok, text


def evaluate_one_make(rtllm_design_dir: Path, candidate: Path, timeout: int, keep_work: Path | None) -> tuple[bool, bool, str]:
    work_parent = keep_work if keep_work else Path(tempfile.mkdtemp(prefix="rtllm_eval_"))
    work = work_parent / f"{rtllm_design_dir.name}_{candidate.stem}"
    work.mkdir(parents=True, exist_ok=True)
    copy_design_fixture(rtllm_design_dir, work)
    makefile = work / "makefile"
    if not makefile.exists():
        makefile = work / "Makefile"
    if not makefile.exists():
        return False, False, "missing makefile"

    makefile_content = makefile.read_text(encoding="utf-8", errors="ignore")
    test_design = makefile_test_design_token(makefile, candidate)
    modified = makefile_content.replace("${TEST_DESIGN}", test_design)
    modified = re.sub(r"TEST_DESIGN\s*\?=\s*.*", f"TEST_DESIGN ?= {test_design}", modified)
    modified = re.sub(r"TEST_DESIGN\s*=\s*.*", f"TEST_DESIGN = {test_design}", modified)
    makefile.write_text(modified, encoding="utf-8")

    code, compile_out = run(["make", "vcs"], work, timeout)
    syntax_ok = code == 0 and ((work / "simv").exists() or "error" not in compile_out.lower())
    if not syntax_ok:
        return False, False, compile_out
    code, sim_out = run(["make", "sim"], work, timeout)
    text = compile_out + "\n" + sim_out
    lower = text.lower()
    func_ok = code == 0 and ("pass" in lower) and ("fail" not in lower) and ("error" not in lower)
    run(["make", "clean"], work, timeout)
    return True, func_ok, text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rtllm-root", required=True)
    parser.add_argument("--generated-root", required=True, help="Directory containing RTLLM_v2.0/<design>/<design>_i.v.")
    parser.add_argument("--model-name", default="Llama3_lora_sft_cpursv_current")
    parser.add_argument("--benchmark", default="RTLLM_v2.0")
    parser.add_argument("--out-jsonl", default=None)
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--sim-tool", choices=["iverilog", "make"], default="iverilog")
    parser.add_argument("--timeout", type=int, default=20)
    parser.add_argument("--keep-work-dir", default=None)
    parser.add_argument("--logs-dir", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rtllm_root = Path(args.rtllm_root).resolve()
    generated_root = Path(args.generated_root).resolve()
    bench_root = generated_root / args.benchmark
    out_jsonl = Path(args.out_jsonl).resolve() if args.out_jsonl else generated_root / f"{args.model_name}_{args.benchmark}.jsonl"
    keep_work = Path(args.keep_work_dir).resolve() if args.keep_work_dir else None
    logs_dir = Path(args.logs_dir).resolve() if args.logs_dir else generated_root / "eval_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    design_dirs = discover_design_dirs(rtllm_root)

    evaluator = evaluate_one_iverilog if args.sim_tool == "iverilog" else evaluate_one_make
    rows = []

    with out_jsonl.open("w", encoding="utf-8") as out:
        for design_name in DESIGN_NAMES:
            rtllm_design_dir = design_dirs[design_name]
            gen_design_dir = bench_root / design_name
            syntax_correct = 0
            func_correct = 0
            for idx in range(args.n):
                candidate = gen_design_dir / f"{design_name}_{idx}.v"
                if not candidate.exists():
                    log = f"missing candidate {candidate}"
                    syntax_ok = func_ok = False
                else:
                    syntax_ok, func_ok, log = evaluator(rtllm_design_dir, candidate, args.timeout, keep_work)
                if syntax_ok:
                    syntax_correct += 1
                if func_ok:
                    func_correct += 1
                (logs_dir / f"{design_name}_{idx}.log").write_text(log, encoding="utf-8", errors="ignore")

            row = {
                "design_name": design_name,
                "total_count": args.n,
                "syntax": metric_block(args.n, syntax_correct),
                "function": metric_block(args.n, func_correct),
            }
            rows.append(row)
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(json.dumps(row), flush=True)

        avg = {
            "type": "average",
            "syntax": {
                key: round(sum(row["syntax"][key] for row in rows) / len(rows), 2)
                for key in ("pass@1", "pass@5", "pass@10")
            },
            "function": {
                key: round(sum(row["function"][key] for row in rows) / len(rows), 2)
                for key in ("pass@1", "pass@5", "pass@10")
            },
        }
        out.write(json.dumps(avg) + "\n")
        print(json.dumps(avg), flush=True)


if __name__ == "__main__":
    main()

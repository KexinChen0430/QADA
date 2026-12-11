# QADA

Materials for **QADA: Quality-Aware Data Augmentation for Verilog Code Generation** (AAAI 2027).

Authors: Kexin Chen, Yi Liu, Dongsheng Zuo, Xuhang Wang, Qiang Xu, Gang Chen.

## Contents

- `scripts/generate_rtllm_v2_llama.py`: candidate generation with a Llama-3 model and optional LoRA adapter.
- `scripts/evaluate_rtllm_v2.py`: syntax/functional evaluation and Pass@k reporting; supports Icarus Verilog or benchmark Makefiles.
- `configs/`: two LLaMA-Factory training configurations, for QADA and size-matched data.
- `data/qada_training_records_anonymous.json`: supplied training records in instruction/input/output format. The original filename is retained.
- `generated_examples/RTLLM_v2.0/`: 50 task directories containing 1,000 Verilog candidates and 50 prompt files.
- `supplementary/supplementary.pdf`: technical supplement with author information restored and the anonymous-review footer removed.
- `supplementary/supplementary.tex`: single-file LaTeX source for the public supplement, embedding the official Author Kit style unchanged.
- `ruleset.pdf`: separately supplied rewrite-rule inventory; see the supplement for semantic applicability conditions.
- `supplementary/rewrite_rules.md`: location and scope of the supplied rule documentation.
- `src/`: reserved for source code; no rewriter implementation was present in the supplied package.

## Requirements and external inputs

Python 3.10 or newer is needed for the scripts' type annotations. `requirements.txt` lists direct third-party imports for generation, without invented version pins. These are not a complete training environment specification.

Generation additionally requires a compatible local model, suitable hardware, a local RTLLM-v2.0 benchmark copy, and optionally a LoRA adapter. Evaluation requires benchmark descriptions/testbenches plus `iverilog` and `vvp`, or `make` and the simulator required by the benchmark Makefiles. These external inputs are not included.

The YAML files are LLaMA-Factory configurations. Before training, replace `LOCAL_BASE_MODEL_PATH` and register the referenced dataset name in your LLaMA-Factory installation. The size-matched configuration references `size_matched_train_data`; a separate dataset for that name was not included. Consult the scripts' `--help` for their actual arguments.

## Scope

This is a partial release of the supplied materials. It does not include the AST/e-graph rewriter, equivalence-checking pipeline, Design Compiler synthesis scripts, technology libraries, model weights, or an executable rewrite-rule implementation. No claim is made that this package alone reproduces every experiment in the paper.

The supplement was rebuilt from the supplied LaTeX source for public sharing. Technical claims and numerical results were retained; the public version restores the authors and affiliations, removes the review-only footer using preprint mode, and adjusts a table cell line break. The separate rule inventory is preserved unchanged. 


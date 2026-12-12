# ContractFlow

**ContractFlow** is a model-agnostic, zero-hardcoding **generation harness** for reliable constraint-following in ultra-long-form generation (16K–32K tokens). Wrapping any OpenAI-compatible LLM, it compiles a prompt into a sparse execution contract, drafts in context-isolated windows with frozen cross-section state, and enforces localized sparse review and monotonic repair—paired with a **self-bootstrapped post-training pipeline** that distills harness-verified trajectories back into single-pass open-weight models.

## Overview

Long-form generation fails under complex structural, periodic, and stateful constraints because models forget distant obligations, drift across sections, or truncate early. ContractFlow addresses this in two stages:

1. **Inference-Time Generation Harness (`contractflow/`)**:
   - **Compile-Once Sparse Contract Compiler**: Compiles an arbitrary user prompt into a compact JSON specification (`global_brief`, `global_invariants`, `rules` over `all`/`single`/`range`/`every` scopes, and optional `state_watches`) in a single LLM call, then deterministically expands rules into per-unit obligations.
   - **Context-Isolated Windowed Drafting**: Generates consecutive document units inside bounded windows with rolling continuity context and deterministic singleton fallback if any unit is omitted or truncated.
   - **Sparse Two-Tier Review & Monotonic Repair**: Runs structural checks on every unit, triggers semantic review *only* on units with non-empty obligations (or global invariants), and accepts localized repairs monotonically.
   - **Contract-Guided Frozen State Memory**: When `state_watches` are active, maintains an append-only table of frozen cross-section invariants across windows.

2. **Self-Bootstrapped Post-Training (`posttrain/`)**:
   - Uses the ContractFlow harness itself to synthesize verified long-form trajectories across diverse open-ended and structured domains, and pairs them into matched **Direct-SFT** vs. **Contract-Prefix-SFT** (`<contract>...</contract>` planning prefix) supervision mixes.
   - Supports chunked cross-entropy (`--ce-chunk-size`), sample-weighted loss (`--loss-weighting sample`), and configurable LoRA target exclusions (e.g., freezing recurrent gating projections `in_proj_a`/`in_proj_b` on hybrid Gated DeltaNet architectures such as Qwen3.5).

## Repository Layout

```text
ContractFlow/
├── contractflow/                 # Zero-dependency core generation harness
│   ├── __init__.py               # Public Python API
│   ├── core.py                   # Sparse compiler, windowed drafting, review/repair, state memory
│   ├── llm.py                    # OpenAI-compatible HTTP/SSE client (chat & responses APIs)
│   └── io_utils.py               # Robust JSON extraction and atomic file I/O
├── benchmarks/                   # Isolated adapters & launchers per benchmark
│   ├── longgenbench/             # LongGenBench 16K & 32K (dataset, adapter, run, official eval)
│   ├── statelong/                # StateLong-Bench 16K & 32K launcher & prediction exporter
│   ├── longbench_write/          # LongBench-Write runner & official 6-dim quality judge
│   └── ifeval/                   # IFEval provenance-verified runner & official scorer
├── posttrain/                    # Self-bootstrapped synthesis & LoRA SFT pipeline
│   ├── synthesis.py              # Domain specs, leakage guard, synthesis & quality filters
│   ├── sft_data.py               # Paired dataset builder, masking & prefix telemetry
│   ├── generate_prompts.py       # Synthetic long-form prompt generator
│   ├── run_synthesis.py          # Sharded ContractFlow trajectory synthesizer
│   ├── prepare_mix.py            # Paired train/val mix builder with token-length alignment
│   └── train_lora.py             # BF16 LoRA DDP trainer + clean CPU weight merger
├── tests/                        # Unit & integration test suite
└── pyproject.toml
```

## Installation

The core `contractflow` runtime and all benchmark adapters require only **Python >= 3.10** (standard library only, zero third-party runtime dependencies).

```bash
# Core + benchmark adapters
pip install -e .

# Optional: post-training (PyTorch / Transformers / PEFT / Accelerate)
pip install -e ".[train]"

# Optional: test suite
pip install -e ".[dev]"
```

Configure an OpenAI-compatible endpoint via environment variables (or a `.env` file in the repo root):

```bash
export AUTHOR_BASE_URL="http://localhost:8000/v1"
export AUTHOR_API_KEY="EMPTY"
export AUTHOR_MODEL="Qwen/Qwen3.5-9B"

# Optional separate judge endpoint for evaluation
export JUDGE_BASE_URL="http://localhost:8001/v1"
export JUDGE_API_KEY="EMPTY"
export JUDGE_MODEL="meta-llama/Llama-3.3-70B-Instruct"
```

## Quickstart (Python API)

```python
from contractflow import FlowConfig, OpenAICompatibleClient, run_contractflow

client = OpenAICompatibleClient.from_env("AUTHOR")
result = run_contractflow(
    prompt="Write a 12-chapter handbook on distributed systems. Chapter 4 must cover Raft leader election. Every 3rd chapter must include a hands-on lab.",
    llm=client,
    config=FlowConfig(batch_size=4, use_contracts=True, use_review_repair=True),
)
print(result["final_text"])
```

## Running Benchmarks

Each benchmark lives in its own isolated folder under `benchmarks/`:

### 1. LongGenBench (16K & 32K)

```bash
# Generate with ContractFlow and ablations (supports shared contract caching)
python3 benchmarks/longgenbench/run.py \
  --dataset /path/to/LongGenBench_16k.json \
  --run-dir runs/longgenbench_16k \
  --systems direct chunked no_contract no_review_repair contractflow \
  --all --workers 8 --batch-size 8

# Evaluate with the official Evalution/eval.py & static.ipynb protocol
python3 benchmarks/longgenbench/eval.py \
  --dataset /path/to/LongGenBench_16k.json \
  --run-dir runs/longgenbench_16k \
  --systems direct contractflow \
  --all --workers 16 --judge-temperature 0.0
```

### 2. StateLong-Bench (16K & 32K)

```bash
python3 benchmarks/statelong/run.py \
  --prompts /path/to/prompts-en.jsonl \
  --run-dir runs/statelong \
  --systems direct chunked contractflow_no_state contractflow \
  --workers 4 --batch-size 2
```

Predictions are automatically exported to `runs/statelong/predictions/<system>.jsonl` in the format expected by the external StateLong-Bench evaluator.

### 3. LongBench-Write

```bash
python3 benchmarks/longbench_write/run.py \
  --dataset /path/to/longbench_write.jsonl \
  --run-dir runs/longbench_write \
  --systems direct contractflow \
  --workers 4 --evaluate --judge-workers 8
```

### 4. IFEval (Short-Form General Capability Check)

```bash
python3 benchmarks/ifeval/run.py \
  --dataset /path/to/input_data.jsonl \
  --out-dir runs/ifeval \
  --ifeval-repo /path/to/instruction_following_eval \
  --model-path /path/to/checkpoint \
  --temperature 0.0 --workers 8
```

For Contract-Prefix-SFT models, add `--strip-contract-prefix` on any benchmark runner to record prefix telemetry and optionally evaluate stripped body outputs.

## Self-Bootstrapped Post-Training (`posttrain/`)

```bash
# 1. Generate contamination-checked long-form prompts
python3 posttrain/generate_prompts.py --out-dir data/prompts

# 2. Synthesize verified trajectories with ContractFlow
python3 posttrain/run_synthesis.py \
  --prompts-jsonl data/prompts/prompts.jsonl \
  --out-dir data/synth \
  --workers 8

# 3. Build strictly paired Direct-SFT vs. Contract-Prefix-SFT mixes
python3 posttrain/prepare_mix.py \
  --direct-jsonl data/synth/sft_direct.jsonl \
  --contract-prefix-jsonl data/synth/sft_contract_prefix.jsonl \
  --replay-jsonl data/replay/onpolicy_single_turn.jsonl \
  --tokenizer /path/to/Qwen3.5-9B \
  --max-seq-len 36864 \
  --out-dir data/mix

# 4. Train BF16 LoRA (example for hybrid Gated DeltaNet models such as Qwen3.5-9B)
torchrun --nproc_per_node=4 posttrain/train_lora.py \
  --model-name-or-path /path/to/Qwen3.5-9B \
  --train-jsonl data/mix/contract_prefix_train.jsonl \
  --val-jsonl data/mix/contract_prefix_val.jsonl \
  --pair-train-jsonl data/mix/direct_train.jsonl \
  --pair-val-jsonl data/mix/direct_val.jsonl \
  --output-dir runs/sft_contract_prefix \
  --lora-r 64 --lora-alpha 128 \
  --lora-target-modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj in_proj_qkv in_proj_z out_proj \
  --learning-rate 5e-5 --num-train-epochs 2 \
  --loss-weighting sample --ce-chunk-size 2048 \
  --max-seq-len 36864 --disable-thinking
```

## Testing

```bash
PYTHONPATH=. pytest -q
```

## License

See [LICENSE.md](LICENSE.md).

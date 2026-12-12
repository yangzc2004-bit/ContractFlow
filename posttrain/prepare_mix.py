from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from posttrain.sft_data import build_paired_sft_mixes


def non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build strictly paired Direct-SFT and Contract-Prefix-SFT train/val JSONL mixes "
            "with identical sample order, identical split, joint length filtering, and all-turn leakage checks."
        )
    )
    parser.add_argument(
        "--direct-jsonl",
        required=True,
        help="Path to direct_sft.jsonl exported by run_posttrain_synthesis.py.",
    )
    parser.add_argument(
        "--prefix-jsonl",
        required=True,
        help="Path to contract_prefix_sft.jsonl exported by run_posttrain_synthesis.py.",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Output directory for direct_train/val.jsonl, contract_prefix_train/val.jsonl, dataset_info.json, and mix_manifest.json.",
    )
    parser.add_argument(
        "--replay-path",
        nargs="*",
        default=[],
        help="Optional general instruction replay file(s) or directory (OpenAI messages / ShareGPT / Alpaca JSON or JSONL).",
    )
    replay_group = parser.add_mutually_exclusive_group()
    replay_group.add_argument(
        "--replay-count",
        type=non_negative_int,
        default=None,
        help="Exact cap on number of general replay samples to mix in (e.g., 1000).",
    )
    replay_group.add_argument(
        "--replay-ratio",
        type=float,
        default=None,
        help="Replay count relative to paired long-form sample count (e.g., 1.0 = 1:1 mix).",
    )
    parser.add_argument(
        "--replay-max-chars",
        type=non_negative_int,
        default=12_000,
        help="Maximum total character length for each replay example (default: 12000).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.05,
        help="Held-out validation ratio shared identically across both SFT arms (default: 0.05).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--leakage-ref",
        nargs="*",
        default=[],
        help="Optional benchmark files/dirs (LongGenBench, StateLong-Bench, LongBench-Write, IFEval) for strict zero-leakage filtering.",
    )
    parser.add_argument(
        "--tokenizer-path",
        default=None,
        help="Optional model/tokenizer path to jointly drop overlong (direct, prefix) pairs exceeding --max-seq-length.",
    )
    parser.add_argument(
        "--max-seq-length",
        type=positive_int,
        default=36_864,
        help="Joint token-length ceiling when --tokenizer-path is provided (default: 36864).",
    )
    parser.add_argument(
        "--allow-thinking",
        action="store_true",
        help="Keep thinking mode enabled when measuring chat-template token lengths (disabled by default).",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    tokenizer = None
    if args.tokenizer_path:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True)

    manifest = build_paired_sft_mixes(
        direct_jsonl=args.direct_jsonl,
        prefix_jsonl=args.prefix_jsonl,
        out_dir=args.out_dir,
        replay_paths=args.replay_path,
        replay_count=args.replay_count,
        replay_ratio=args.replay_ratio,
        replay_max_chars=args.replay_max_chars,
        val_ratio=args.val_ratio,
        seed=args.seed,
        leakage_refs=args.leakage_ref,
        tokenizer=tokenizer,
        max_seq_length=args.max_seq_length if tokenizer is not None else None,
        disable_thinking=not args.allow_thinking,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

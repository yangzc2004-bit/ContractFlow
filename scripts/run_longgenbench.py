from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from learnbyai_research.contractflow_stateful import StatefulFlowConfig
from learnbyai_research.contractflow_v2 import (
    DocumentContract,
    FlowConfig,
    contract_from_dict,
)
from learnbyai_research.llm import ChatModel, OpenAICompatibleClient, completion_history
from learnbyai_research.longgenbench import (
    LongGenTask,
    load_dataset,
    run_direct,
    run_harness,
    select_balanced_count,
    select_balanced_indices,
    task_from_dataset_item,
    task_id,
    task_record,
)
from learnbyai_research.longgenbench_optimized import run_harness_optimized
from learnbyai_research.longgenbench_v2 import (
    compile_longgen_v2_contract,
    run_longgen_stateful,
    run_longgen_v2,
)


V2_SYSTEMS = {
    "v2_contractflow",
    "v2_no_contract",
    "v2_no_review_repair",
    "v2_neither",
}

STATEFUL_V2_SYSTEMS = {
    "v2_state_ledger",
    "v2_state_ledger_sparse",
    "v2_stateful_no_ledger",
}

_CONTRACT_CACHE_LOCK = threading.Lock()
_CONTRACT_KEY_LOCKS: dict[str, threading.Lock] = {}


def _contract_lock(key: str) -> threading.Lock:
    with _CONTRACT_CACHE_LOCK:
        lock = _CONTRACT_KEY_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _CONTRACT_KEY_LOCKS[key] = lock
        return lock


def load_or_compile_v2_contract(
    cache_dir: Path,
    task: LongGenTask,
    cfg: FlowConfig,
    client_factory: Callable[[], ChatModel],
) -> tuple[DocumentContract, list[dict[str, Any]], float, bool, Path]:
    tid = task_id(task)
    cache_path = cache_dir / f"{tid}.json"
    prompt_hash = hashlib.sha256(task.prompt.encode("utf-8")).hexdigest()
    lock = _contract_lock(str(cache_path.resolve()))
    with lock:
        if cache_path.exists():
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            stored_hash = data.get("prompt_hash")
            if stored_hash and stored_hash != prompt_hash:
                raise ValueError(
                    f"contract cache {cache_path} belongs to a different prompt"
                )
            if isinstance(data.get("contract"), dict):
                contract = contract_from_dict(data["contract"])
                history = list(data.get("compile_history", []))
                elapsed = float(data.get("compile_elapsed_seconds", 0.0))
            elif isinstance(data.get("contract_v2"), dict):
                contract = contract_from_dict(data["contract_v2"])
                meta = data.get("metadata", {})
                history = list(meta.get("shared_compile_history", []))
                elapsed = float(meta.get("shared_compile_elapsed_seconds", 0.0))
            else:
                raise ValueError(f"unrecognized contract cache format: {cache_path}")
            return contract, history, elapsed, True, cache_path

        compile_client = client_factory()
        started = time.perf_counter()
        contract = compile_longgen_v2_contract(
            task,
            compile_client,
            max_output_tokens=cfg.plan_max_output_tokens,
            retry_cap_tokens=cfg.plan_retry_cap_tokens,
        )
        elapsed = round(time.perf_counter() - started, 4)
        history = completion_history(compile_client)
        write_json(
            cache_path,
            {
                "task_id": tid,
                "prompt_hash": prompt_hash,
                "contract": contract.to_dict(),
                "compile_elapsed_seconds": elapsed,
                "compile_history": history,
            },
        )
        return contract, history, elapsed, False, cache_path


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def load_env(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        os.environ.setdefault(name.strip(), value.strip())


def select_indices(
    dataset: list[dict[str, Any]],
    *,
    run_all: bool,
    per_type: int | None,
    num_tasks: int | None = None,
    indices: list[int] | None,
) -> list[int]:
    if run_all:
        return list(range(len(dataset)))
    if indices is not None:
        for index in indices:
            if index < 0 or index >= len(dataset):
                raise ValueError(f"dataset index out of range: {index}")
        return list(indices)
    if num_tasks is not None:
        return select_balanced_count(dataset, num_tasks)
    if per_type is not None:
        return select_balanced_indices(dataset, per_type)
    raise ValueError("one of --all, --per-type, --num-tasks, or --indices is required")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run ContractFlow on LongGenBench (16K and 32K).")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument(
        "--systems",
        nargs="+",
        choices=[
            "direct",
            "contractflow",
            "contractflow_optimized",
            "no_contract",
            "no_review_repair",
            "neither",
            "v2_contractflow",
            "v2_no_contract",
            "v2_no_review_repair",
            "v2_neither",
            "v2_state_ledger",
            "v2_state_ledger_sparse",
            "v2_stateful_no_ledger",
        ],
        required=True,
    )
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--all",
        action="store_true",
        help="Run every item in the dataset (e.g., all 400 items in 16K or 32K).",
    )
    selection.add_argument("--per-type", type=positive_int)
    selection.add_argument(
        "--num-tasks",
        type=positive_int,
        help="Exact total number of tasks balanced round-robin across the 4 LongGenBench task types (e.g., --num-tasks 10).",
    )
    selection.add_argument("--indices", nargs="+", type=int)
    parser.add_argument("--workers", type=positive_int, default=4)
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument(
        "--plan-max-output-tokens",
        type=positive_int,
        default=None,
        help="Max output tokens for contract compilation (defaults to 4096 for stateful v2, 2048 otherwise).",
    )
    parser.add_argument(
        "--plan-chunk-size",
        type=positive_int,
        default=60,
        help="Max segments planned/audited per LLM call in v1 contractflow (default: 60).",
    )
    parser.add_argument("--generation-max-output-tokens", type=positive_int, default=6144)
    parser.add_argument("--review-max-output-tokens", type=positive_int, default=4096)
    parser.add_argument("--repair-max-output-tokens", type=positive_int, default=4096)
    parser.add_argument("--direct-max-output-tokens", type=positive_int, default=16384)
    parser.add_argument("--state-ledger-max-chars", type=positive_int, default=5000)
    parser.add_argument("--state-update-max-output-tokens", type=positive_int, default=1280)
    parser.add_argument("--max-ledger-adds-per-window", type=int, default=6)
    parser.add_argument(
        "--no-llm-plan",
        action="store_true",
        help="Skip LLM planning/audit calls in v1 contractflow and use deterministic prompt compilation.",
    )
    parser.add_argument(
        "--max-singleton-retries",
        type=positive_int,
        default=2,
        help="Singleton recovery retries for contractflow_optimized and v2 systems.",
    )
    parser.add_argument(
        "--contract-cache-dir",
        default=None,
        help="Optional directory to cache and share compiled v2 contracts across systems (e.g., v2_contractflow and v2_no_review_repair).",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Record task failures under errors/<system>/ and continue remaining jobs.",
    )
    parser.add_argument(
        "--env-file",
        default=str(ROOT / ".env"),
        help="Optional .env file loaded with setdefault before reading environment variables.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.env_file:
        load_env(Path(args.env_file))
    run(args)


def run(args: argparse.Namespace) -> None:
    dataset = load_dataset(args.dataset)
    indices = select_indices(
        dataset,
        run_all=bool(getattr(args, "all", False)),
        per_type=getattr(args, "per_type", None),
        num_tasks=getattr(args, "num_tasks", None),
        indices=getattr(args, "indices", None),
    )
    jobs = [(system, index) for index in indices for system in args.systems]
    total = len(jobs)
    completed_count = 0
    failed_count = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(generate_one, args, dataset, system, index): (system, index)
            for system, index in jobs
        }
        for future in as_completed(futures):
            system, index = futures[future]
            completed_count += 1
            status = future.result()
            if status == "failed":
                failed_count += 1
            print(
                f"[{completed_count}/{total}] {status}: {system} dataset_index={index}",
                flush=True,
            )
    if failed_count:
        print(
            f"finished with {failed_count} failed job(s); see {Path(args.run_dir) / 'errors'}",
            flush=True,
        )


def generate_one(
    args: argparse.Namespace,
    dataset: list[dict[str, Any]],
    system: str,
    index: int,
) -> str:
    task = task_from_dataset_item(index, dataset[index])
    tid = task_id(task)
    run_dir = Path(args.run_dir)
    output_path = run_dir / "generations" / system / f"{tid}.json"
    if output_path.exists():
        return "skipped"
    error_path = run_dir / "errors" / system / f"{tid}.json"
    client = OpenAICompatibleClient.from_env("AUTHOR")
    plan_tokens = getattr(args, "plan_max_output_tokens", None) or (
        4096 if system in STATEFUL_V2_SYSTEMS else 2048
    )
    try:
        if system == "direct":
            output = run_direct(
                task,
                client,
                max_output_tokens=args.direct_max_output_tokens,
            )
        elif system in STATEFUL_V2_SYSTEMS:
            cfg = StatefulFlowConfig(
                batch_size=args.batch_size,
                plan_max_output_tokens=plan_tokens,
                plan_retry_cap_tokens=max(8_192, plan_tokens * 2),
                generation_max_output_tokens=args.generation_max_output_tokens,
                review_max_output_tokens=args.review_max_output_tokens,
                repair_max_output_tokens=args.repair_max_output_tokens,
                max_singleton_retries=args.max_singleton_retries,
                use_contracts=True,
                use_review_repair=True,
                use_state_ledger=(system != "v2_stateful_no_ledger"),
                commit_constrained_windows_only=(system == "v2_state_ledger_sparse"),
                state_ledger_max_chars=getattr(args, "state_ledger_max_chars", 5000),
                state_update_max_output_tokens=getattr(args, "state_update_max_output_tokens", 1280),
                max_ledger_adds_per_window=getattr(args, "max_ledger_adds_per_window", 6),
            )
            output = run_longgen_stateful(
                task,
                client,
                config=cfg,
                review_llm=OpenAICompatibleClient.from_env("AUTHOR"),
                repair_llm=OpenAICompatibleClient.from_env("AUTHOR"),
                state_llm=OpenAICompatibleClient.from_env("AUTHOR"),
                checkpoint_path=run_dir / "checkpoints" / system / f"{tid}.json",
            )
            output["system"] = system
        elif system in V2_SYSTEMS:
            cfg = FlowConfig(
                batch_size=args.batch_size,
                plan_max_output_tokens=plan_tokens,
                plan_retry_cap_tokens=max(8_192, plan_tokens * 2),
                generation_max_output_tokens=args.generation_max_output_tokens,
                review_max_output_tokens=args.review_max_output_tokens,
                repair_max_output_tokens=args.repair_max_output_tokens,
                max_singleton_retries=args.max_singleton_retries,
                use_contracts=system not in {"v2_no_contract", "v2_neither"},
                use_review_repair=system not in {"v2_no_review_repair", "v2_neither"},
            )
            precompiled_contract = None
            shared_compile_history: list[dict[str, Any]] = []
            shared_compile_elapsed = 0.0
            contract_cache_path: Path | None = None
            contract_cache_hit: bool | None = None
            if cfg.use_contracts and getattr(args, "contract_cache_dir", None):
                (
                    precompiled_contract,
                    shared_compile_history,
                    shared_compile_elapsed,
                    contract_cache_hit,
                    contract_cache_path,
                ) = load_or_compile_v2_contract(
                    Path(args.contract_cache_dir),
                    task,
                    cfg,
                    lambda: OpenAICompatibleClient.from_env("AUTHOR"),
                )
            output = run_longgen_v2(
                task,
                client,
                config=cfg,
                review_llm=OpenAICompatibleClient.from_env("AUTHOR"),
                repair_llm=OpenAICompatibleClient.from_env("AUTHOR"),
                precompiled_contract=precompiled_contract,
                checkpoint_path=run_dir / "checkpoints" / system / f"{tid}.json",
            )
            output["system"] = system
            if contract_cache_path is not None:
                meta = output.setdefault("metadata", {})
                meta["contract_cache_path"] = str(contract_cache_path)
                meta["contract_cache_hit"] = contract_cache_hit
                meta["shared_compile_elapsed_seconds"] = shared_compile_elapsed
                meta["shared_compile_history"] = shared_compile_history
                if shared_compile_history:
                    meta["completion_history"] = [
                        *shared_compile_history,
                        *meta.get("completion_history", []),
                    ]
                    if "stage_token_breakdown" in meta:
                        p = sum(int(h.get("prompt_tokens") or 0) for h in shared_compile_history)
                        c = sum(int(h.get("completion_tokens") or 0) for h in shared_compile_history)
                        t = sum(int(h.get("total_tokens") or 0) for h in shared_compile_history)
                        meta["stage_token_breakdown"]["compile"] = {
                            "calls": len(shared_compile_history),
                            "prompt_tokens": p,
                            "completion_tokens": c,
                            "total_tokens": t or (p + c),
                            "elapsed_seconds": shared_compile_elapsed,
                        }
        elif system == "contractflow_optimized":
            output = run_harness_optimized(
                task,
                client,
                batch_size=args.batch_size,
                generation_max_output_tokens=args.generation_max_output_tokens,
                review_max_output_tokens=args.review_max_output_tokens,
                repair_max_output_tokens=args.repair_max_output_tokens,
                max_singleton_retries=args.max_singleton_retries,
                checkpoint_path=run_dir / "checkpoints" / system / f"{tid}.json",
            )
            output["system"] = system
        else:
            output = run_harness(
                task,
                client,
                batch_size=args.batch_size,
                plan_max_output_tokens=plan_tokens,
                generation_max_output_tokens=args.generation_max_output_tokens,
                review_max_output_tokens=args.review_max_output_tokens,
                repair_max_output_tokens=args.repair_max_output_tokens,
                checkpoint_path=run_dir / "checkpoints" / system / f"{tid}.json",
                use_llm_plan=not getattr(args, "no_llm_plan", False),
                use_contracts=system not in {"no_contract", "neither"},
                use_review_repair=system not in {"no_review_repair", "neither"},
                plan_chunk_size=getattr(args, "plan_chunk_size", 60),
            )
    except Exception as error:
        if not getattr(args, "continue_on_error", False):
            raise
        write_json(
            error_path,
            {
                "task": task_record(task),
                "system": system,
                "error_type": type(error).__name__,
                "error_message": str(error),
                "traceback": traceback.format_exc(),
                "completion_history": client.completion_history(),
                "updated_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        return "failed"

    write_json(output_path, output)
    if error_path.exists():
        error_path.unlink()
    return "completed"


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


if __name__ == "__main__":
    main()

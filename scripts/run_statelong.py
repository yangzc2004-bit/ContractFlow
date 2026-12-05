from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from learnbyai_research.contractflow_stateful import (
    StatefulFlowConfig,
    run_contractflow_stateful,
)
from learnbyai_research.contractflow_v2 import (
    DocumentContract,
    FlowConfig,
    run_contractflow,
)
from learnbyai_research.llm import ChatModel, OpenAICompatibleClient, completion_history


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


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_prompts_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def extract_call_tokens(item: dict[str, Any]) -> tuple[int, int, int]:
    """Read token usage whether stored at top-level or nested under `usage`."""
    usage = item.get("usage") if isinstance(item.get("usage"), dict) else {}
    p = int(item.get("prompt_tokens") or usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    c = int(
        item.get("completion_tokens")
        or usage.get("completion_tokens")
        or usage.get("output_tokens")
        or 0
    )
    t = int(item.get("total_tokens") or usage.get("total_tokens") or (p + c))
    return p, c, t


def summarize_history_tokens(history: list[dict[str, Any]]) -> dict[str, int]:
    prompt_toks = 0
    comp_toks = 0
    total_toks = 0
    for item in history:
        p, c, t = extract_call_tokens(item)
        prompt_toks += p
        comp_toks += c
        total_toks += t
    return {
        "calls": len(history),
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "total_tokens": total_toks,
    }


def render_statelong_document(
    contract: DocumentContract,
    unit_texts: dict[int, str],
) -> str:
    """Thin boundary renderer ensuring exact `## Section N` / `## Chapter N` headings for StateLong-Bench."""
    label = (contract.unit_label or "Section").strip()
    blocks: list[str] = []
    for unit in contract.units:
        body = unit_texts.get(unit.index, "").strip()
        if not body:
            continue
        raw_title = re.sub(r"^#{1,6}\s*", "", (unit.title or "").strip()).strip()
        prefix_re = re.compile(
            rf"^(?:{re.escape(label)}|Section|Chapter)\s+{unit.index}\b",
            re.IGNORECASE,
        )
        if raw_title and prefix_re.match(raw_title):
            heading = f"## {raw_title}"
        elif raw_title:
            heading = f"## {label} {unit.index}: {raw_title}"
        else:
            heading = f"## {label} {unit.index}"

        # Strip accidental duplicate heading at top of unit prose
        lines = body.splitlines()
        if lines and re.match(
            rf"^\s*(?:#{{1,6}}\s*|\*\*\s*)?(?:{re.escape(label)}|Section|Chapter)\s+{unit.index}\b",
            lines[0],
            re.IGNORECASE,
        ):
            body = "\n".join(lines[1:]).strip()

        blocks.append(f"{heading}\n\n{body}")
    return "\n\n".join(blocks)


def infer_section_spec(item: dict[str, Any]) -> tuple[int, str]:
    tier = str(item.get("length_tier") or "16K").upper()
    raw_sections = item.get("expected_sections")
    total_sections = int(raw_sections) if raw_sections else (32 if tier == "32K" else 16)
    raw_label = str(item.get("section_label") or "").strip()
    if not raw_label:
        prompt_text = str(item.get("prompt") or "")
        raw_label = "Chapter" if "## Chapter 1" in prompt_text else "Section"
    return total_sections, raw_label


def run_direct_statelong(
    item: dict[str, Any],
    llm: ChatModel,
    *,
    max_output_tokens: int,
    temperature: float = 0.2,
) -> dict[str, Any]:
    started = time.perf_counter()
    text = llm.complete(
        str(item["prompt"]),
        system="Write a complete, standalone, well-structured long-form document strictly following every instruction in the prompt.",
        temperature=temperature,
        max_output_tokens=max_output_tokens,
    )
    elapsed = round(time.perf_counter() - started, 4)
    hist = completion_history(llm)
    finish_reason = hist[-1].get("finish_reason") if hist else None
    return {
        "id": item["id"],
        "task_id": item.get("task_id", item["id"]),
        "length_tier": item.get("length_tier"),
        "genre": item.get("genre"),
        "system": "direct",
        "response": text,
        "truncated": finish_reason == "length",
        "metadata": {
            "model": llm.model,
            "elapsed_seconds": elapsed,
            "finish_reason": finish_reason,
            "token_summary": summarize_history_tokens(hist),
            "completion_history": hist,
        },
    }


def run_chunked_statelong(
    item: dict[str, Any],
    llm: ChatModel,
    *,
    cfg: FlowConfig,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    total_sections, section_label = infer_section_spec(item)
    min_words = int(item.get("min_words") or 720)
    max_words = int(item.get("max_words") or 840)
    chunked_cfg = FlowConfig(
        batch_size=cfg.batch_size,
        plan_max_output_tokens=cfg.plan_max_output_tokens,
        plan_retry_cap_tokens=cfg.plan_retry_cap_tokens,
        generation_max_output_tokens=cfg.generation_max_output_tokens,
        review_max_output_tokens=cfg.review_max_output_tokens,
        repair_max_output_tokens=cfg.repair_max_output_tokens,
        max_singleton_retries=cfg.max_singleton_retries,
        length_retry_ratio=cfg.length_retry_ratio,
        draft_temperature=cfg.draft_temperature,
        rolling_state_chars=cfg.rolling_state_chars,
        use_contracts=False,
        use_review_repair=False,
    )
    res = run_contractflow(
        str(item["prompt"]),
        llm,
        config=chunked_cfg,
        total_units=total_sections,
        unit_label=section_label,
        min_words=min_words,
        max_words=max_words,
        checkpoint_path=checkpoint_path,
        renderer=render_statelong_document,
    )
    meta = dict(res["metadata"])
    meta["token_summary"] = summarize_history_tokens(meta.get("completion_history", []))
    return {
        "id": item["id"],
        "task_id": item.get("task_id", item["id"]),
        "length_tier": item.get("length_tier"),
        "genre": item.get("genre"),
        "system": "chunked",
        "response": res["final_text"],
        "truncated": False,
        "contract": res["contract"],
        "metadata": meta,
    }


def run_cfv2_statelong(
    item: dict[str, Any],
    llm: ChatModel,
    *,
    cfg: FlowConfig,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    total_sections, section_label = infer_section_spec(item)
    min_words = int(item.get("min_words") or 720)
    max_words = int(item.get("max_words") or 840)
    res = run_contractflow(
        str(item["prompt"]),
        llm,
        config=cfg,
        total_units=total_sections,
        unit_label=section_label,
        min_words=min_words,
        max_words=max_words,
        checkpoint_path=checkpoint_path,
        renderer=render_statelong_document,
    )
    meta = dict(res["metadata"])
    meta["token_summary"] = summarize_history_tokens(meta.get("completion_history", []))
    return {
        "id": item["id"],
        "task_id": item.get("task_id", item["id"]),
        "length_tier": item.get("length_tier"),
        "genre": item.get("genre"),
        "system": "cfv2",
        "response": res["final_text"],
        "truncated": False,
        "contract": res["contract"],
        "metadata": meta,
    }


def run_state_ledger_statelong(
    item: dict[str, Any],
    llm: ChatModel,
    *,
    cfg: StatefulFlowConfig,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    total_sections, section_label = infer_section_spec(item)
    min_words = int(item.get("min_words") or 720)
    max_words = int(item.get("max_words") or 840)
    res = run_contractflow_stateful(
        str(item["prompt"]),
        llm,
        config=cfg,
        total_units=total_sections,
        unit_label=section_label,
        min_words=min_words,
        max_words=max_words,
        checkpoint_path=checkpoint_path,
        renderer=render_statelong_document,
    )
    meta = dict(res["metadata"])
    meta["token_summary"] = summarize_history_tokens(meta.get("completion_history", []))
    return {
        "id": item["id"],
        "task_id": item.get("task_id", item["id"]),
        "length_tier": item.get("length_tier"),
        "genre": item.get("genre"),
        "system": "state_ledger",
        "response": res["final_text"],
        "truncated": False,
        "contract": res["contract"],
        "state_ledger": res["state_ledger"],
        "metadata": meta,
    }


def select_items(
    items: list[dict[str, Any]],
    *,
    split: str = "all",
    tiers: list[str] | None = None,
    ids: list[str] | None = None,
    limit: int | None = None,
    shard_index: int = 0,
    num_shards: int = 1,
) -> list[dict[str, Any]]:
    filtered = list(items)
    if split and split != "all":
        wanted_split = split.strip().lower()
        filtered = [it for it in filtered if str(it.get("split", "")).strip().lower() == wanted_split]
    if tiers:
        allowed = {t.upper() for t in tiers}
        filtered = [it for it in filtered if str(it.get("length_tier", "")).upper() in allowed]
    if ids:
        wanted = set(ids)
        filtered = [it for it in filtered if it["id"] in wanted or it.get("task_id") in wanted]
    if limit is not None:
        filtered = filtered[:limit]
    if num_shards > 1:
        filtered = [it for idx, it in enumerate(filtered) if idx % num_shards == shard_index]
    return filtered


def export_predictions(
    items: list[dict[str, Any]],
    run_dir: Path,
    systems: list[str],
) -> None:
    pred_dir = run_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    print("\n## Generation Export & Token Summary\n")
    print("| System | Tier | Completed | Failed | Truncated | Total Tokens (In+Out) | Avg Sec/Task |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for system in systems:
        lines: list[str] = []
        tier_stats: dict[str, dict[str, float]] = {}
        for item in items:
            doc_id = item["id"]
            tier = str(item.get("length_tier") or "ALL").upper()
            for bucket in (tier, "Overall"):
                tier_stats.setdefault(
                    bucket,
                    {"ok": 0, "fail": 0, "trunc": 0, "tokens": 0, "elapsed": 0.0},
                )
            gpath = run_dir / "generations" / system / f"{doc_id}.json"
            epath = run_dir / "errors" / system / f"{doc_id}.json"
            if gpath.exists():
                rec = json.loads(gpath.read_text(encoding="utf-8"))
                lines.append(
                    json.dumps(
                        {
                            "id": rec["id"],
                            "response": rec.get("response", ""),
                            "truncated": bool(rec.get("truncated", False)),
                        },
                        ensure_ascii=False,
                    )
                )
                meta = rec.get("metadata", {})
                ts = meta.get("token_summary") or summarize_history_tokens(
                    meta.get("completion_history", [])
                )
                toks = int(ts.get("total_tokens") or 0)
                sec = float(meta.get("elapsed_seconds") or 0.0)
                for bucket in (tier, "Overall"):
                    tier_stats[bucket]["ok"] += 1
                    tier_stats[bucket]["trunc"] += int(bool(rec.get("truncated", False)))
                    tier_stats[bucket]["tokens"] += toks
                    tier_stats[bucket]["elapsed"] += sec
            elif epath.exists():
                for bucket in (tier, "Overall"):
                    tier_stats[bucket]["fail"] += 1

        out_path = pred_dir / f"{system}.jsonl"
        out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        for bucket in [t for t in ("16K", "32K", "Overall") if t in tier_stats]:
            st = tier_stats[bucket]
            avg_s = st["elapsed"] / st["ok"] if st["ok"] else 0.0
            print(
                f"| `{system}` | {bucket} | {int(st['ok'])} | {int(st['fail'])} | "
                f"{int(st['trunc'])} | {int(st['tokens']):,} | {avg_s:.1f}s |"
            )
        print(f"Exported {len(lines)} predictions -> {out_path}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Direct / Chunked / ContractFlow v2 (with or without frozen state) / StateLedger v2 on StateLong-Bench."
    )
    parser.add_argument("--prompts", required=True, help="Path to StateLong-Bench prompts-en.jsonl.")
    parser.add_argument("--run-dir", required=True, help="Output directory for generations, checkpoints, and predictions.")
    parser.add_argument(
        "--systems",
        nargs="+",
        choices=["direct", "chunked", "cfv2_no_state", "cfv2", "state_ledger"],
        default=["direct", "cfv2"],
    )
    parser.add_argument("--split", choices=["all", "core", "extended"], default="all", help="Benchmark split to run (default: all).")
    parser.add_argument("--tiers", nargs="+", choices=["16K", "32K"], default=None)
    parser.add_argument("--ids", nargs="+", default=None)
    parser.add_argument("--limit", type=positive_int, default=None)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=positive_int, default=1)
    parser.add_argument("--workers", type=positive_int, default=4)
    parser.add_argument("--batch-size", type=positive_int, default=2)
    parser.add_argument("--min-words", type=positive_int, default=720)
    parser.add_argument("--max-words", type=positive_int, default=840)
    parser.add_argument("--draft-temperature", type=float, default=0.2)
    parser.add_argument("--plan-max-output-tokens", type=positive_int, default=4096)
    parser.add_argument("--generation-max-output-tokens", type=positive_int, default=6144)
    parser.add_argument("--review-max-output-tokens", type=positive_int, default=4096)
    parser.add_argument("--repair-max-output-tokens", type=positive_int, default=4096)
    parser.add_argument("--direct-max-tokens-16k", type=positive_int, default=20480)
    parser.add_argument("--direct-max-tokens-32k", type=positive_int, default=40960)
    parser.add_argument("--max-singleton-retries", type=positive_int, default=2)
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--export-only", action="store_true", help="Skip generation and only export/summarize predictions JSONL.")
    parser.add_argument("--env-file", default=str(ROOT / ".env"))
    return parser


def generate_one(args: argparse.Namespace, item: dict[str, Any], system: str) -> str:
    doc_id = item["id"]
    run_dir = Path(args.run_dir)
    out_path = run_dir / "generations" / system / f"{doc_id}.json"
    if out_path.exists():
        return "skipped"
    err_path = run_dir / "errors" / system / f"{doc_id}.json"
    client = OpenAICompatibleClient.from_env("AUTHOR")
    item_with_bounds = {**item, "min_words": args.min_words, "max_words": args.max_words}
    try:
        if system == "direct":
            tier = str(item.get("length_tier") or "16K").upper()
            max_tok = args.direct_max_tokens_32k if tier == "32K" else args.direct_max_tokens_16k
            rec = run_direct_statelong(
                item_with_bounds,
                client,
                max_output_tokens=max_tok,
                temperature=args.draft_temperature,
            )
        elif system == "chunked":
            cfg = FlowConfig(
                batch_size=args.batch_size,
                plan_max_output_tokens=args.plan_max_output_tokens,
                plan_retry_cap_tokens=max(8_192, args.plan_max_output_tokens * 2),
                generation_max_output_tokens=args.generation_max_output_tokens,
                review_max_output_tokens=args.review_max_output_tokens,
                repair_max_output_tokens=args.repair_max_output_tokens,
                max_singleton_retries=args.max_singleton_retries,
                draft_temperature=args.draft_temperature,
                use_contracts=False,
                use_review_repair=False,
                use_state_memory=False,
            )
            rec = run_chunked_statelong(
                item_with_bounds,
                client,
                cfg=cfg,
                checkpoint_path=run_dir / "checkpoints" / system / f"{doc_id}.json",
            )
        elif system in {"cfv2", "cfv2_no_state"}:
            cfg = FlowConfig(
                batch_size=args.batch_size,
                plan_max_output_tokens=args.plan_max_output_tokens,
                plan_retry_cap_tokens=max(8_192, args.plan_max_output_tokens * 2),
                generation_max_output_tokens=args.generation_max_output_tokens,
                review_max_output_tokens=args.review_max_output_tokens,
                repair_max_output_tokens=args.repair_max_output_tokens,
                max_singleton_retries=args.max_singleton_retries,
                draft_temperature=args.draft_temperature,
                use_contracts=True,
                use_review_repair=True,
                use_state_memory=(system == "cfv2"),
            )
            rec = run_cfv2_statelong(
                item_with_bounds,
                client,
                cfg=cfg,
                checkpoint_path=run_dir / "checkpoints" / system / f"{doc_id}.json",
            )
            rec["system"] = system
        else:
            cfg = StatefulFlowConfig(
                batch_size=args.batch_size,
                plan_max_output_tokens=args.plan_max_output_tokens,
                plan_retry_cap_tokens=max(8_192, args.plan_max_output_tokens * 2),
                generation_max_output_tokens=args.generation_max_output_tokens,
                review_max_output_tokens=args.review_max_output_tokens,
                repair_max_output_tokens=args.repair_max_output_tokens,
                max_singleton_retries=args.max_singleton_retries,
                draft_temperature=args.draft_temperature,
                use_contracts=True,
                use_review_repair=True,
                use_state_ledger=True,
            )
            rec = run_state_ledger_statelong(
                item_with_bounds,
                client,
                cfg=cfg,
                checkpoint_path=run_dir / "checkpoints" / system / f"{doc_id}.json",
            )
    except Exception as error:
        if not args.continue_on_error:
            raise
        write_json(
            err_path,
            {
                "id": doc_id,
                "system": system,
                "error_type": type(error).__name__,
                "error_message": str(error),
                "traceback": traceback.format_exc(),
                "completion_history": client.completion_history(),
                "updated_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        return "failed"

    write_json(out_path, rec)
    if err_path.exists():
        err_path.unlink()
    return "completed"


def main() -> None:
    args = build_parser().parse_args()
    if args.env_file:
        load_env(Path(args.env_file))
    if not (0 <= args.shard_index < args.num_shards):
        raise ValueError("shard-index must satisfy 0 <= shard_index < num_shards")

    all_items = load_prompts_jsonl(args.prompts)
    run_dir = Path(args.run_dir)
    if args.export_only:
        export_items = select_items(all_items, split=args.split, tiers=args.tiers, ids=args.ids, limit=args.limit)
        export_predictions(export_items, run_dir, args.systems)
        return

    selected = select_items(
        all_items,
        split=args.split,
        tiers=args.tiers,
        ids=args.ids,
        limit=args.limit,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
    )
    jobs = [(system, item) for item in selected for system in args.systems]
    total = len(jobs)
    done = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(generate_one, args, item, system): (system, item["id"])
            for system, item in jobs
        }
        for future in as_completed(futures):
            system, doc_id = futures[future]
            done += 1
            status = future.result()
            if status == "failed":
                failed += 1
            print(f"[{done}/{total}] {status}: {system} {doc_id}", flush=True)

    if args.num_shards == 1:
        export_predictions(selected, run_dir, args.systems)
    if failed:
        print(f"finished with {failed} failed job(s); see {run_dir / 'errors'}", flush=True)


if __name__ == "__main__":
    main()

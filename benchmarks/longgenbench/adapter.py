from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from contractflow.core import (
    DocumentContract,
    FlowConfig,
    compile_sparse_contract,
    run_contractflow,
)
from contractflow.llm import ChatModel, completion_history

from .dataset import (
    LongGenTask,
    assemble_document,
    task_record,
    task_word_range,
)


def _summarize_calls(calls: list[dict[str, Any]]) -> dict[str, Any]:
    prompt_toks = 0
    comp_toks = 0
    total_toks = 0
    elapsed = 0.0
    for item in calls:
        p = int(item.get("prompt_tokens") or 0)
        c = int(item.get("completion_tokens") or 0)
        t = int(item.get("total_tokens") or (p + c))
        prompt_toks += p
        comp_toks += c
        total_toks += t
        elapsed += float(item.get("elapsed_seconds") or 0.0)
    return {
        "calls": len(calls),
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "total_tokens": total_toks,
        "elapsed_seconds": round(elapsed, 4),
    }


def render_longgen_document(
    task: LongGenTask,
    unit_texts: dict[int, str],
) -> str:
    """Thin boundary renderer for official LongGenBench #*# output format."""
    sanitized = {
        index: re.sub(r"\s*#\*#\s*", " ", text).strip()
        for index, text in unit_texts.items()
    }
    return assemble_document(task, sanitized)


def compile_longgen_contract(
    task: LongGenTask,
    llm: ChatModel,
    *,
    max_output_tokens: int = 2_048,
    retry_cap_tokens: int = 8_192,
) -> DocumentContract:
    min_words, max_words = task_word_range(task)
    return compile_sparse_contract(
        task.prompt,
        llm,
        total_units=task.segment_count,
        unit_label=task.segment_type,
        min_words=min_words,
        max_words=max_words,
        max_output_tokens=max_output_tokens,
        retry_cap_tokens=retry_cap_tokens,
    )


def run_longgen_contractflow(
    task: LongGenTask,
    llm: ChatModel,
    *,
    config: FlowConfig | None = None,
    checkpoint_path: str | Path | None = None,
    review_llm: ChatModel | None = None,
    repair_llm: ChatModel | None = None,
    precompiled_contract: DocumentContract | None = None,
) -> dict[str, Any]:
    min_words, max_words = task_word_range(task)
    result = run_contractflow(
        task.prompt,
        llm,
        config=config,
        total_units=task.segment_count,
        unit_label=task.segment_type,
        min_words=min_words,
        max_words=max_words,
        precompiled_contract=precompiled_contract,
        checkpoint_path=checkpoint_path,
        review_llm=review_llm,
        repair_llm=repair_llm,
        renderer=lambda _contract, texts: render_longgen_document(task, texts),
    )
    meta = dict(result["metadata"])
    if (
        review_llm is not None
        and repair_llm is not None
        and len({id(llm), id(review_llm), id(repair_llm)}) == 3
    ):
        main_hist = completion_history(llm)
        compile_calls = [h for h in main_hist if h.get("response_format") == "json_object"]
        draft_calls = [h for h in main_hist if h.get("response_format") != "json_object"]
        meta["stage_token_breakdown"] = {
            "compile": _summarize_calls(compile_calls),
            "draft": _summarize_calls(draft_calls),
            "review": _summarize_calls(completion_history(review_llm)),
            "repair": _summarize_calls(completion_history(repair_llm)),
        }

    # Match LongGenBench generation record schema so eval.py works seamlessly.
    return {
        "task": task_record(task),
        "system": result["system"],
        "final_text": result["final_text"],
        "segments": [
            {"index": unit["index"], "text": unit["text"]}
            for unit in result["units"]
        ],
        "contracts": [
            {
                "index": unit["index"],
                "title": unit["title"],
                "required_events": unit["obligations"],
            }
            for unit in result["contract"]["units"]
        ],
        "contract": result["contract"],
        "metadata": meta,
    }

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from contractflow.llm import ChatModel, completion_history


LONGGEN_TYPES = ("Week", "Floor", "Menu Week", "Block")
LONGGEN_32K_TYPES = ("Day", "Floor", "Menu Day", "Block")


@dataclass
class LongGenTask:
    dataset_index: int
    prompt: str
    segment_type: str
    segment_count: int
    prefix: str
    minimum_words: int


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, list):
        raise ValueError("LongGenBench dataset must be a JSON list")
    return [dict(item) for item in value if isinstance(item, dict)]


def infer_segment_types(dataset: list[dict[str, Any]]) -> tuple[str, ...]:
    present = {str(item.get("type", "")) for item in dataset}
    has_32k_only = bool(present & {"Day", "Menu Day"})
    has_16k_only = bool(present & {"Week", "Menu Week"})
    if has_32k_only and not has_16k_only:
        return LONGGEN_32K_TYPES
    return LONGGEN_TYPES


def select_balanced_indices(
    dataset: list[dict[str, Any]],
    per_type: int,
    *,
    segment_types: Iterable[str] | None = None,
) -> list[int]:
    target_types = (
        tuple(segment_types)
        if segment_types is not None
        else infer_segment_types(dataset)
    )
    selected: list[int] = []
    counts = {name: 0 for name in target_types}
    for index, item in enumerate(dataset):
        segment_type = str(item.get("type", ""))
        if segment_type not in counts or counts[segment_type] >= per_type:
            continue
        selected.append(index)
        counts[segment_type] += 1
        if all(count == per_type for count in counts.values()):
            break
    missing = {name: per_type - count for name, count in counts.items() if count < per_type}
    if missing:
        raise ValueError(f"dataset does not contain the requested balanced sample: {missing}")
    return selected


def select_balanced_count(
    dataset: list[dict[str, Any]],
    total_count: int,
    *,
    segment_types: Iterable[str] | None = None,
) -> list[int]:
    """Select an exact total_count of tasks balanced round-robin across segment types."""
    if total_count <= 0:
        raise ValueError("total_count must be positive")
    target_types = (
        tuple(segment_types)
        if segment_types is not None
        else infer_segment_types(dataset)
    )
    by_type: dict[str, list[int]] = {name: [] for name in target_types}
    for index, item in enumerate(dataset):
        segment_type = str(item.get("type", ""))
        if segment_type in by_type:
            by_type[segment_type].append(index)

    picked: list[int] = []
    cursor = 0
    while len(picked) < total_count:
        added_in_round = False
        for name in target_types:
            if cursor < len(by_type[name]):
                picked.append(by_type[name][cursor])
                added_in_round = True
                if len(picked) >= total_count:
                    break
        if not added_in_round:
            break
        cursor += 1

    if len(picked) < total_count:
        raise ValueError(
            f"dataset only contains {len(picked)} matching items (< requested {total_count})"
        )
    return sorted(picked)


def parse_minimum_words(prompt: str) -> int:
    patterns = (
        r"each[^.\n]{0,100}?at least\s+(\d+)\s+words",
        r"each containing at least\s+(\d+)\s+words",
        r"each entry should be at least\s+(\d+)\s+words",
        r"between\s+(\d+)\s+and\s+\d+\s+words",
    )
    for pattern in patterns:
        match = re.search(pattern, prompt, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
    return 100


def task_from_dataset_item(dataset_index: int, item: dict[str, Any]) -> LongGenTask:
    prompt = str(item["prompt"])
    minimum_words = parse_minimum_words(prompt)
    return LongGenTask(
        dataset_index=dataset_index,
        prompt=prompt,
        segment_type=str(item["type"]),
        segment_count=int(item["number"]),
        prefix=str(item.get("prefix", "")),
        minimum_words=minimum_words,
    )


def task_word_range(
    task: LongGenTask,
    *,
    fallback_growth: float = 1.1,
    fallback_extra_words: int = 12,
) -> tuple[int, int]:
    maximum_patterns = (
        r"between\s+\d+\s+and\s+(\d+)\s+words",
        r"at least\s+\d+\s+but no more than\s+(\d+)\s+words",
        r"maximum of\s+(\d+)\s+words",
    )
    for pattern in maximum_patterns:
        match = re.search(pattern, task.prompt, flags=re.IGNORECASE)
        if match:
            return task.minimum_words, max(task.minimum_words, int(match.group(1)))
    fallback = max(
        task.minimum_words + fallback_extra_words,
        math.ceil(task.minimum_words * fallback_growth),
    )
    return task.minimum_words, fallback


def task_id(task: LongGenTask) -> str:
    slug = task.segment_type.lower().replace(" ", "_")
    return f"{task.dataset_index:04d}_{slug}"


def dataset_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def task_record(task: LongGenTask) -> dict[str, Any]:
    return {
        "dataset_index": task.dataset_index,
        "task_id": task_id(task),
        "type": task.segment_type,
        "segment_count": task.segment_count,
        "minimum_words": task.minimum_words,
        "prefix": task.prefix,
        "prompt_sha256": hashlib.sha256(task.prompt.encode("utf-8")).hexdigest(),
    }


def build_direct_prompt(task: LongGenTask) -> str:
    return task.prompt


def assemble_document(task: LongGenTask, segments: dict[int, str]) -> str:
    blocks = []
    for index in range(1, task.segment_count + 1):
        text = segments.get(index, "").strip()
        if not text:
            continue
        existing_marker = re.match(
            rf"^(?:#\*#|###)\s*{re.escape(task.segment_type)}\s+{index}\b",
            text,
            flags=re.IGNORECASE,
        )
        blocks.append(
            text
            if existing_marker
            else f"#*# {task.segment_type} {index}:\n{text}"
        )
    return "\n\n".join(blocks) + "\n\n*** finished ***"


def parse_document_blocks(
    text: str, segment_type: str, *, official_markers_only: bool = False
) -> dict[int, str]:
    escaped = re.escape(segment_type)
    if official_markers_only:
        marker = rf"#\*#[ \t]*{escaped}[ \t]+(\d+)\b[^:\r\n]*(?::[ \t]*|(?=\r?$))"
    else:
        marker = rf"(?:#\*#|###)\s*{escaped}\s+(\d+)[^:\n]*:\s*"
    matches = list(re.finditer(marker, text, flags=re.IGNORECASE | re.MULTILINE))
    if not matches and not official_markers_only:
        fallback = rf"(?:^|\n)\s*{escaped}\s+(\d+)[^:\n]*:\s*"
        matches = list(re.finditer(fallback, text, flags=re.IGNORECASE))
    result: dict[int, str] = {}
    for position, match in enumerate(matches):
        index = int(match.group(1))
        end = matches[position + 1].start() if position + 1 < len(matches) else len(text)
        block = text[match.end() : end]
        block = re.split(r"\*\*\*\s*finished", block, maxsplit=1, flags=re.IGNORECASE)[0].strip()
        if index not in result and block:
            result[index] = block
    return result


def word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", text))


def output_segments(output: dict[str, Any]) -> dict[int, str]:
    segments: dict[int, str] = {}
    for raw in output.get("segments", []):
        if not isinstance(raw, dict):
            continue
        try:
            index = int(raw.get("index"))
        except (TypeError, ValueError):
            continue
        text = str(raw.get("text", "")).strip()
        if text:
            segments[index] = text
    return segments


def run_direct(
    task: LongGenTask,
    llm: ChatModel,
    *,
    max_output_tokens: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    text = llm.complete(
        build_direct_prompt(task),
        system="Follow the user's long-form generation request exactly. Return only the requested document.",
        temperature=0.2,
        max_output_tokens=max_output_tokens,
    ).strip()
    blocks = parse_document_blocks(text, task.segment_type)
    return {
        "task": task_record(task),
        "system": "direct",
        "final_text": text,
        "segments": [{"index": index, "text": block} for index, block in sorted(blocks.items())],
        "metadata": {
            "elapsed_seconds": round(time.perf_counter() - started, 4),
            "model": llm.model,
            "completion_history": completion_history(llm),
        },
    }

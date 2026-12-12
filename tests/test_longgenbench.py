from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from benchmarks.longgenbench.dataset import (
    assemble_document,
    infer_segment_types,
    parse_document_blocks,
    parse_minimum_words,
    run_direct,
    select_balanced_count,
    select_balanced_indices,
    task_from_dataset_item,
    task_id,
    task_word_range,
)
from benchmarks.longgenbench.eval import (
    build_parser as build_eval_parser,
    export_official_files,
    format_official_summary_table,
)
from benchmarks.longgenbench.official_eval import (
    classify_response,
    completion_rate,
    evaluate_official_output,
    official_output_blocks,
    parse_blocks,
    summarize_official,
)


def test_longgenbench_dataset_selection_and_block_parsing() -> None:
    dataset_16k = [
        {"type": "Week", "number": 52, "prompt": "Each entry should be at least 120 words."},
        {"type": "Floor", "number": 50, "prompt": "Each floor between 80 and 120 words."},
        {"type": "Menu Week", "number": 52, "prompt": "Each containing at least 150 words."},
        {"type": "Block", "number": 100, "prompt": "Each block at least 60 words."},
        {"type": "Week", "number": 52, "prompt": "Each entry should be at least 120 words."},
    ]
    assert infer_segment_types(dataset_16k) == ("Week", "Floor", "Menu Week", "Block")
    assert select_balanced_indices(dataset_16k, 1) == [0, 1, 2, 3]
    assert select_balanced_count(dataset_16k, 5) == [0, 1, 2, 3, 4]

    dataset_32k = [
        {"type": "Day", "number": 365, "prompt": "Write 365 days."},
        {"type": "Floor", "number": 100, "prompt": "Write 100 floors."},
        {"type": "Menu Day", "number": 365, "prompt": "Write 365 menus."},
        {"type": "Block", "number": 361, "prompt": "Write 361 blocks."},
    ]
    assert infer_segment_types(dataset_32k) == ("Day", "Floor", "Menu Day", "Block")

    task = task_from_dataset_item(1, dataset_16k[1])
    assert task_id(task) == "0001_floor"
    assert parse_minimum_words(task.prompt) == 80
    assert task_word_range(task) == (80, 120)

    rendered = assemble_document(task, {1: "Lobby description.", 2: "Gym description."})
    assert rendered.endswith("*** finished ***")
    parsed = parse_document_blocks(rendered, "Floor")
    assert parsed == {1: "Lobby description.", 2: "Gym description."}


class _SeqLLM:
    def __init__(self, responses: list[str], model: str = "mock-llm") -> None:
        self._responses = list(responses)
        self.model = model
        self._history: list[dict[str, Any]] = []

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.0,
        response_format: str | None = None,
        max_output_tokens: int | None = None,
    ) -> str:
        out = self._responses.pop(0)
        self._history.append({"model": self.model, "finish_reason": "stop"})
        return out

    def completion_history(self) -> list[dict[str, Any]]:
        return list(self._history)


def test_longgenbench_official_eval_and_export(tmp_path: Path) -> None:
    item: dict[str, Any] = {
        "prompt": "Design a 3-floor building. Floor 2 has a gym. Each floor at least 20 words.",
        "type": "Floor",
        "number": 3,
        "prefix": "#*# Floor 1:",
        "checks_once": {"2": "gym"},
        "checks_range": {"2": "pool", "3": "pool"},
        "checks_periodic": {"3": "garden"},
    }
    task = task_from_dataset_item(0, item)
    gen_llm = _SeqLLM(
        [
            "#*# Floor 1:\nEntrance lobby.\n\n"
            "#*# Floor 2:\nModern gym and pool deck.\n\n"
            "#*# Floor 3:\nRooftop garden without water.\n\n*** finished ***"
        ]
    )
    gen = run_direct(task, gen_llm, max_output_tokens=512)
    assert len(gen["segments"]) == 3

    blocks = parse_blocks(official_output_blocks(gen["final_text"]), "Floor")
    assert completion_rate(blocks, 3) == 100.0
    assert classify_response("Yes.") == "yes"
    assert classify_response("No, absent.") == "no"

    judge = _SeqLLM(["yes", "yes", "no", "yes"])
    row = evaluate_official_output(item, gen, judge, temperature=0.0, max_output_tokens=50)
    assert row["status"] == "complete"
    assert row["results_once"] == {"2": "yes"}
    assert row["results_range"] == {"2": "yes", "3": "no"}
    assert row["results_periodic"] == {"3": "yes"}

    summary = summarize_official([row], model_name="direct")
    assert summary["Completion Rate"] == 100.0
    assert summary["Ratio Yes/Checks"] == 0.75
    table = format_official_summary_table({"systems": {"direct": summary}})
    assert "direct" in table

    run_dir = tmp_path / "run"
    gen_path = run_dir / "generations" / "direct" / f"{task_id(task)}.json"
    gen_path.parent.mkdir(parents=True, exist_ok=True)
    gen_path.write_text(json.dumps(gen), encoding="utf-8")
    exported = export_official_files(run_dir, [item], [0], ["direct"])
    assert exported["direct"].exists()

    eval_args = build_eval_parser().parse_args(
        ["--dataset", "d.json", "--run-dir", str(run_dir), "--systems", "direct", "--all"]
    )
    assert eval_args.judge_temperature == 0.0

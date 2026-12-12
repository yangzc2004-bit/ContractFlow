from __future__ import annotations

import json
from pathlib import Path

from contractflow.core import DocumentContract, FlowConfig, UnitContract
from benchmarks.statelong.run import (
    build_parser,
    export_predictions,
    extract_call_tokens,
    infer_section_spec,
    render_statelong_document,
    run_chunked_statelong,
    run_contractflow_statelong,
    run_direct_statelong,
    select_items,
)


def test_render_statelong_document_enforces_section_and_chapter_prefixes() -> None:
    contract = DocumentContract(
        global_brief="Test",
        global_invariants=[],
        unit_label="Section",
        total_units=3,
        rules=[],
        units=[
            UnitContract(index=1, title="The Ledger's Boundaries", min_words=50, max_words=100),
            UnitContract(index=2, title="Section 2: Already Prefixed", min_words=50, max_words=100),
            UnitContract(index=3, title="### Third Title", min_words=50, max_words=100),
        ],
    )
    rendered = render_statelong_document(
        contract,
        {
            1: "## Section 1: The Ledger's Boundaries\nBody one.",
            2: "Body two.",
            3: "Body three.",
        },
    )
    assert "## Section 1: The Ledger's Boundaries\n\nBody one." in rendered
    assert rendered.count("Section 1:") == 1
    assert "## Section 2: Already Prefixed\n\nBody two." in rendered
    assert "## Section 3: Third Title\n\nBody three." in rendered

    ch_contract = DocumentContract(
        global_brief="Novel",
        global_invariants=[],
        unit_label="Chapter",
        total_units=1,
        rules=[],
        units=[UnitContract(index=1, title="The House Rules", min_words=50, max_words=100)],
    )
    assert render_statelong_document(ch_contract, {1: "Opening scene."}) == "## Chapter 1: The House Rules\n\nOpening scene."


def test_select_items_sharding_and_token_extraction(tmp_path: Path) -> None:
    items = [
        {"id": f"SL-{i:03d}-16K", "length_tier": "16K", "expected_sections": 16, "section_label": "Section", "prompt": "P"}
        for i in range(1, 7)
    ]
    s0 = select_items(items, shard_index=0, num_shards=2)
    s1 = select_items(items, shard_index=1, num_shards=2)
    assert len(s0) == 3 and len(s1) == 3
    assert {x["id"] for x in s0} | {x["id"] for x in s1} == {x["id"] for x in items}
    assert infer_section_spec(items[0]) == (16, "Section")

    assert extract_call_tokens({"usage": {"prompt_tokens": 120, "completion_tokens": 80, "total_tokens": 200}}) == (120, 80, 200)
    assert extract_call_tokens({"prompt_tokens": 50, "completion_tokens": 25}) == (50, 25, 75)


def test_run_direct_chunked_cfv2_and_export_predictions(tmp_path: Path) -> None:
    class _MockLLM:
        model = "mock-qwen-9b"

        def __init__(self) -> None:
            self._hist: list[dict] = []
            self.prompts: list[str] = []

        def complete(
            self,
            prompt: str,
            *,
            system: str | None = None,
            temperature: float = 0.2,
            response_format: str | None = None,
            max_output_tokens: int | None = None,
        ) -> str:
            self.prompts.append(prompt)
            self._hist.append(
                {
                    "usage": {"prompt_tokens": 100, "completion_tokens": 60, "total_tokens": 160},
                    "finish_reason": "stop",
                }
            )
            if prompt.startswith("CONTRACTFLOW_SPARSE_CONTRACT_JSON"):
                return json.dumps(
                    {
                        "global_brief": "Gradient descent chapter.",
                        "total_units": 2,
                        "unit_label": "Section",
                        "unit_titles": {"1": "Notation", "2": "Optimizers"},
                        "global_invariants": ["Use eta."],
                        "rules": [{"scope": "single", "index": 1, "obligation": "Define eta."}],
                    }
                )
            if prompt.startswith("CONTRACTFLOW_DRAFT"):
                return (
                    "<<<UNIT 1>>>\n" + ("gradient descent eta notation " * 8) + "\n<<<END UNIT 1>>>\n"
                    "<<<UNIT 2>>>\n" + ("optimizer momentum table " * 8) + "\n<<<END UNIT 2>>>"
                )
            if prompt.startswith("CONTRACTFLOW_REVIEW_UNITS_JSON"):
                return json.dumps({"results": [{"index": 1, "passed": True, "missing_obligations": [], "issues": []}]})
            return "## Section 1: Notation\n\nDirect body.\n\n## Section 2: Optimizers\n\nDirect body 2."

        def completion_history(self) -> list[dict]:
            return list(self._hist)

    item = {
        "id": "SL-001-16K",
        "task_id": "SL-001",
        "length_tier": "16K",
        "genre": "Textbooks & Course Monographs",
        "expected_sections": 2,
        "section_label": "Section",
        "min_words": 20,
        "max_words": 60,
        "prompt": "Write 2 sections.",
    }
    d_rec = run_direct_statelong(item, _MockLLM(), max_output_tokens=20480)
    assert d_rec["truncated"] is False
    assert d_rec["metadata"]["token_summary"]["total_tokens"] == 160

    chunked_llm = _MockLLM()
    ch_rec = run_chunked_statelong(
        item,
        chunked_llm,
        cfg=FlowConfig(batch_size=2),
        checkpoint_path=tmp_path / "ckpt_chunked.json",
    )
    assert ch_rec["system"] == "chunked"
    assert "## Section 1\n\n" in ch_rec["response"]
    assert "## Section 2\n\n" in ch_rec["response"]
    assert ch_rec["metadata"]["token_summary"]["total_tokens"] == 160
    assert not any(p.startswith("CONTRACTFLOW_SPARSE_CONTRACT_JSON") for p in chunked_llm.prompts)
    assert not any(p.startswith("CONTRACTFLOW_REVIEW_UNITS_JSON") for p in chunked_llm.prompts)

    cf_rec = run_contractflow_statelong(
        item,
        _MockLLM(),
        cfg=FlowConfig(batch_size=2, use_contracts=True, use_review_repair=True),
        checkpoint_path=tmp_path / "ckpt.json",
    )
    assert "## Section 1: Notation\n\n" in cf_rec["response"]
    assert "## Section 2: Optimizers\n\n" in cf_rec["response"]
    assert cf_rec["metadata"]["token_summary"]["total_tokens"] == 480

    # Export predictions JSONL
    run_dir = tmp_path / "run"
    for sys_name, rec in [("direct", d_rec), ("chunked", ch_rec), ("contractflow", cf_rec)]:
        gpath = run_dir / "generations" / sys_name / f"{item['id']}.json"
        gpath.parent.mkdir(parents=True, exist_ok=True)
        gpath.write_text(json.dumps(rec), encoding="utf-8")

    export_predictions([item], run_dir, ["direct", "chunked", "contractflow"])
    cf_lines = (run_dir / "predictions" / "contractflow.jsonl").read_text(encoding="utf-8").splitlines()
    ch_lines = (run_dir / "predictions" / "chunked.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(cf_lines) == 1 and len(ch_lines) == 1
    assert json.loads(cf_lines[0])["id"] == "SL-001-16K"
    assert json.loads(ch_lines[0])["id"] == "SL-001-16K"

    args = build_parser().parse_args(
        ["--prompts", "p.jsonl", "--run-dir", "out", "--systems", "direct", "chunked", "contractflow_no_state", "contractflow", "--num-shards", "4", "--shard-index", "1"]
    )
    assert args.systems == ["direct", "chunked", "contractflow_no_state", "contractflow"]
    assert args.plan_max_output_tokens == 4096
    assert args.batch_size == 2

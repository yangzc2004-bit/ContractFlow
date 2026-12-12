from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from contractflow.core import DocumentContract, FlowConfig, UnitContract
from benchmarks.longbench_write.run import (
    extract_prompt_target_length,
    judge_one_quality,
    length_bin_name,
    official_count_words,
    official_length_score,
    parse_quality_scores,
    render_open_document,
    run_contractflow_lbw,
    run_direct_lbw,
    strip_contract_prefix,
    summarize_system,
    write_json,
)


class _FakeLLM:
    def __init__(self, responses: list[str], model: str = "fake-9b") -> None:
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
        max_output_tokens: int = 1024,
    ) -> str:
        if not self._responses:
            raise AssertionError("Unexpected extra LLM call")
        out = self._responses.pop(0)
        self._history.append(
            {
                "model": self.model,
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "total_tokens": 150,
                "finish_reason": "stop",
            }
        )
        return out

    def completion_history(self) -> list[dict[str, Any]]:
        return list(self._history)


def test_official_length_metrics() -> None:
    assert official_count_words("Hello world! 你好世界 123") == 6
    assert official_length_score(4000, 4000) == pytest.approx(100.0)
    assert official_length_score(4000, 2000) == pytest.approx(50.0)
    assert official_length_score(4000, 8000) == pytest.approx(66.6667, rel=1e-3)
    assert official_length_score(4000, 0) == 0.0
    assert length_bin_name(300) == "[0,500)"
    assert length_bin_name(1500) == "[500,2k)"
    assert length_bin_name(3000) == "[2k,4k)"
    assert length_bin_name(10000) == "[4k,20k)"


def test_extract_prompt_target_length_general_patterns() -> None:
    assert extract_prompt_target_length("Write a 4,000-word essay on climate.") == 4000
    assert extract_prompt_target_length("Please write 2k to 3k words.") == 2500
    assert extract_prompt_target_length("帮我写一篇五千字的中长篇科幻小说") == 5000
    assert extract_prompt_target_length("写一篇不少于1.5万字的行业研究报告") == 15000
    assert extract_prompt_target_length("Write a 50-page novel about a traveler.") == 10000
    assert extract_prompt_target_length("分两部分写，各写1000字") == 2000
    assert extract_prompt_target_length("创作五篇日记，每篇400字左右") == 2000
    assert extract_prompt_target_length("Write 5 sections, 500 words each.") == 2500
    assert extract_prompt_target_length("Write a short thank-you note.") is None


def test_strip_contract_prefix_and_render_open_document() -> None:
    stripped, had = strip_contract_prefix('<contract>\n{"total_units":4}\n</contract>\n\n# Title\nBody')
    assert had is True
    assert stripped == "# Title\nBody"
    plain, had2 = strip_contract_prefix("Plain prose")
    assert had2 is False
    assert plain == "Plain prose"

    contract = DocumentContract(
        global_brief="test",
        global_invariants=[],
        unit_label="Section",
        total_units=3,
        rules=[],
        units=[
            UnitContract(index=1, title="Origins of Steam", min_words=100, max_words=200),
            UnitContract(index=2, title="Section 2", min_words=100, max_words=200),
            UnitContract(index=3, title="Modern Legacy", min_words=100, max_words=200),
        ],
    )
    rendered = render_open_document(
        contract,
        {
            1: "Origins of Steam\n\nBody one.",
            2: "Body two without generic heading.",
            3: "## Modern Legacy\n\nBody three already headed.",
        },
    )
    assert "## Origins of Steam\n\nBody one." in rendered
    assert "## Section 2" not in rendered
    assert "Body two without generic heading." in rendered
    assert rendered.count("## Modern Legacy") == 1


def test_run_contractflow_lbw_below_and_above_threshold(tmp_path: Path) -> None:
    short_item = {"id": "lbw_000", "index": 0, "prompt": "Write a 200-word email.", "type": "Email", "length": 200}
    short_llm = _FakeLLM(["Hello there, " + "word " * 198])
    short_rec = run_contractflow_lbw(short_item, short_llm, cfg=FlowConfig(draft_temperature=0.5))
    assert short_rec["metadata"]["mode"] == "direct_below_threshold"
    assert short_rec["length_score"] > 95.0

    long_item = {"id": "lbw_080", "index": 80, "prompt": "Write a 2000-word essay on solar power.", "type": "Science", "length": 2000}
    contract_json = json.dumps(
        {
            "global_brief": "Solar power essay.",
            "total_units": 2,
            "unit_label": "Section",
            "unit_titles": {"1": "Photovoltaic Physics", "2": "Grid Integration"},
            "global_invariants": [],
            "rules": [],
            "state_watches": [],
        }
    )
    unit1 = " ".join(["solar"] * 950)
    unit2 = " ".join(["grid"] * 950)
    draft_out = f"<<<UNIT 1>>>\n{unit1}\n<<<END UNIT 1>>>\n\n<<<UNIT 2>>>\n{unit2}\n<<<END UNIT 2>>>"
    long_llm = _FakeLLM([contract_json, draft_out])
    long_rec = run_contractflow_lbw(
        long_item,
        long_llm,
        cfg=FlowConfig(batch_size=2, draft_temperature=0.5, use_review_repair=False),
        checkpoint_path=tmp_path / "ckpt.json",
    )
    assert long_rec["metadata"]["mode"] == "contractflow_open"
    assert long_rec["response_length"] >= 1900
    assert long_rec["length_score"] > 95.0
    assert "## Photovoltaic Physics" in long_rec["response"]
    assert "## Grid Integration" in long_rec["response"]


def test_judge_and_summarize(tmp_path: Path) -> None:
    item = {"id": "lbw_001", "index": 1, "prompt": "Write 300 words.", "type": "Essay", "length": 300}
    direct_llm = _FakeLLM(["<contract>{}</contract>\n\n" + " ".join(["essay"] * 300)])
    gen = run_direct_lbw(item, direct_llm, max_output_tokens=1024, temperature=0.5, strip_prefix=True)
    assert gen["metadata"]["stripped_contract_prefix"] is True
    assert gen["response_length"] == 300

    judge_payload = json.dumps(
        {
            "Analysis": "Clear and accurate.",
            "Relevance": 5,
            "Accuracy": 5,
            "Coherence": 4,
            "Clarity": 4,
            "Breadth and Depth": 4,
            "Reading Experience": 5,
        }
    )
    assert parse_quality_scores(judge_payload) is not None
    judge_llm = _FakeLLM([judge_payload], model="Llama-3.3-70B-Instruct")
    jrec = judge_one_quality(gen, judge_llm, temperature=0.0)
    assert jrec["quality_score"] == pytest.approx(87.5)

    write_json(tmp_path / "generations" / "direct" / "lbw_001.json", gen)
    write_json(tmp_path / "judgements" / "direct" / "lbw_001.json", jrec)
    summary = summarize_system([item], tmp_path, "direct")
    assert summary["bins"]["Overall"]["S_l"] == pytest.approx(100.0)
    assert summary["bins"]["Overall"]["S_q"] == pytest.approx(87.5)
    assert summary["bins"]["Overall"]["S_bar"] == pytest.approx(93.75)


def test_calibrate_open_contract_preserves_valid_structure_and_avoids_overfragmentation() -> None:
    from benchmarks.longbench_write.run import calibrate_open_contract

    # 5-act 10,000-char play (2,000/act <= 2,500) must NOT be forcibly split into 10 units
    five_act_json = json.dumps(
        {
            "global_brief": "五幕青春校园喜剧剧本。",
            "total_units": 5,
            "unit_label": "幕",
            "unit_titles": {str(i): f"第{i}幕" for i in range(1, 6)},
            "global_invariants": ["保持口语化风格"],
            "rules": [],
            "state_watches": [],
        }
    )
    play_llm = _FakeLLM([five_act_json])
    play_contract = calibrate_open_contract(
        "写一部10000字的五幕青春校园喜剧剧本。",
        play_llm,
        target_length=10_000,
        cfg=FlowConfig(),
    )
    assert len(play_contract.units) == 5
    assert len(play_llm.completion_history()) == 1
    assert play_contract.units[0].min_words == 1700
    assert play_contract.units[0].max_words == 2100

    # Over-fragmented 12 units for a 2,000-char essay (166 < 350) recompiles down to ~2-3 units
    fragmented_json = json.dumps(
        {
            "global_brief": "个人权益保护心得体会。",
            "total_units": 12,
            "unit_label": "节",
            "unit_titles": {},
            "global_invariants": [],
            "rules": [],
            "state_watches": [],
        }
    )
    compact_json = json.dumps(
        {
            "global_brief": "个人权益保护心得体会。",
            "total_units": 2,
            "unit_label": "部分",
            "unit_titles": {"1": "问题与经历", "2": "思考与建议"},
            "global_invariants": [],
            "rules": [],
            "state_watches": [],
        }
    )
    essay_llm = _FakeLLM([fragmented_json, compact_json])
    essay_contract = calibrate_open_contract(
        "写一篇不少于2000字的寒假维权心得体会。",
        essay_llm,
        target_length=2_000,
        cfg=FlowConfig(),
    )
    assert len(essay_contract.units) == 2
    assert len(essay_llm.completion_history()) == 2
    assert essay_contract.units[0].min_words == 850
    assert essay_contract.units[0].max_words == 1050


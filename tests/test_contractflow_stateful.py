from __future__ import annotations

import json
from pathlib import Path

from learnbyai_research.contractflow_stateful import (
    LOSSLESS_COMPILER_RULE,
    StatefulFlowConfig,
    build_stateful_sparse_contract_prompt,
    run_contractflow_stateful,
)
from learnbyai_research.state_ledger import DeltaStateLedger


class ScriptedChatModel:
    """Minimal deterministic ChatModel double recording all prompts in order."""

    def __init__(self, handler):
        self.model = "mock-stateful-model"
        self._handler = handler
        self.prompts: list[str] = []

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.0,
        response_format: str | None = None,
        max_output_tokens: int = 1024,
    ) -> str:
        self.prompts.append(prompt)
        return self._handler(prompt, len(self.prompts))


def test_delta_state_ledger_add_revise_deprecate_and_cap() -> None:
    ledger = DeltaStateLedger()
    c1 = ledger.apply_delta(
        {
            "add": [
                {"unit": 1, "category": "decision", "statement": "Policy A applies to all sites."},
                {"unit": 1, "category": "decision", "statement": "Policy A applies to all sites."},  # duplicate
                {"unit": 1, "category": "entity", "statement": "Site X uses standard intake."},
                {"unit": 1, "category": "rule", "statement": "Archive originals read-only."},
            ]
        },
        default_unit=1,
        max_adds_per_window=2,
    )
    # Cap of 2 checks the first 2 raw items: item 1 added, item 2 deduped -> 1 added
    assert c1 == {"added": 1, "revised": 0, "deprecated": 0}

    c2 = ledger.apply_delta(
        {
            "add": [
                {"unit": 2, "category": "entity", "statement": "Site X uses standard intake."},
                {"unit": 2, "category": "rule", "statement": "Archive originals read-only."},
            ]
        },
        default_unit=2,
        max_adds_per_window=6,
    )
    assert c2 == {"added": 2, "revised": 0, "deprecated": 0}

    # Evidence-gated revise rejects missing reason
    c_reject = ledger.apply_delta(
        {"revise": [{"target_id": "S1", "unit": 5, "reason": "", "statement": "Silent override"}]},
        default_unit=5,
    )
    assert c_reject["revised"] == 0
    assert ledger.entries[0]["statement"] == "Policy A applies to all sites."

    # Valid revise + deprecate
    c3 = ledger.apply_delta(
        {
            "revise": [
                {
                    "target_id": "S1",
                    "unit": 6,
                    "reason": "Formal bulletin updates Site X only",
                    "statement": "Policy A applies to all sites except Site X, which uses Policy B.",
                }
            ],
            "deprecate": [
                {"target_id": "S2", "unit": 6, "reason": "Superseded by Policy B for Site X"}
            ],
        },
        default_unit=6,
    )
    assert c3 == {"added": 0, "revised": 1, "deprecated": 1}
    assert len(ledger.entries[0]["history"]) == 1
    assert ledger.entries[1]["status"] == "deprecated"

    rendered = ledger.render(max_chars=2000)
    assert "[S1] (Unit 1, revised Unit 6, decision)" in rendered
    assert "DEPRECATED / SUPERSEDED" in rendered
    assert "[S2] (deprecated at Unit 6)" in rendered

    # Round-trip serialization
    restored = DeltaStateLedger.from_dict(ledger.to_dict())
    assert restored.to_dict() == ledger.to_dict()


def test_delta_state_ledger_priority_rendering_under_budget() -> None:
    ledger = DeltaStateLedger()
    ledger.apply_delta(
        {
            "add": [
                {"unit": 1, "category": "progress", "statement": "Intro progress " + ("x" * 200)},
                {"unit": 2, "category": "decision", "statement": "Core binding choice A."},
                {"unit": 3, "category": "entity", "statement": "Entity detail " + ("y" * 200)},
                {"unit": 4, "category": "progress", "statement": "Mid progress " + ("z" * 200)},
            ]
        },
        default_unit=1,
        max_adds_per_window=6,
    )
    ledger.apply_delta(
        {
            "revise": [
                {
                    "target_id": "S2",
                    "unit": 5,
                    "reason": "Scoped amendment",
                    "statement": "Core binding choice A (amended at Unit 5).",
                }
            ]
        },
        default_unit=5,
    )
    rendered = ledger.render(max_chars=650)
    assert len(rendered) <= 750
    assert "Core binding choice A (amended at Unit 5)." in rendered


def test_stateful_compiler_prompt_includes_lossless_rule() -> None:
    prompt = build_stateful_sparse_contract_prompt(
        "Write a four-section handbook with concrete rules.",
        total_units=4,
        unit_label="Section",
    )
    assert LOSSLESS_COMPILER_RULE in prompt
    assert "CONTRACTFLOW_SPARSE_CONTRACT_JSON" in prompt


def test_run_contractflow_stateful_end_to_end_and_post_repair_commit(tmp_path: Path) -> None:
    commit_prompts: list[str] = []
    draft_prompts: list[str] = []
    review_prompts: list[str] = []

    def _handler(prompt: str, _call_idx: int) -> str:
        if prompt.startswith("CONTRACTFLOW_SPARSE_CONTRACT_JSON"):
            return json.dumps(
                {
                    "global_brief": "Write a two-section policy guide.",
                    "total_units": 2,
                    "unit_label": "Section",
                    "unit_titles": {"1": "Opening Policy", "2": "Follow-Up"},
                    "global_invariants": ["Write in clear English."],
                    "rules": [
                        {"scope": "single", "index": 1, "obligation": "Commit to Mode Alpha."},
                        {"scope": "single", "index": 2, "obligation": "Apply the committed mode."},
                    ],
                }
            )
        if prompt.startswith("CONTRACTFLOW_DRAFT_SINGLE_UNIT"):
            draft_prompts.append(prompt)
            if "Write ONLY unit 1" in prompt:
                return " ".join(["initial", "hedged", "draft"] * 8)
            return " ".join(["section", "two", "follows", "mode", "alpha"] * 6)
        if prompt.startswith("CONTRACTFLOW_REVIEW_UNITS_JSON"):
            review_prompts.append(prompt)
            if '"index": 1' in prompt:
                return json.dumps(
                    {
                        "results": [
                            {
                                "index": 1,
                                "passed": False,
                                "missing_obligations": ["Commit to Mode Alpha."],
                                "issues": ["Hedged without committing clearly"],
                            }
                        ]
                    }
                )
            return json.dumps(
                {"results": [{"index": 2, "passed": True, "missing_obligations": [], "issues": []}]}
            )
        if prompt.startswith("CONTRACTFLOW_REPAIR_SINGLE_UNIT"):
            return " ".join(["repaired", "unit", "commits", "decisively", "to", "Mode", "Alpha"] * 5)
        if prompt.startswith("CONTRACTFLOW_STATE_LEDGER_DELTA_JSON"):
            commit_prompts.append(prompt)
            if "Section 1" in prompt:
                return json.dumps(
                    {
                        "add": [
                            {
                                "unit": 1,
                                "category": "decision",
                                "statement": "Committed mode is Mode Alpha.",
                            }
                        ],
                        "revise": [],
                        "deprecate": [],
                    }
                )
            return json.dumps({"add": [], "revise": [], "deprecate": []})
        raise AssertionError(f"Unexpected prompt: {prompt[:80]}")

    llm = ScriptedChatModel(_handler)
    ckpt = tmp_path / "stateful.ckpt.json"
    cfg = StatefulFlowConfig(batch_size=1, use_state_ledger=True)
    result = run_contractflow_stateful(
        "Write a two-section policy guide.",
        llm,
        config=cfg,
        total_units=2,
        unit_label="Section",
        min_words=20,
        max_words=60,
        checkpoint_path=ckpt,
    )

    assert result["system"] == "contractflow_v2_state_ledger"
    assert len(result["units"]) == 2
    assert result["metadata"]["ledger_entries"] == 1
    assert result["metadata"]["ledger_active_entries"] == 1

    # Post-repair invariant: State Commit for Unit 1 saw the REPAIRED prose, not the rejected draft
    assert "repaired unit commits decisively to Mode Alpha" in commit_prompts[0]
    assert "initial hedged draft" not in commit_prompts[0]

    # Propagation invariant: Unit 2 Draft & Review both received [S1] in ESTABLISHED_STATE
    assert "[S1] (Unit 1, decision) Committed mode is Mode Alpha." in draft_prompts[1]
    assert "[S1] (Unit 1, decision) Committed mode is Mode Alpha." in review_prompts[1]

    # Resume invariant: running again with the same checkpoint makes zero LLM calls
    llm_resume = ScriptedChatModel(lambda p, i: (_ for _ in ()).throw(AssertionError("should not call")))
    resumed = run_contractflow_stateful(
        "Write a two-section policy guide.",
        llm_resume,
        config=cfg,
        total_units=2,
        unit_label="Section",
        min_words=20,
        max_words=60,
        checkpoint_path=ckpt,
    )
    assert resumed["metadata"]["resumed_from_checkpoint"] is True
    assert resumed["final_text"] == result["final_text"]
    assert resumed["state_ledger"] == result["state_ledger"]


def test_use_state_ledger_false_and_constrained_only_commit() -> None:
    def _make_handler():
        def _handler(prompt: str, _idx: int) -> str:
            if prompt.startswith("CONTRACTFLOW_SPARSE_CONTRACT_JSON"):
                return json.dumps(
                    {
                        "global_brief": "Two-section guide.",
                        "total_units": 2,
                        "unit_label": "Section",
                        "unit_titles": {},
                        "global_invariants": [],
                        "rules": [
                            {"scope": "single", "index": 1, "obligation": "Set rule R1."}
                        ],
                    }
                )
            if prompt.startswith("CONTRACTFLOW_DRAFT_SINGLE_UNIT"):
                return " ".join(["coherent", "section", "prose", "with", "rule", "R1"] * 5)
            if prompt.startswith("CONTRACTFLOW_REVIEW_UNITS_JSON"):
                return json.dumps(
                    {"results": [{"index": 1, "passed": True, "missing_obligations": [], "issues": []}]}
                )
            if prompt.startswith("CONTRACTFLOW_STATE_LEDGER_DELTA_JSON"):
                return json.dumps({"add": [], "revise": [], "deprecate": []})
            raise AssertionError(f"Unexpected prompt: {prompt[:80]}")

        return _handler

    # 1. use_state_ledger=False -> 0 state commit calls
    llm_off = ScriptedChatModel(_make_handler())
    res_off = run_contractflow_stateful(
        "Two-section guide.",
        llm_off,
        config=StatefulFlowConfig(batch_size=1, use_state_ledger=False),
        total_units=2,
        unit_label="Section",
        min_words=20,
        max_words=60,
    )
    assert res_off["system"] == "contractflow_v2"
    assert res_off["metadata"]["state_commit_records"] == []
    assert not any(p.startswith("CONTRACTFLOW_STATE_LEDGER_DELTA_JSON") for p in llm_off.prompts)

    # 2. commit_constrained_windows_only=True -> only window 0 (unit 1) commits, window 1 skipped
    llm_sparse = ScriptedChatModel(_make_handler())
    res_sparse = run_contractflow_stateful(
        "Two-section guide.",
        llm_sparse,
        config=StatefulFlowConfig(
            batch_size=1,
            use_state_ledger=True,
            commit_constrained_windows_only=True,
        ),
        total_units=2,
        unit_label="Section",
        min_words=20,
        max_words=60,
    )
    assert len(res_sparse["metadata"]["state_commit_records"]) == 1
    assert res_sparse["metadata"]["state_commit_records"][0]["units"] == [1]


def test_select_balanced_count_10_across_four_types() -> None:
    from learnbyai_research.longgenbench import select_balanced_count

    dataset = []
    for t in ("Week", "Floor", "Menu Week", "Block"):
        for k in range(100):
            dataset.append({"type": t, "number": 4, "prompt": f"{t} {k}", "prefix": ""})

    indices = select_balanced_count(dataset, 10)
    assert len(indices) == 10
    assert indices == [0, 1, 2, 100, 101, 102, 200, 201, 300, 301]


def test_run_longgen_stateful_and_cli_parser() -> None:
    from learnbyai_research.longgenbench import LongGenTask
    from learnbyai_research.longgenbench_v2 import run_longgen_stateful
    from scripts.eval_longgenbench import build_parser as build_eval_parser
    from scripts.run_longgenbench import build_parser as build_run_parser

    run_args = build_run_parser().parse_args(
        [
            "--dataset",
            "dummy.json",
            "--run-dir",
            "dummy_out",
            "--systems",
            "v2_contractflow",
            "v2_state_ledger",
            "--num-tasks",
            "10",
        ]
    )
    assert run_args.systems == ["v2_contractflow", "v2_state_ledger"]
    assert run_args.num_tasks == 10
    assert run_args.plan_max_output_tokens is None

    eval_args = build_eval_parser().parse_args(
        [
            "--dataset",
            "dummy.json",
            "--run-dir",
            "dummy_out",
            "--systems",
            "v2_contractflow",
            "v2_state_ledger",
            "--num-tasks",
            "10",
        ]
    )
    assert eval_args.num_tasks == 10

    def _mk_client():
        hist: list[dict] = []

        class _Client:
            model = "mock-9b"

            def complete(
                self,
                prompt: str,
                *,
                system: str | None = None,
                temperature: float = 0.0,
                response_format: str | None = None,
                max_output_tokens: int = 1024,
            ) -> str:
                hist.append(
                    {
                        "prompt_tokens": 100,
                        "completion_tokens": 50,
                        "total_tokens": 150,
                        "elapsed_seconds": 0.1,
                        "response_format": response_format,
                    }
                )
                if prompt.startswith("CONTRACTFLOW_SPARSE_CONTRACT_JSON"):
                    return json.dumps(
                        {
                            "global_brief": "Write 2 floors.",
                            "total_units": 2,
                            "unit_label": "Floor",
                            "unit_titles": {},
                            "global_invariants": [],
                            "rules": [
                                {"scope": "single", "index": 1, "obligation": "Include gym."}
                            ],
                        }
                    )
                if prompt.startswith("CONTRACTFLOW_DRAFT"):
                    return "<<<UNIT 1>>>\n" + ("floor one gym " * 8) + "\n<<<END UNIT 1>>>\n<<<UNIT 2>>>\n" + ("floor two lounge " * 8) + "\n<<<END UNIT 2>>>"
                if prompt.startswith("CONTRACTFLOW_REVIEW_UNITS_JSON"):
                    return json.dumps(
                        {"results": [{"index": 1, "passed": True, "missing_obligations": [], "issues": []}]}
                    )
                if prompt.startswith("CONTRACTFLOW_STATE_LEDGER_DELTA_JSON"):
                    return json.dumps(
                        {
                            "add": [{"unit": 1, "category": "entity", "statement": "Floor 1 has a gym."}],
                            "revise": [],
                            "deprecate": [],
                        }
                    )
                raise AssertionError(prompt[:60])

            def completion_history(self):
                return list(hist)

        return _Client()

    task = LongGenTask(
        dataset_index=100,
        prompt="Write 2 floors, each at least 20 words. Floor 1 has a gym.",
        segment_type="Floor",
        segment_count=2,
        prefix="Building Plan:\n",
        minimum_words=20,
    )
    out = run_longgen_stateful(
        task,
        _mk_client(),
        config=StatefulFlowConfig(batch_size=2, use_state_ledger=True),
        review_llm=_mk_client(),
        repair_llm=_mk_client(),
        state_llm=_mk_client(),
    )
    assert "#*#" in out["final_text"]
    assert out["state_ledger"]["entries"][0]["statement"] == "Floor 1 has a gym."
    bd = out["metadata"]["stage_token_breakdown"]
    assert bd["compile"]["calls"] == 1
    assert bd["draft"]["calls"] == 1
    assert bd["review"]["calls"] == 1
    assert bd["repair"]["calls"] == 0
    assert bd["state_commit"]["calls"] == 1

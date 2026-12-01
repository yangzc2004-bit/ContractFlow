"""Stateful ContractFlow (StateLedger v2): incremental state-ledger extension.

Preserves ContractFlow v2's core 4-stage pipeline unchanged:
  1. Sparse Contract Compile (with lossless per-unit constraint preservation)
  2. Context-Isolated Window Drafting (reading static contract + ESTABLISHED_STATE)
  3. Sparse Review & Localized Repair (checking obligations + ESTABLISHED_STATE)
  4. Post-Repair State Commit (extracting a bounded JSON delta into DeltaStateLedger)

This module is strictly additive and leaves `contractflow_v2.py` untouched.
"""
from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .contractflow_v2 import (
    DocumentContract,
    FlowConfig,
    UnitContract,
    _chunked,
    _complete_json_resilient,
    _contract_from_dict,
    _length_retry_floor,
    _parse_review_payload,
    _rolling_state,
    build_sparse_contract_prompt,
    build_unconstrained_contract,
    check_structural_issues,
    draft_token_budget,
    effective_batch_size,
    parse_singleton_unit,
    parse_sparse_contract_payload,
    parse_unit_batch,
    render_markdown_document,
    repair_token_budget,
    review_token_budget,
    word_count,
)
from .llm import ChatModel, completion_history
from .state_ledger import DeltaStateLedger, build_state_commit_prompt

CONTRACTFLOW_STATEFUL_VERSION = "2.1-state-ledger"

LOSSLESS_COMPILER_RULE = (
    '- Preserve every explicit concrete prerequisite, starting condition, required choice, exception, '
    'table/schema requirement, numerical/date constraint, and required sub-item from USER_REQUEST intact '
    'inside the assigned unit\'s "obligation" in "rules" (use "global_invariants" ONLY for broad '
    'document-wide style, tone, or language constraints); never over-compress concrete requirements '
    'into vague one-line summaries.'
)


@dataclass
class StatefulFlowConfig(FlowConfig):
    """Configuration for Stateful ContractFlow (extends FlowConfig without breaking defaults)."""

    plan_max_output_tokens: int = 4_096
    use_state_ledger: bool = True
    state_ledger_max_chars: int = 5_000
    state_update_max_output_tokens: int = 1_280
    max_ledger_adds_per_window: int = 6
    commit_constrained_windows_only: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.state_ledger_max_chars < 256:
            raise ValueError("state_ledger_max_chars must be at least 256")
        if self.max_ledger_adds_per_window < 0:
            raise ValueError("max_ledger_adds_per_window must be non-negative")


def stateful_system_name(
    use_contracts: bool,
    use_review_repair: bool,
    use_state_ledger: bool,
) -> str:
    if use_contracts and use_review_repair and use_state_ledger:
        return "contractflow_v2_state_ledger"
    if use_contracts and use_review_repair:
        return "contractflow_v2"
    if use_contracts and use_state_ledger:
        return "contractflow_v2_state_ledger_no_review"
    if use_state_ledger:
        return "state_ledger_no_contract"
    if use_contracts:
        return "no_review_repair"
    if use_review_repair:
        return "no_contract"
    return "neither"


# ---------------------------------------------------------------------------
# Sparse Compiler with Lossless Per-Unit Constraint Preservation
# ---------------------------------------------------------------------------

def build_stateful_sparse_contract_prompt(
    prompt: str,
    *,
    total_units: int | None = None,
    unit_label: str | None = None,
) -> str:
    """Extend CFv2's sparse compiler prompt with one lossless per-unit preservation rule."""
    base_prompt = build_sparse_contract_prompt(
        prompt, total_units=total_units, unit_label=unit_label
    )
    anchor = '- Keep each "obligation" concrete, faithful to USER_REQUEST, and free of invented details.'
    if anchor in base_prompt:
        return base_prompt.replace(anchor, anchor + "\n" + LOSSLESS_COMPILER_RULE, 1)
    return base_prompt + "\n" + LOSSLESS_COMPILER_RULE


def compile_sparse_contract_stateful(
    prompt: str,
    llm: ChatModel,
    *,
    total_units: int | None = None,
    unit_label: str | None = None,
    min_words: int = 100,
    max_words: int = 120,
    max_output_tokens: int = 4_096,
    retry_cap_tokens: int = 8_192,
) -> DocumentContract:
    """Compile a sparse declarative contract while preserving concrete per-unit requirements."""
    compiler_prompt = build_stateful_sparse_contract_prompt(
        prompt, total_units=total_units, unit_label=unit_label
    )
    payload = _complete_json_resilient(
        llm,
        compiler_prompt,
        system="You are a precise declarative contract compiler. Return valid JSON only.",
        temperature=0.0,
        max_output_tokens=max_output_tokens,
        retry_cap_tokens=retry_cap_tokens,
    )
    return parse_sparse_contract_payload(
        payload,
        fallback_prompt=prompt,
        total_units=total_units,
        unit_label=unit_label,
        min_words=min_words,
        max_words=max_words,
    )


# ---------------------------------------------------------------------------
# State-Aware Draft, Review, and Repair Prompts
# ---------------------------------------------------------------------------

def build_stateful_window_draft_prompt(
    contract: DocumentContract,
    window: list[UnitContract],
    rolling_state: str,
    established_state: str,
    *,
    use_contracts: bool = True,
) -> str:
    if len(window) == 1:
        return build_stateful_singleton_draft_prompt(
            contract,
            window[0],
            rolling_state,
            established_state,
            use_contracts=use_contracts,
        )

    indices = [unit.index for unit in window]
    min_w = window[0].min_words
    max_w = window[0].max_words
    invariants_block = (
        "\n".join(f"- {inv}" for inv in contract.global_invariants)
        if use_contracts and contract.global_invariants
        else "- Keep content concrete, coherent, and varied."
    )
    unit_specs = [
        {
            "index": unit.index,
            "title": unit.title,
            **({"obligations": unit.obligations} if use_contracts else {}),
        }
        for unit in window
    ]
    example_idx = indices[0]
    state_block = (
        f"\nESTABLISHED_STATE (binding facts, decisions, and active rules already committed in earlier units):\n"
        f"{established_state}\n"
        if established_state
        else ""
    )
    state_req = (
        "- Strictly obey all active entries in ESTABLISHED_STATE: never contradict, silently reverse, "
        "or reuse anything marked DEPRECATED in ESTABLISHED_STATE, and apply any scoped revisions or "
        "conditions faithfully.\n"
        if established_state
        else ""
    )
    return f"""CONTRACTFLOW_DRAFT_UNITS

Write ONLY the requested units: {indices} (out of {contract.total_units} total {contract.unit_label} units).
Do not write any earlier or later unit.

GLOBAL_BRIEF:
{contract.global_brief}

GLOBAL_INVARIANTS:
{invariants_block}
{state_block}
ROLLING_STATE (recent context for continuity):
{rolling_state or "(start of document)"}

REQUIREMENTS:
- Output every requested index exactly once.
- Write all prose strictly in the same language as GLOBAL_BRIEF.
- Each unit must stay strictly within {min_w} to {max_w} words (or individual characters, not words or tokens, for non-space-delimited scripts such as CJK) of final reader-facing prose; do NOT exceed {max_w}.
- Fulfill every listed obligation naturally and completely in its assigned unit: whenever an obligation requires making an explicit choice, stating a clear rule/premise, or outputting a specific table/item, state it plainly without vague hedging or unrequested extra caveats.
- Treat GLOBAL_INVARIANTS as silent background guidelines; NEVER quote, echo, or recite invariant wording (such as disclaimers or rule statements) verbatim in the prose.
{state_req}- Vary phrasing, structure, and concrete details across units; do not copy boilerplate sentences verbatim from previous units.
- Do not include wrapper markdown headings, horizontal rules (`---` / `===`), or benchmark markers inside the prose.
- Wrap each unit in exact tags, replacing {example_idx} with each requested index:

<<<UNIT {example_idx}>>>
unit prose
<<<END UNIT {example_idx}>>>

UNITS_TO_WRITE_JSON:
{json.dumps(unit_specs, ensure_ascii=False)}
"""


def build_stateful_singleton_draft_prompt(
    contract: DocumentContract,
    unit: UnitContract,
    rolling_state: str,
    established_state: str,
    *,
    use_contracts: bool = True,
    shortfall_note: str = "",
) -> str:
    invariants_block = (
        "\n".join(f"- {inv}" for inv in contract.global_invariants)
        if use_contracts and contract.global_invariants
        else "- Keep content concrete, coherent, and varied."
    )
    obligations_block = (
        "\n".join(f"- {item}" for item in unit.obligations)
        if use_contracts and unit.obligations
        else "- Ordinary coherent content consistent with GLOBAL_BRIEF."
    )
    note_section = f"\nRECOVERY_NOTE:\n{shortfall_note}\n" if shortfall_note else ""
    state_block = (
        f"\nESTABLISHED_STATE (binding facts, decisions, and active rules already committed in earlier units):\n"
        f"{established_state}\n"
        if established_state
        else ""
    )
    state_req = (
        "- Strictly obey all active entries in ESTABLISHED_STATE: never contradict, silently reverse, "
        "or reuse anything marked DEPRECATED in ESTABLISHED_STATE.\n"
        if established_state
        else ""
    )
    return f"""CONTRACTFLOW_DRAFT_SINGLE_UNIT

Write ONLY unit {unit.index} ({unit.title}) out of {contract.total_units}.

GLOBAL_BRIEF:
{contract.global_brief}

GLOBAL_INVARIANTS:
{invariants_block}
{state_block}
ROLLING_STATE (recent context for continuity):
{rolling_state or "(start of document)"}

UNIT_OBLIGATIONS (must be clearly included):
{obligations_block}
{note_section}
REQUIREMENTS:
- Write strictly in the same language as GLOBAL_BRIEF.
- Stay strictly within {unit.min_words} to {unit.max_words} words (or individual characters, not words or tokens, for non-space-delimited scripts such as CJK) of final reader-facing prose; do NOT exceed {unit.max_words}.
- Fulfill every listed obligation completely; whenever an obligation requires an explicit choice, rule, premise, or table/item, state it plainly without vague hedging or unrequested extra caveats.
- Treat GLOBAL_INVARIANTS as silent background guidelines; NEVER quote, echo, or recite invariant wording (such as disclaimers or rule statements) verbatim in the prose.
{state_req}- Vary phrasing and concrete details; do not copy boilerplate sentences verbatim from previous units.
- Return ONLY the prose for unit {unit.index}. Do NOT add wrapper tags, headings, horizontal rules, or commentary.
"""


def build_stateful_window_review_prompt(
    contract: DocumentContract,
    targets: list[UnitContract],
    unit_texts: dict[int, str],
    established_state: str,
    *,
    use_contracts: bool = True,
) -> str:
    state_block = (
        f"\nESTABLISHED_STATE:\n{established_state}\n"
        if established_state
        else ""
    )
    state_rule = (
        "Also check for any direct contradiction with active entries in ESTABLISHED_STATE "
        "(or reuse of DEPRECATED entries), unless the unit's own obligations explicitly instruct "
        "introducing a revision/update. If a contradiction occurs, cite the entry ID (such as `[S1]`) in `issues`.\n"
        if established_state
        else ""
    )
    if not use_contracts:
        items = [
            {
                "index": unit.index,
                "title": unit.title,
                "text": unit_texts.get(unit.index, ""),
            }
            for unit in targets
        ]
        return f"""CONTRACTFLOW_REVIEW_UNITS_JSON

Check each unit below against ALL requirements in USER_REQUEST that apply to that specific unit index or range.
{state_rule}Return one result object for EVERY unit in UNITS_JSON.
Only mark `"passed": false` when a unit clearly misses a requirement or contradicts an active ESTABLISHED_STATE entry.
Accept clear paraphrases. Do not fail a unit for minor style preferences or intentional literary nuance.

Return valid JSON only:
{{
  "results": [
    {{"index": 1, "passed": true, "missing_obligations": [], "issues": []}}
  ]
}}

USER_REQUEST:
{contract.global_brief}
{state_block}
UNITS_JSON:
{json.dumps(items, ensure_ascii=False)}
"""

    items = [
        {
            "index": unit.index,
            "title": unit.title,
            "obligations": unit.obligations,
            "text": unit_texts.get(unit.index, ""),
        }
        for unit in targets
    ]
    return f"""CONTRACTFLOW_REVIEW_UNITS_JSON

Check whether each unit clearly fulfills every listed obligation in its `obligations` field AND remains consistent with ESTABLISHED_STATE.
Treat each unit's `obligations` list as authoritative: verify whether the unit's text satisfies every listed obligation completely. Never question, recalculate, or reject an assigned obligation, and never ask to remove content that fulfills a listed obligation.
Specifically for obligations that explicitly require making a choice, stating a concrete rule/premise, or outputting specific details/tables/columns, mark `"passed": false` if the text hedges with unrequested qualifiers (e.g., "in most cases", "depending on..."), explains options without clearly committing to one, or omits any required sub-detail or structural element.
{state_rule}Accept clear paraphrases. Do not fail a unit for minor style preferences, harmless extra detail, or ordinary stylistic nuance outside explicit choice/rule obligations.

Return valid JSON only:
{{
  "results": [
    {{"index": 1, "passed": true, "missing_obligations": [], "issues": []}}
  ]
}}

GLOBAL_BRIEF:
{contract.global_brief}
{state_block}
UNITS_JSON:
{json.dumps(items, ensure_ascii=False)}
"""


def build_stateful_unit_repair_prompt(
    contract: DocumentContract,
    targets: list[UnitContract],
    unit_texts: dict[int, str],
    issues: dict[int, dict[str, Any]],
    established_state: str,
    *,
    use_contracts: bool = True,
) -> str:
    state_block = (
        f"\nESTABLISHED_STATE (binding facts, decisions, and active rules from earlier units):\n"
        f"{established_state}\n"
        if established_state
        else ""
    )
    state_req = (
        "- Strictly align with all active entries in ESTABLISHED_STATE and resolve any contradiction cited in DIAGNOSED_ISSUES.\n"
        if established_state
        else ""
    )

    if len(targets) == 1:
        unit = targets[0]
        issue = issues.get(unit.index, {})
        if not use_contracts:
            return f"""CONTRACTFLOW_REPAIR_SINGLE_UNIT

Rewrite unit {unit.index} ({unit.title}) to fix every listed issue while preserving valid details.

USER_REQUEST:
{contract.global_brief}
{state_block}
CURRENT_TEXT:
{unit_texts.get(unit.index, "")}

DIAGNOSED_ISSUES:
{json.dumps(issue, ensure_ascii=False)}

REQUIREMENTS:
- Write strictly in the same language as USER_REQUEST.
- Write {unit.min_words} to {unit.max_words} words (or individual characters, not words or tokens, for non-space-delimited scripts such as CJK) of final reader-facing prose.
{state_req}- Resolve every issue in DIAGNOSED_ISSUES.
- Return ONLY the revised prose for unit {unit.index}. Do NOT add wrapper tags, headings, horizontal rules, or commentary.
"""

        return f"""CONTRACTFLOW_REPAIR_SINGLE_UNIT

Rewrite unit {unit.index} ({unit.title}) to fix every listed issue while preserving valid details.

GLOBAL_BRIEF:
{contract.global_brief}
{state_block}
UNIT_OBLIGATIONS:
{json.dumps(unit.obligations, ensure_ascii=False)}

CURRENT_TEXT:
{unit_texts.get(unit.index, "")}

DIAGNOSED_ISSUES:
{json.dumps(issue, ensure_ascii=False)}

REQUIREMENTS:
- Write strictly in the same language as GLOBAL_BRIEF.
- Write {unit.min_words} to {unit.max_words} words (or individual characters, not words or tokens, for non-space-delimited scripts such as CJK) of final reader-facing prose.
- Treat UNIT_OBLIGATIONS as authoritative: clearly and completely satisfy every listed obligation (stating required choices, rules, premises, details, or tables plainly without vague hedging or unrequested caveats) and NEVER remove or omit any listed obligation even if DIAGNOSED_ISSUES questions it.
{state_req}- Return ONLY the revised prose for unit {unit.index}. Do NOT add wrapper tags, headings, horizontal rules, or commentary.
"""

    indices = [unit.index for unit in targets]
    min_w = targets[0].min_words
    max_w = targets[0].max_words
    example_idx = indices[0]
    items = [
        {
            "index": unit.index,
            "title": unit.title,
            **({"obligations": unit.obligations} if use_contracts else {}),
            "current_text": unit_texts.get(unit.index, ""),
            "issues": issues.get(unit.index, {}),
        }
        for unit in targets
    ]
    return f"""CONTRACTFLOW_REPAIR_UNITS

Rewrite ONLY units {indices} to resolve every listed issue, satisfy every listed obligation completely without vague hedging, and remain strictly consistent with ESTABLISHED_STATE.
Treat each unit's `obligations` list as authoritative: clearly satisfy every listed obligation and NEVER remove or omit any listed obligation even if `issues` questions it.
Write strictly in the same language as GLOBAL_BRIEF. Each revised unit must contain {min_w} to {max_w} words (or individual characters, not words or tokens, for non-space-delimited scripts such as CJK) of reader-facing prose.

Use exact tags:
<<<UNIT {example_idx}>>>
revised prose
<<<END UNIT {example_idx}>>>

GLOBAL_BRIEF:
{contract.global_brief}
{state_block}
FAILING_UNITS_JSON:
{json.dumps(items, ensure_ascii=False)}
"""


# ---------------------------------------------------------------------------
# Checkpoint Helpers (Prompt-Hash Guarded + State Ledger Persistence)
# ---------------------------------------------------------------------------

def _load_stateful_checkpoint(
    checkpoint_path: str | Path | None,
    prompt_hash: str,
) -> dict[str, Any] | None:
    if not checkpoint_path:
        return None
    path = Path(checkpoint_path)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("prompt_hash") != prompt_hash:
        return None
    if "contract" not in payload:
        return None
    return payload


def _write_stateful_checkpoint(
    checkpoint_path: str | Path | None,
    *,
    prompt_hash: str,
    contract: DocumentContract,
    unit_texts: dict[int, str],
    completed_windows: set[int],
    window_records: list[dict[str, Any]],
    review_records: list[dict[str, Any]],
    repair_records: list[dict[str, Any]],
    state_commit_records: list[dict[str, Any]],
    ledger: DeltaStateLedger,
    stage: str,
) -> None:
    if not checkpoint_path:
        return
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "pipeline_version": CONTRACTFLOW_STATEFUL_VERSION,
        "prompt_hash": prompt_hash,
        "stage": stage,
        "contract": contract.to_dict(),
        "unit_texts": {str(k): v for k, v in sorted(unit_texts.items())},
        "completed_windows": sorted(completed_windows),
        "window_records": window_records,
        "review_records": review_records,
        "repair_records": repair_records,
        "state_commit_records": state_commit_records,
        "state_ledger": ledger.to_dict(),
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# Stateful Flow Execution Engine
# ---------------------------------------------------------------------------

def _draft_window_stateful(
    contract: DocumentContract,
    window: list[UnitContract],
    llm: ChatModel,
    *,
    unit_texts: dict[int, str],
    rolling_state: str,
    established_state: str,
    cfg: StatefulFlowConfig,
) -> dict[str, Any]:
    pending: list[list[UnitContract]] = [
        [unit for unit in window if unit.index not in unit_texts]
    ]
    pending = [batch for batch in pending if batch]
    singleton_attempts: dict[int, int] = {}
    calls = 0
    recovered_indices: list[int] = []

    while pending:
        batch = pending.pop(0)
        calls += 1
        max_w = max(u.max_words for u in batch)
        budget = draft_token_budget(len(batch), max_w, cfg.generation_max_output_tokens)
        local_state = _rolling_state(unit_texts, max_chars=cfg.rolling_state_chars) or rolling_state

        if len(batch) == 1:
            unit = batch[0]
            prior = unit_texts.get(unit.index, "")
            shortfall = (
                f"Previous draft was too short ({word_count(prior)} words); expand cleanly to {unit.min_words}-{unit.max_words} words."
                if prior
                else ""
            )
            prompt = build_stateful_singleton_draft_prompt(
                contract,
                unit,
                local_state,
                established_state,
                use_contracts=cfg.use_contracts,
                shortfall_note=shortfall,
            )
            raw = llm.complete(
                prompt,
                system="Return only clean final prose for the requested unit.",
                temperature=cfg.draft_temperature,
                max_output_tokens=budget,
            )
            text = parse_singleton_unit(raw, unit, unit_label=contract.unit_label)
            parsed = {unit.index: text} if text else {}
        else:
            prompt = build_stateful_window_draft_prompt(
                contract,
                batch,
                local_state,
                established_state,
                use_contracts=cfg.use_contracts,
            )
            raw = llm.complete(
                prompt,
                system="Return only clean tagged units.",
                temperature=cfg.draft_temperature,
                max_output_tokens=budget,
            )
            parsed = parse_unit_batch(batch, raw, unit_label=contract.unit_label)

        for unit in batch:
            candidate = parsed.get(unit.index, "").strip()
            if candidate and word_count(candidate) >= word_count(unit_texts.get(unit.index, "")):
                unit_texts[unit.index] = candidate

        missing_or_short: list[UnitContract] = []
        for unit in batch:
            current = unit_texts.get(unit.index, "")
            floor = _length_retry_floor(unit.min_words, cfg.length_retry_ratio)
            if not current or word_count(current) < floor:
                missing_or_short.append(unit)

        if not missing_or_short:
            continue

        if len(batch) > 1:
            if len(missing_or_short) == 1:
                pending.insert(0, missing_or_short)
            else:
                mid = max(1, len(missing_or_short) // 2)
                pending.insert(0, missing_or_short[mid:])
                pending.insert(0, missing_or_short[:mid])
        else:
            unit = missing_or_short[0]
            attempts = singleton_attempts.get(unit.index, 0) + 1
            singleton_attempts[unit.index] = attempts
            if attempts <= cfg.max_singleton_retries:
                recovered_indices.append(unit.index)
                pending.insert(0, [unit])

    return {
        "calls": calls,
        "recovered_indices": recovered_indices,
        "words": {u.index: word_count(unit_texts.get(u.index, "")) for u in window},
    }


def _review_units_stateful(
    contract: DocumentContract,
    targets: list[UnitContract],
    unit_texts: dict[int, str],
    established_state: str,
    reviewer: ChatModel,
    *,
    review_cap_tokens: int,
    use_contracts: bool = True,
) -> dict[int, dict[str, Any]]:
    results: dict[int, dict[str, Any]] = {}
    pending: list[list[UnitContract]] = [list(targets)]
    while pending:
        batch = pending.pop(0)
        budget = review_token_budget(len(batch), review_cap_tokens)
        payload = _complete_json_resilient(
            reviewer,
            build_stateful_window_review_prompt(
                contract,
                batch,
                unit_texts,
                established_state,
                use_contracts=use_contracts,
            ),
            system="You are a strict compliance and consistency reviewer. Return valid JSON only.",
            temperature=0.0,
            max_output_tokens=budget,
            retry_cap_tokens=max(review_cap_tokens, budget),
        )
        parsed = _parse_review_payload(payload)
        missing: list[UnitContract] = []
        for unit in batch:
            if unit.index in parsed:
                results[unit.index] = parsed[unit.index]
            else:
                missing.append(unit)
        if missing and len(batch) > 1:
            mid = max(1, len(missing) // 2)
            pending.insert(0, missing[mid:])
            pending.insert(0, missing[:mid])
    return results


def _repair_units_stateful(
    contract: DocumentContract,
    failing: list[UnitContract],
    unit_texts: dict[int, str],
    issues: dict[int, dict[str, Any]],
    established_state: str,
    repairer: ChatModel,
    *,
    cfg: StatefulFlowConfig,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    max_w = max(u.max_words for u in failing)
    budget = repair_token_budget(len(failing), max_w, cfg.repair_max_output_tokens)

    if len(failing) == 1:
        unit = failing[0]
        raw = repairer.complete(
            build_stateful_unit_repair_prompt(
                contract,
                [unit],
                unit_texts,
                issues,
                established_state,
                use_contracts=cfg.use_contracts,
            ),
            system="Return only clean revised prose for the requested unit.",
            temperature=0.1,
            max_output_tokens=budget,
        )
        text = parse_singleton_unit(raw, unit, unit_label=contract.unit_label)
        repaired = {unit.index: text} if text else {}
    else:
        raw = repairer.complete(
            build_stateful_unit_repair_prompt(
                contract,
                failing,
                unit_texts,
                issues,
                established_state,
                use_contracts=cfg.use_contracts,
            ),
            system="Return only clean tagged revised units.",
            temperature=0.1,
            max_output_tokens=budget,
        )
        repaired = parse_unit_batch(failing, raw, unit_label=contract.unit_label)

    for unit in failing:
        before = unit_texts.get(unit.index, "")
        candidate = repaired.get(unit.index, "").strip()
        floor = _length_retry_floor(unit.min_words, cfg.length_retry_ratio)
        accepted = bool(candidate) and (
            word_count(candidate) >= floor or word_count(candidate) >= word_count(before)
        )
        if accepted:
            unit_texts[unit.index] = candidate
        records.append(
            {
                "index": unit.index,
                "accepted": accepted,
                "before_words": word_count(before),
                "after_words": word_count(unit_texts.get(unit.index, "")),
            }
        )
    return records


def _commit_window_state(
    contract: DocumentContract,
    ledger: DeltaStateLedger,
    completed_units: list[UnitContract],
    unit_texts: dict[int, str],
    state_llm: ChatModel,
    *,
    cfg: StatefulFlowConfig,
) -> dict[str, Any]:
    rendered = ledger.render(max_chars=cfg.state_ledger_max_chars)
    prompt = build_state_commit_prompt(
        contract,
        rendered,
        completed_units,
        unit_texts,
        max_adds_per_window=cfg.max_ledger_adds_per_window,
    )
    delta = _complete_json_resilient(
        state_llm,
        prompt,
        system="You maintain a concise, high-signal document state ledger. Return valid JSON only.",
        temperature=0.0,
        max_output_tokens=cfg.state_update_max_output_tokens,
        retry_cap_tokens=max(2_048, cfg.state_update_max_output_tokens),
    )
    default_unit = completed_units[-1].index if completed_units else 1
    counts = ledger.apply_delta(
        delta,
        default_unit=default_unit,
        max_adds_per_window=cfg.max_ledger_adds_per_window,
    )
    return {
        "units": [u.index for u in completed_units],
        **counts,
        "total_entries": len(ledger.entries),
        "active_entries": sum(1 for e in ledger.entries if e.get("status") == "active"),
    }


def run_contractflow_stateful(
    prompt: str,
    llm: ChatModel,
    *,
    config: StatefulFlowConfig | None = None,
    total_units: int | None = None,
    unit_label: str | None = None,
    min_words: int = 100,
    max_words: int = 120,
    precompiled_contract: DocumentContract | None = None,
    checkpoint_path: str | Path | None = None,
    review_llm: ChatModel | None = None,
    repair_llm: ChatModel | None = None,
    state_llm: ChatModel | None = None,
    renderer: Callable[[DocumentContract, dict[int, str]], str] | None = None,
) -> dict[str, Any]:
    """Run Stateful ContractFlow (static sparse contract + dynamic DeltaStateLedger)."""
    started = time.perf_counter()
    cfg = config or StatefulFlowConfig()
    reviewer = review_llm or llm
    repairer = repair_llm or llm
    committer = state_llm or llm
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()

    checkpoint = _load_stateful_checkpoint(checkpoint_path, prompt_hash)
    if checkpoint is not None:
        contract = _contract_from_dict(checkpoint["contract"])
        unit_texts = {
            int(k): str(v)
            for k, v in checkpoint.get("unit_texts", {}).items()
            if str(v).strip()
        }
        completed_windows = set(int(i) for i in checkpoint.get("completed_windows", []))
        window_records = list(checkpoint.get("window_records", []))
        review_records = list(checkpoint.get("review_records", []))
        repair_records = list(checkpoint.get("repair_records", []))
        state_commit_records = list(checkpoint.get("state_commit_records", []))
        ledger = DeltaStateLedger.from_dict(checkpoint.get("state_ledger"))
    else:
        if precompiled_contract is not None:
            contract = precompiled_contract
        elif cfg.use_contracts:
            contract = compile_sparse_contract_stateful(
                prompt,
                llm,
                total_units=total_units,
                unit_label=unit_label,
                min_words=min_words,
                max_words=max_words,
                max_output_tokens=cfg.plan_max_output_tokens,
                retry_cap_tokens=cfg.plan_retry_cap_tokens,
            )
        else:
            if total_units is None or unit_label is None:
                raise ValueError("total_units and unit_label are required when use_contracts=False")
            contract = build_unconstrained_contract(
                prompt,
                total_units=total_units,
                unit_label=unit_label,
                min_words=min_words,
                max_words=max_words,
            )
        unit_texts = {}
        completed_windows = set()
        window_records = []
        review_records = []
        repair_records = []
        state_commit_records = []
        ledger = DeltaStateLedger()
        _write_stateful_checkpoint(
            checkpoint_path,
            prompt_hash=prompt_hash,
            contract=contract,
            unit_texts=unit_texts,
            completed_windows=completed_windows,
            window_records=window_records,
            review_records=review_records,
            repair_records=repair_records,
            state_commit_records=state_commit_records,
            ledger=ledger,
            stage="compiled",
        )

    unit_max_words = max((unit.max_words for unit in contract.units), default=max_words)
    eff_batch = effective_batch_size(
        cfg.batch_size, unit_max_words, cfg.generation_max_output_tokens
    )
    windows = [list(w) for w in _chunked(contract.units, eff_batch)]

    for window_idx, window in enumerate(windows):
        if window_idx in completed_windows:
            continue

        rolling_state = _rolling_state(unit_texts, max_chars=cfg.rolling_state_chars)
        established_state = (
            ledger.render(max_chars=cfg.state_ledger_max_chars)
            if cfg.use_state_ledger
            else ""
        )

        # 1. Context-isolated window draft
        window_draft_log = _draft_window_stateful(
            contract,
            window,
            llm,
            unit_texts=unit_texts,
            rolling_state=rolling_state,
            established_state=established_state,
            cfg=cfg,
        )
        window_records.append(
            {
                "window_index": window_idx,
                "indices": [u.index for u in window],
                **window_draft_log,
            }
        )

        # 2. Sparse review + 3. Localized repair
        if cfg.use_review_repair:
            review_targets = (
                [u for u in window if u.obligations and u.index in unit_texts]
                if cfg.use_contracts
                else [u for u in window if u.index in unit_texts]
            )
            if review_targets:
                batch_review = _review_units_stateful(
                    contract,
                    review_targets,
                    unit_texts,
                    established_state,
                    reviewer,
                    review_cap_tokens=cfg.review_max_output_tokens,
                    use_contracts=cfg.use_contracts,
                )
                failing: list[UnitContract] = []
                failing_issues: dict[int, dict[str, Any]] = {}
                for unit in review_targets:
                    rec = batch_review.get(unit.index)
                    if rec is None:
                        rec = (
                            {
                                "passed": False,
                                "missing_obligations": list(unit.obligations),
                                "issues": ["review result missing"],
                            }
                            if cfg.use_contracts
                            else {
                                "passed": True,
                                "missing_obligations": [],
                                "issues": ["review result omitted"],
                            }
                        )
                    review_records.append({"index": unit.index, **rec})
                    if not rec["passed"]:
                        failing.append(unit)
                        failing_issues[unit.index] = rec

                if failing:
                    repairs = _repair_units_stateful(
                        contract,
                        failing,
                        unit_texts,
                        failing_issues,
                        established_state,
                        repairer,
                        cfg=cfg,
                    )
                    repair_records.extend(repairs)

        # 4. Post-repair State Commit (strictly after Review & Repair)
        if cfg.use_state_ledger:
            should_commit = (
                not cfg.commit_constrained_windows_only
                or any(bool(u.obligations) for u in window)
            )
            if should_commit:
                commit_rec = _commit_window_state(
                    contract,
                    ledger,
                    window,
                    unit_texts,
                    committer,
                    cfg=cfg,
                )
                state_commit_records.append({"window_index": window_idx, **commit_rec})

        completed_windows.add(window_idx)
        _write_stateful_checkpoint(
            checkpoint_path,
            prompt_hash=prompt_hash,
            contract=contract,
            unit_texts=unit_texts,
            completed_windows=completed_windows,
            window_records=window_records,
            review_records=review_records,
            repair_records=repair_records,
            state_commit_records=state_commit_records,
            ledger=ledger,
            stage=f"window_{window_idx + 1}_of_{len(windows)}",
        )

    final_structural_issues = check_structural_issues(contract.units, unit_texts)
    render_fn = renderer or render_markdown_document
    final_text = render_fn(contract, unit_texts)

    seen_clients = {id(llm)}
    all_history = list(completion_history(llm))
    for client in (reviewer, repairer, committer):
        if id(client) not in seen_clients:
            seen_clients.add(id(client))
            all_history.extend(completion_history(client))

    return {
        "system": stateful_system_name(
            cfg.use_contracts, cfg.use_review_repair, cfg.use_state_ledger
        ),
        "final_text": final_text,
        "units": [
            {
                "index": unit.index,
                "title": unit.title,
                "text": unit_texts[unit.index],
                "words": word_count(unit_texts[unit.index]),
            }
            for unit in contract.units
            if unit.index in unit_texts
        ],
        "contract": contract.to_dict(),
        "state_ledger": ledger.to_dict(),
        "metadata": {
            "elapsed_seconds": round(time.perf_counter() - started, 4),
            "model": llm.model,
            "pipeline_version": CONTRACTFLOW_STATEFUL_VERSION,
            "requested_batch_size": cfg.batch_size,
            "effective_batch_size": eff_batch,
            "length_retry_ratio": cfg.length_retry_ratio,
            "use_contracts": cfg.use_contracts,
            "use_review_repair": cfg.use_review_repair,
            "use_state_ledger": cfg.use_state_ledger,
            "compiler_mode": contract.compiler_mode,
            "rule_count": len(contract.rules),
            "constrained_unit_count": sum(bool(u.obligations) for u in contract.units),
            "ledger_entries": len(ledger.entries),
            "ledger_active_entries": sum(
                1 for e in ledger.entries if e.get("status") == "active"
            ),
            "window_records": window_records,
            "review_results": review_records,
            "repair_records": repair_records,
            "state_commit_records": state_commit_records,
            "final_structural_issues": final_structural_issues,
            "completion_history": all_history,
            "resumed_from_checkpoint": checkpoint is not None,
        },
    }

"""Domain-agnostic incremental state ledger for long-form ContractFlow generation.

Tracks durable commitments established during segmented drafting via a bounded,
append-only + evidence-gated revise/deprecate data structure managed in Python.
The static document contract remains immutable; the state ledger records concrete
facts, resolved choices, entity attributes, rules, and explicit revisions that
subsequent windows read for cross-section consistency.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .contractflow_v2 import DocumentContract, UnitContract

VALID_LEDGER_CATEGORIES = ("decision", "entity", "rule", "progress")
_VALID_CATEGORY_SET = set(VALID_LEDGER_CATEGORIES)


@dataclass
class DeltaStateLedger:
    """Append-only + evidence-gated revise/deprecate ledger of durable document state."""

    entries: list[dict[str, Any]] = field(default_factory=list)
    next_id: int = 1

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "DeltaStateLedger":
        if not isinstance(data, dict):
            return cls()
        entries = [dict(e) for e in data.get("entries", []) if isinstance(e, dict)]
        raw_next = data.get("next_id", len(entries) + 1)
        try:
            next_id = int(raw_next)
        except (TypeError, ValueError):
            next_id = len(entries) + 1
        return cls(entries=entries, next_id=max(next_id, len(entries) + 1))

    def to_dict(self) -> dict[str, Any]:
        return {
            "next_id": self.next_id,
            "entries": [dict(e) for e in self.entries],
        }

    def _find(self, target_id: str) -> dict[str, Any] | None:
        tid = str(target_id or "").strip().upper()
        for entry in self.entries:
            if str(entry.get("id", "")).upper() == tid:
                return entry
        return None

    @staticmethod
    def _norm(text: str) -> str:
        return re.sub(r"\s+", " ", str(text or "")).strip().lower()

    def apply_delta(
        self,
        delta: dict[str, Any],
        *,
        default_unit: int,
        max_adds_per_window: int = 6,
    ) -> dict[str, int]:
        """Deterministically apply a validated JSON delta (`add`, `revise`, `deprecate`)."""
        counts = {"added": 0, "revised": 0, "deprecated": 0}
        if not isinstance(delta, dict):
            return counts

        # 1. Evidence-gated deprecations (require non-empty reason)
        for item in delta.get("deprecate", []) or []:
            if not isinstance(item, dict):
                continue
            entry = self._find(item.get("target_id", ""))
            reason = re.sub(r"\s+", " ", str(item.get("reason") or "")).strip()
            if not entry or entry.get("status") == "deprecated" or not reason:
                continue
            try:
                unit = int(item.get("unit") or default_unit)
            except (TypeError, ValueError):
                unit = default_unit
            entry["status"] = "deprecated"
            entry["deprecated_unit"] = unit
            entry["deprecated_reason"] = reason
            counts["deprecated"] += 1

        # 2. Evidence-gated revisions (require non-empty statement and reason; preserve history)
        for item in delta.get("revise", []) or []:
            if not isinstance(item, dict):
                continue
            entry = self._find(item.get("target_id", ""))
            new_stmt = re.sub(r"\s+", " ", str(item.get("statement") or "")).strip()
            reason = re.sub(r"\s+", " ", str(item.get("reason") or "")).strip()
            if not entry or not new_stmt or not reason:
                continue
            try:
                unit = int(item.get("unit") or default_unit)
            except (TypeError, ValueError):
                unit = default_unit
            history = list(entry.get("history") or [])
            history.append(
                {
                    "previous_statement": entry.get("statement", ""),
                    "updated_at_unit": unit,
                    "reason": reason,
                }
            )
            entry["statement"] = new_stmt
            entry["last_updated_unit"] = unit
            entry["status"] = "active"
            entry["history"] = history
            counts["revised"] += 1

        # 3. High-signal additions (deduplicated against active entries and capped per window)
        existing_active = {
            self._norm(e.get("statement", ""))
            for e in self.entries
            if e.get("status") == "active"
        }
        cap = max(0, int(max_adds_per_window))
        raw_adds = delta.get("add", []) or []
        for item in raw_adds[:cap]:
            if not isinstance(item, dict):
                continue
            stmt = re.sub(r"\s+", " ", str(item.get("statement") or "")).strip()
            if not stmt:
                continue
            norm = self._norm(stmt)
            if norm in existing_active:
                continue
            cat = str(item.get("category") or "decision").strip().lower()
            if cat not in _VALID_CATEGORY_SET:
                cat = "decision"
            try:
                unit = int(item.get("unit") or default_unit)
            except (TypeError, ValueError):
                unit = default_unit
            entry_id = f"S{self.next_id}"
            self.next_id += 1
            self.entries.append(
                {
                    "id": entry_id,
                    "unit": unit,
                    "last_updated_unit": unit,
                    "category": cat,
                    "statement": stmt,
                    "status": "active",
                    "history": [],
                }
            )
            existing_active.add(norm)
            counts["added"] += 1

        return counts

    def render(self, *, max_chars: int = 5_000) -> str:
        """Render a bounded, priority-aware read-only state block for downstream prompts."""
        active = [e for e in self.entries if e.get("status") == "active"]
        deprecated = [e for e in self.entries if e.get("status") == "deprecated"]
        if not active and not deprecated:
            return "(none yet — start of document)"

        def _fmt_active(e: dict[str, Any]) -> str:
            unit_tag = f"Unit {e['unit']}"
            if e.get("last_updated_unit") and e["last_updated_unit"] != e["unit"]:
                unit_tag += f", revised Unit {e['last_updated_unit']}"
            return f"- [{e['id']}] ({unit_tag}, {e['category']}) {e['statement']}"

        def _fmt_dep(e: dict[str, Any]) -> str:
            reason = e.get("deprecated_reason") or "superseded"
            dep_u = e.get("deprecated_unit") or e.get("last_updated_unit") or e["unit"]
            return f"- [{e['id']}] (deprecated at Unit {dep_u}) {e['statement']} — {reason}"

        all_lines = [(e, _fmt_active(e)) for e in active]
        total_active_chars = sum(len(line) + 1 for _, line in all_lines)
        active_budget = max(256, max_chars - 350)

        if total_active_chars <= active_budget:
            chosen_lines = [line for _, line in all_lines]
        else:
            def _priority(e: dict[str, Any]) -> tuple[int, int]:
                is_revised = 0 if e.get("history") else 1
                cat_rank = {"decision": 0, "rule": 1, "entity": 2, "progress": 3}.get(
                    str(e.get("category", "")), 4
                )
                return (is_revised, cat_rank)

            ranked = sorted(
                all_lines,
                key=lambda pair: (_priority(pair[0]), int(pair[0].get("unit", 0))),
            )
            kept_ids: set[str] = set()
            used_budget = 0
            for e, line in ranked:
                if used_budget + len(line) + 1 > active_budget and kept_ids:
                    continue
                kept_ids.add(e["id"])
                used_budget += len(line) + 1
            chosen_lines = [line for e, line in all_lines if e["id"] in kept_ids]

        out_lines: list[str] = []
        used = 0
        if chosen_lines:
            header = "ACTIVE ESTABLISHED FACTS & DECISIONS:"
            out_lines.append(header)
            used += len(header) + 1
            for line in chosen_lines:
                out_lines.append(line)
                used += len(line) + 1

        dep_lines = [_fmt_dep(e) for e in deprecated]
        if dep_lines and used < max_chars - 120:
            header = "\nDEPRECATED / SUPERSEDED (do not reuse):"
            out_lines.append(header)
            used += len(header) + 1
            for line in dep_lines:
                if used + len(line) + 1 > max_chars:
                    break
                out_lines.append(line)
                used += len(line) + 1

        return "\n".join(out_lines)


def build_state_commit_prompt(
    contract: DocumentContract,
    rendered_ledger: str,
    completed_units: list[UnitContract],
    unit_texts: dict[int, str],
    *,
    max_adds_per_window: int = 6,
) -> str:
    """Build a domain-agnostic JSON delta extraction prompt for finalized window units."""
    new_units_blob = "\n\n".join(
        f"=== {contract.unit_label} {u.index} ({u.title}) ===\n{unit_texts.get(u.index, '')}"
        for u in completed_units
        if u.index in unit_texts
    )
    return f"""CONTRACTFLOW_STATE_LEDGER_DELTA_JSON

Extract ONLY high-impact durable commitments newly established or explicitly revised in NEWLY_FINALIZED_UNITS that later units MUST stay consistent with.

Return valid JSON only with this exact schema:
{{
  "add": [
    {{"unit": 1, "category": "decision", "statement": "concise exact commitment, resolved choice, definition, entity attribute, rule, or applicability scope"}}
  ],
  "revise": [
    {{"target_id": "S1", "unit": 8, "reason": "explicit revision/update declared in text", "statement": "updated complete statement clearly stating BOTH what changed (with its exact scope/effective condition) and what remains unchanged"}}
  ],
  "deprecate": [
    {{"target_id": "S2", "unit": 8, "reason": "explicit retirement/replacement declared in text"}}
  ]
}}

Rules:
- High-signal budget: output AT MOST {max_adds_per_window} items in "add" for this window (0 items if this window is purely ordinary narrative/background with no new cross-section commitments).
- Allowed categories for "add": "decision" (resolved open choices, canonical definitions, foundational premises), "entity" (key named objects/items/roles/tables/dates/numbers and their binding attributes), "rule" (active policies, constraints, conditions, or exceptions), "progress" (major one-time deliverables/tables already emitted so later units do not duplicate them).
- Record exact concrete values, resolved choices, exact names/dates/numbers, and explicit applicability scope. NEVER record incidental illustrative anecdotes, minor filler examples, or generic background prose.
- Evidence-gated "revise" and "deprecate": ONLY use "revise" or "deprecate" when NEWLY_FINALIZED_UNITS contains an intentional, explicit revision, update notice, scope narrowing, or replacement — NEVER overwrite or deprecate an earlier active entry merely because a later unit casually slipped or contradicted it.
- Do NOT re-add facts already covered in CURRENT_ESTABLISHED_STATE.
- Write statements strictly in the same language as GLOBAL_BRIEF.
- If NEWLY_FINALIZED_UNITS introduces no new high-impact durable commitments or explicit revisions, return {{"add": [], "revise": [], "deprecate": []}}.

GLOBAL_BRIEF:
{contract.global_brief}

CURRENT_ESTABLISHED_STATE:
{rendered_ledger}

NEWLY_FINALIZED_UNITS:
{new_units_blob}
"""

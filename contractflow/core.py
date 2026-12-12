from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Literal

from .io_utils import extract_json_object, read_json, write_json
from .llm import ChatModel, completion_history


CONTRACTFLOW_VERSION = "contractflow"
RuleScope = Literal["all", "single", "range", "every"]


@dataclass
class ContractRule:
    scope: RuleScope
    obligation: str
    index: int | None = None
    start: int | None = None
    end: int | None = None
    step: int | None = None
    derivation: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "scope": self.scope,
            "obligation": self.obligation,
        }
        if self.index is not None:
            payload["index"] = self.index
        if self.start is not None:
            payload["start"] = self.start
        if self.end is not None:
            payload["end"] = self.end
        if self.step is not None:
            payload["step"] = self.step
        if self.derivation:
            payload["derivation"] = self.derivation
        return payload


@dataclass
class UnitContract:
    index: int
    title: str
    min_words: int
    max_words: int
    obligations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "title": self.title,
            "min_words": self.min_words,
            "max_words": self.max_words,
            "obligations": list(self.obligations),
        }


@dataclass
class StateWatch:
    unit_index: int
    track: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_index": self.unit_index,
            "track": self.track,
        }


@dataclass
class DocumentContract:
    global_brief: str
    global_invariants: list[str]
    unit_label: str
    total_units: int
    rules: list[ContractRule]
    units: list[UnitContract]
    compiler_mode: str = "sparse_ir"
    state_watches: list[StateWatch] = field(default_factory=list)
    source_prompt: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "global_brief": self.global_brief,
            "global_invariants": list(self.global_invariants),
            "unit_label": self.unit_label,
            "total_units": self.total_units,
            "compiler_mode": self.compiler_mode,
            "rules": [rule.to_dict() for rule in self.rules],
            "units": [unit.to_dict() for unit in self.units],
        }
        if self.state_watches:
            payload["state_watches"] = [watch.to_dict() for watch in self.state_watches]
        if self.source_prompt:
            payload["source_prompt"] = self.source_prompt
        return payload


@dataclass
class FlowConfig:
    batch_size: int = 8
    plan_max_output_tokens: int = 2_048
    plan_retry_cap_tokens: int = 8_192
    generation_max_output_tokens: int = 6_144
    review_max_output_tokens: int = 4_096
    repair_max_output_tokens: int = 4_096
    state_extract_max_output_tokens: int = 1_024
    max_singleton_retries: int = 2
    length_retry_ratio: float = 0.7
    draft_temperature: float = 0.2
    rolling_state_chars: int = 800
    max_frozen_entries_per_unit: int = 16
    max_frozen_entry_chars: int = 240
    preserve_source_prompt_max_words: int = 1_200
    use_contracts: bool = True
    use_review_repair: bool = True
    use_state_memory: bool = True

    def __post_init__(self) -> None:
        if not 0.0 <= self.length_retry_ratio <= 1.0:
            raise ValueError("length_retry_ratio must be between 0.0 and 1.0")
        if self.draft_temperature < 0.0:
            raise ValueError("draft_temperature must be non-negative")


# ---------------------------------------------------------------------------
# Dynamic, bounded token budgets (generous enough to avoid truncation,
# tightly capped to prevent runaway repetition)
# ---------------------------------------------------------------------------

def is_cjk_dominant(text: str) -> bool:
    cjk = len(_CJK_SCRIPT_RE.findall(text))
    words = len(_UNICODE_WORD_RE.findall(text))
    return cjk >= 4 and cjk >= words


def _draft_length_unit_phrase(text: str) -> str:
    if is_cjk_dominant(text):
        return "individual characters, not words or tokens, for non-space-delimited scripts such as CJK (汉字计数，非词语数)"
    return "words (or individual characters, not words or tokens, for non-space-delimited scripts such as CJK)"


def _repair_length_unit_phrase(text: str) -> str:
    if is_cjk_dominant(text):
        return "characters for non-space-delimited scripts such as CJK (汉字计数，非词语数)"
    return "words (or characters for non-space-delimited scripts such as CJK)"


def effective_batch_size(
    requested_batch_size: int,
    max_words: int,
    generation_cap_tokens: int,
    *,
    cjk_dominant: bool = False,
) -> int:
    tokens_per_unit = 1.1 if cjk_dominant else 2.2
    per_unit_tokens = math.ceil(max(1, max_words) * tokens_per_unit) + 48
    available = max(1, generation_cap_tokens - 256)
    fitting = max(1, available // max(1, per_unit_tokens))
    return max(1, min(max(1, requested_batch_size), fitting))


def draft_token_budget(
    num_units: int,
    max_words: int,
    cap_tokens: int,
    *,
    cjk_dominant: bool = False,
) -> int:
    tokens_per_unit = 1.1 if cjk_dominant else 2.2
    estimated = math.ceil(max(1, num_units) * (max(1, max_words) * tokens_per_unit + 48) + 256)
    return max(512, min(max(512, cap_tokens), estimated))


def review_token_budget(num_units: int, cap_tokens: int) -> int:
    estimated = max(1, num_units) * 256 + 512
    return max(1_024, min(max(1_024, cap_tokens), estimated))


def repair_token_budget(
    num_units: int,
    max_words: int,
    cap_tokens: int,
    *,
    cjk_dominant: bool = False,
) -> int:
    tokens_per_unit = 1.2 if cjk_dominant else 2.4
    estimated = math.ceil(max(1, num_units) * (max(1, max_words) * tokens_per_unit + 48) + 256)
    return max(512, min(max(512, cap_tokens), estimated))


# ---------------------------------------------------------------------------
# Mode B: Sparse Declarative Contract Compiler + Universal 15-line Expander
# ---------------------------------------------------------------------------

def expand_contract_rules(
    total_units: int,
    rules: list[ContractRule],
) -> tuple[list[str], dict[int, list[str]]]:
    """Expand sparse declarative scope rules into global invariants and per-unit obligations."""
    global_invariants: list[str] = []
    obligations: dict[int, list[str]] = {index: [] for index in range(1, total_units + 1)}
    for rule in rules:
        text = re.sub(r"\s+", " ", rule.obligation).strip()
        if not text:
            continue
        if rule.scope == "all":
            if text not in global_invariants:
                global_invariants.append(text)
            continue
        targets: Iterable[int] = ()
        if rule.scope == "single" and rule.index is not None:
            targets = (rule.index,)
        elif rule.scope == "range" and rule.start is not None:
            raw_end = total_units if rule.end is None else rule.end
            lo, hi = (rule.start, raw_end) if rule.start <= raw_end else (raw_end, rule.start)
            targets = range(max(1, lo), min(total_units, hi) + 1)
        elif rule.scope == "every" and rule.start is not None and rule.step is not None and rule.step > 0:
            stop = min(total_units, rule.end) if rule.end is not None else total_units
            if rule.start <= stop:
                targets = range(rule.start, stop + 1, rule.step)
        valid_targets = [index for index in targets if 1 <= index <= total_units]
        if total_units > 1 and len(set(valid_targets)) == total_units:
            if text not in global_invariants:
                global_invariants.append(text)
            continue
        for index in valid_targets:
            if text not in obligations[index]:
                obligations[index].append(text)
    return global_invariants, obligations


def build_sparse_contract_prompt(
    prompt: str,
    *,
    total_units: int | None = None,
    unit_label: str | None = None,
) -> str:
    unit_hint = ""
    if total_units is not None or unit_label is not None:
        parts = []
        if total_units is not None:
            parts.append(f"total_units = {total_units}")
        if unit_label is not None:
            parts.append(f'unit_label = "{unit_label}"')
        unit_hint = f"\nKNOWN_STRUCTURE: {', '.join(parts)}\n"

    return f"""CONTRACTFLOW_SPARSE_CONTRACT_JSON

Extract a compact, declarative execution contract from USER_REQUEST.
Do NOT enumerate ordinary/unconstrained units and do NOT write document prose.

Return valid JSON only with this exact schema:
{{
  "global_brief": "2-3 concise sentences summarizing the document goal, persona/tone, and ordinary content (omit formatting marker instructions and long examples).",
  "total_units": 6,
  "unit_label": "Chapter",
  "unit_titles": {{}},
  "global_invariants": [
    "exact rule, definition, convention, or constraint that must hold across every unit"
  ],
  "rules": [
    {{
      "scope": "single",
      "derivation": "optional short check if calculating an index",
      "index": 1,
      "obligation": "exact concrete content required at this unit"
    }},
    {{
      "scope": "range",
      "derivation": "optional short check",
      "start": 4,
      "end": 6,
      "obligation": "exact concrete content or active rule required across this inclusive range (end=null means through total_units)"
    }},
    {{
      "scope": "every",
      "derivation": "optional short check",
      "start": 3,
      "step": 3,
      "end": null,
      "obligation": "exact concrete content required at every step from start through end (null means through total_units)"
    }}
  ],
  "state_watches": [
    {{
      "unit_index": 2,
      "track": "exact concrete author-chosen values, parameters, IDs, worked examples, or post-revision values established in this unit that later units must reuse verbatim"
    }}
  ]
}}

Rules for accuracy:
- Use only four scopes: "all", "single", "range", or "every".
- Extract EVERY explicit localized requirement stated in USER_REQUEST into "rules".
- Put general style/consistency/domain rules into "global_invariants" (or scope "all"), NOT into localized rules, and do NOT duplicate them as full-document "range" or "every" rules.
- Context-isolation rule: each unit is drafted in isolation and sees ONLY "global_brief", "global_invariants", and its own "obligations" (never other units' obligations or prose).
- Therefore, whenever USER_REQUEST establishes foundational definitions, conventions, constraints, OR a roster of core named entities/components/subjects with their baseline attributes or parameters (in any early unit or globally), include the localized introduction rule if specified AND place those complete definitions, entity names, and baseline attributes verbatim in "global_invariants" so every downstream unit can reference them accurately.
- When USER_REQUEST introduces a mid-document standing rule or absolute policy override taking effect from unit k onward (or across units k through m), encode it as a "range" rule ("start": k, "end": total_units or m) preserving both what changes and any explicitly unchanged entities or scopes.
- IMPORTANT for relative/incremental updates: when USER_REQUEST introduces a one-time relative or arithmetic state change at unit k (such as halving a value, cutting by a percentage, doubling, or adding/subtracting an amount), encode it as a "single" rule at "index": k AND add unit k to "state_watches"—NEVER as a "range" rule—so later units do NOT re-apply the arithmetic a second time and instead inherit the frozen post-update values.
- Cross-unit state tracking ("state_watches"): whenever USER_REQUEST asks a unit k to choose or construct concrete values, parameters, identifiers, or worked examples (such as picking numbers within ranges or naming a case/code/diagnostic), OR to enact a relative/conditional revision whose resulting values are referenced, audited, tabulated, or computed upon in later units, you MUST add {{"unit_index": k, "track": "..."}} to "state_watches" listing every exact variable, entity, ID, or post-update value to freeze from unit k. Do NOT add read-only downstream audit, calculation, table, summary, or closing answer units to "state_watches"—watch ONLY the earlier units where values are first authored or mutated (typically 2-5 units total). Leave "state_watches" empty ([]) ONLY when all units are independent and no later unit depends on values chosen or modified inside an earlier unit's prose.
- Do NOT put outer section-heading or delimiter formatting syntax (such as Markdown `##`, `**...**`, or `---` separators) into "global_invariants" or "rules", because section framing is handled externally.
- Do NOT put whole-document total length targets (such as total word, character, or page counts for the entire document) into "global_invariants" or per-unit "rules", because overall document length is budgeted across units externally.
- All unit indices are 1-based (1 through total_units).
- Read starting baselines, numbering order, and inclusive bounds carefully.
- For "every" rules, leave "end" as null whenever USER_REQUEST does not state an explicit stopping bound; do NOT guess or invent a cutoff.
- If a requirement involves converting a date, coordinate, or grid/schedule position into a 1-based index, write a brief step-by-step arithmetic check in "derivation" BEFORE choosing the integers.
- Double-check that every integer field ("index", "start", "end", "step") matches the exact numbers in your "derivation" and "obligation".
- If a rule spans positions separated by a constant stride (e.g., jumping by a fixed offset along a schedule or 2D grid), use scope "every" with exact "start", "end", and "step".
- Keep each "obligation" concrete, faithful to USER_REQUEST, and free of invented details.
- Preserve exact technical specifications verbatim inside "global_invariants" and "obligation"—including exact definitions, prohibited/excluded terms or symbols, notation or formula conventions, numeric constants, EVERY numeric interval/inequality/distinctness constraint (except whole-document total length targets, which are handled externally) and identifier format (such as "distinct", "[a, b]", "x < y", exact digit counts or code prefixes), entity names and attributes, and exact required deliverable formats (such as Markdown tables with exact column headers and required entity rows). Never drop bounds or replace concrete constraints with vague summaries.
- Write "global_brief", "unit_label", "unit_titles", "global_invariants", and every "obligation" strictly in the same language as USER_REQUEST.
- Preserve every proper noun, entity/project/organization/character name, and core premise from USER_REQUEST verbatim in "global_brief" (never drop or translate named entities).
- When "total_units" is not explicitly fixed in USER_REQUEST, choose a natural number of chapters/sections proportional to the requested document length (roughly 700-1,200 words or CJK characters per unit; do NOT copy the example integer above).
- Leave "unit_titles" empty ({{}}) unless specific chapter/section titles are requested or helpful for open-ended writing.
{unit_hint}
USER_REQUEST:
{prompt}
"""


_PER_UNIT_OR_SUBSCOPE_RE = re.compile(
    r"(?:\b(?:each|every|per)\s+(?:unit|section|chapter|part|act|scene|entry|paragraph|segment|essay|diary|letter|story|item|day|week|floor|block)\b"
    r"|\b(?:titles?|headings?|headlines?|sentences?|abstracts?|summar(?:y|ies)|captions?)\b"
    r"|每[一]?[节章幕部篇段条个天周]|单[节章幕部篇段]|标题|句子|摘要)",
    re.IGNORECASE,
)
_NON_LENGTH_CONSTRAINT_RE = re.compile(
    r"(?:\b(?:tone|style|table|markdown|formula|equation|citation|cite|mention|include|avoid|forbid|prohibit|prohibited|banned|persona|voice|plot|ending|dialogue|protagonist|antagonist)\b"
    r"|风格|语气|口语|表格|公式|引用|提及|包含|避免|禁止|角色|人物|剧情|结局|对话|视角|中立|敏感)",
    re.IGNORECASE,
)
_DOC_LENGTH_TARGET_RE = re.compile(
    r"(?:"
    r"(?:\b(?:word\s*count|character\s*count|total\s+length|total\s+words?|total\s+characters?|total\s+pages?)\b.*?\d|"
    r"\d.*?\b(?:word\s*count|character\s*count|total\s+length)\b)|"
    r"\b\d+(?:,\d{3})*(?:\.\d+)?\s*[kK]?\s*(?:[-–~]\s*\d+(?:,\d{3})*(?:\.\d+)?\s*[kK]?\s*)?(?:\+\s*)?(?:-\s*)?(?:words?|word\b|chinese\s+characters?|cjk\s+characters?|chars?|pages?)\b|"
    r"(?:总字数|字数|字符数|篇幅|页数).*?(?:\d|[一二两兩三四五六七八九十百千万萬])|"
    r"(?:\d+(?:,\d{3})*(?:\.\d+)?|[一二两兩三四五六七八九十百千万萬]+)\s*(?:多|余|左右|以上|以下|以内)?\s*(?:个)?(?:汉字|中文字符|字|页)"
    r")",
    re.IGNORECASE,
)


def _is_whole_document_length_invariant(text: str) -> bool:
    """Return True if an invariant is purely a whole-document total length target."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned or word_count(cleaned) > 36:
        return False
    if _PER_UNIT_OR_SUBSCOPE_RE.search(cleaned):
        return False
    if _NON_LENGTH_CONSTRAINT_RE.search(cleaned):
        return False
    return bool(_DOC_LENGTH_TARGET_RE.search(cleaned))


def parse_sparse_contract_payload(
    payload: dict[str, Any],
    *,
    fallback_prompt: str,
    total_units: int | None = None,
    unit_label: str | None = None,
    min_words: int = 100,
    max_words: int = 120,
) -> DocumentContract:
    resolved_total = total_units if total_units is not None else _as_positive_int(payload.get("total_units"), 1)
    resolved_label = (
        unit_label
        if unit_label is not None
        else (str(payload.get("unit_label", "")).strip() or "Section")
    )
    global_brief = str(payload.get("global_brief", "")).strip() or _fallback_brief(
        fallback_prompt, resolved_total, resolved_label
    )

    raw_invariants = payload.get("global_invariants", [])
    invariants: list[str] = []
    if isinstance(raw_invariants, list):
        for item in raw_invariants:
            cleaned = re.sub(r"\s+", " ", str(item)).strip()
            if cleaned and cleaned not in invariants:
                invariants.append(cleaned)

    raw_titles = payload.get("unit_titles", {})
    titles_by_index: dict[int, str] = {}
    if isinstance(raw_titles, dict):
        for key, value in raw_titles.items():
            idx = _as_int(key)
            title = str(value).strip()
            if idx is not None and 1 <= idx <= resolved_total and title:
                titles_by_index[idx] = title

    rules: list[ContractRule] = []
    raw_rules = payload.get("rules", [])
    if isinstance(raw_rules, list):
        for raw in raw_rules:
            if not isinstance(raw, dict):
                continue
            scope_raw = str(raw.get("scope", "")).strip().lower()
            obligation = re.sub(r"\s+", " ", str(raw.get("obligation", ""))).strip()
            if not obligation:
                continue
            derivation = str(raw.get("derivation", "")).strip()
            if scope_raw in {"all", "global"}:
                rules.append(ContractRule(scope="all", obligation=obligation, derivation=derivation))
            elif scope_raw in {"single", "once", "point"}:
                idx = _as_int(raw.get("index"))
                if idx is None:
                    idx = _as_int(raw.get("start"))
                if idx is not None:
                    rules.append(
                        ContractRule(scope="single", obligation=obligation, index=idx, derivation=derivation)
                    )
            elif scope_raw == "range":
                start = _as_int(raw.get("start"))
                end = _as_int(raw.get("end"))
                if start is not None:
                    if end is None:
                        end = resolved_total
                    rules.append(
                        ContractRule(
                            scope="range",
                            obligation=obligation,
                            start=start,
                            end=end,
                            derivation=derivation,
                        )
                    )
            elif scope_raw in {"every", "periodic", "stride"}:
                start = _as_int(raw.get("start"))
                step = _as_int(raw.get("step"))
                end = _as_int(raw.get("end"))
                if start is not None and step is not None and step > 0:
                    rules.append(
                        ContractRule(
                            scope="every",
                            obligation=obligation,
                            start=start,
                            end=end,
                            step=step,
                            derivation=derivation,
                        )
                    )

    watches_by_unit: dict[int, list[str]] = {}
    raw_watches = payload.get("state_watches", [])
    if isinstance(raw_watches, list):
        for raw in raw_watches:
            if not isinstance(raw, dict):
                continue
            u_idx = _as_int(raw.get("unit_index"))
            if u_idx is None:
                u_idx = _as_int(raw.get("index"))
            track_raw = raw.get("track") or raw.get("fields") or raw.get("description") or raw.get("extract") or ""
            if isinstance(track_raw, list):
                track = "; ".join(re.sub(r"\s+", " ", str(x)).strip() for x in track_raw if str(x).strip())
            else:
                track = re.sub(r"\s+", " ", str(track_raw)).strip()
            if u_idx is not None and 1 <= u_idx <= resolved_total and track:
                bucket = watches_by_unit.setdefault(u_idx, [])
                if track not in bucket:
                    bucket.append(track)
    state_watches = [
        StateWatch(unit_index=idx, track="; ".join(tracks))
        for idx, tracks in sorted(watches_by_unit.items())
    ]

    expanded_invariants, unit_obligations = expand_contract_rules(resolved_total, rules)
    for inv in expanded_invariants:
        if inv not in invariants:
            invariants.append(inv)
    if resolved_total > 1:
        invariants = [inv for inv in invariants if not _is_whole_document_length_invariant(inv)]

    units = [
        UnitContract(
            index=index,
            title=titles_by_index.get(index, f"{resolved_label} {index}"),
            min_words=min_words,
            max_words=max_words,
            obligations=unit_obligations.get(index, []),
        )
        for index in range(1, resolved_total + 1)
    ]
    return DocumentContract(
        global_brief=global_brief,
        global_invariants=invariants,
        unit_label=resolved_label,
        total_units=resolved_total,
        rules=rules,
        units=units,
        compiler_mode="sparse_ir",
        state_watches=state_watches,
    )


def compile_sparse_contract(
    prompt: str,
    llm: ChatModel,
    *,
    total_units: int | None = None,
    unit_label: str | None = None,
    min_words: int = 100,
    max_words: int = 120,
    max_output_tokens: int = 2_048,
    retry_cap_tokens: int = 8_192,
) -> DocumentContract:
    payload = _complete_json_resilient(
        llm,
        build_sparse_contract_prompt(prompt, total_units=total_units, unit_label=unit_label),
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


def build_unconstrained_contract(
    prompt: str,
    *,
    total_units: int,
    unit_label: str,
    min_words: int,
    max_words: int,
) -> DocumentContract:
    units = [
        UnitContract(
            index=index,
            title=f"{unit_label} {index}",
            min_words=min_words,
            max_words=max_words,
            obligations=[],
        )
        for index in range(1, total_units + 1)
    ]
    return DocumentContract(
        global_brief=prompt.strip(),
        global_invariants=[],
        unit_label=unit_label,
        total_units=total_units,
        rules=[],
        units=units,
        compiler_mode="none",
    )


# ---------------------------------------------------------------------------
# Context-Isolated Drafting, Generic 3-Level + Tag-Free Singleton Parsing
# ---------------------------------------------------------------------------

def _format_frozen_state_section(frozen_state: list[str] | None) -> str:
    if not frozen_state:
        return ""
    lines = "\n".join(f"- {entry}" for entry in frozen_state if str(entry).strip())
    if not lines:
        return ""
    return (
        "\nFROZEN_STATE (exact facts/values established in earlier units — reuse verbatim, "
        "never contradict or re-invent; later [Unit k] entries supersede earlier values only for the explicitly updated scope):\n"
        f"{lines}\n"
    )


def _format_source_request_section(
    contract: DocumentContract,
    *,
    use_contracts: bool = True,
) -> str:
    if not use_contracts or not contract.source_prompt.strip():
        return ""
    return (
        "\nSOURCE_REQUEST (original user specification — consult for exact wording, "
        "definitions, numeric bounds, distinctness rules, formulas, and table schemas alongside unit obligations):\n"
        f"{contract.source_prompt.strip()}\n"
    )


def build_state_extract_prompt(
    contract: DocumentContract,
    unit: UnitContract,
    unit_text: str,
    track: str,
    *,
    existing_frozen_state: list[str] | None = None,
    max_entries: int = 16,
) -> str:
    source_section = _format_source_request_section(contract, use_contracts=True)
    prior_section = (
        "\nEXISTING_FROZEN_STATE (already recorded from earlier units — do NOT repeat unchanged entries):\n"
        + "\n".join(f"- {entry}" for entry in existing_frozen_state)
        + "\n"
        if existing_frozen_state
        else ""
    )
    return f"""CONTRACTFLOW_FREEZE_STATE_JSON

Extract ONLY the concise, exact factual values or newly updated states established in UNIT_TEXT for the items requested in FIELDS_TO_FREEZE.
Do NOT summarize narrative prose and do NOT repeat unchanged items from EXISTING_FROZEN_STATE.
If UNIT_TEXT only audits, tabulates, summarizes, or repeats values already in EXISTING_FROZEN_STATE without establishing any NEW author-chosen values or NEW state revisions, return {{"entries": []}}.

Return valid JSON only:
{{
  "entries": [
    "Entity or topic: key1 = exact value, key2 = exact value"
  ]
}}

Rules:
- Return at most {max_entries} short, single-line entries.
- Group related attributes of the same entity or worked example onto ONE concise line (e.g., "Entity-A: param1 = X, param2 = Y") so NO required parameter, entity, identifier, or value is ever dropped.
- Record ONLY concrete instantiated values actually chosen or computed in UNIT_TEXT (never copy generic constraint intervals like "x ∈ [a, b]" or uninstantiated placeholders when concrete values are present).
- Preserve every number, symbol, formula, identifier, entity name, and updated parameter verbatim as written in UNIT_TEXT.
- If UNIT_TEXT applies a relative or conditional update to values in EXISTING_FROZEN_STATE, explicitly label each changed value as `(ACTIVE, updated from <old> -> <new>)` and verify the arithmetic step.
- Write entries in the same language as GLOBAL_BRIEF.

GLOBAL_BRIEF:
{contract.global_brief}
{source_section}{prior_section}
FIELDS_TO_FREEZE (from Unit {unit.index} - {unit.title}):
{track}

UNIT_TEXT:
{unit_text}
"""


def build_window_draft_prompt(
    contract: DocumentContract,
    window: list[UnitContract],
    rolling_state: str,
    *,
    use_contracts: bool = True,
    frozen_state: list[str] | None = None,
) -> str:
    if len(window) == 1:
        return build_singleton_draft_prompt(
            contract,
            window[0],
            rolling_state,
            use_contracts=use_contracts,
            frozen_state=frozen_state,
        )

    indices = [unit.index for unit in window]
    min_w = window[0].min_words
    max_w = window[0].max_words
    invariants_block = (
        "\n".join(f"- {inv}" for inv in contract.global_invariants)
        if use_contracts and contract.global_invariants
        else "- Keep content concrete, coherent, and varied."
    )
    source_section = _format_source_request_section(contract, use_contracts=use_contracts)
    frozen_section = _format_frozen_state_section(frozen_state) if use_contracts else ""
    frozen_req = (
        "\n- Reuse exact numbers, identifiers, and established values from FROZEN_STATE verbatim whenever referenced; never contradict or re-invent them."
        if frozen_section
        else ""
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
    length_unit = _draft_length_unit_phrase(contract.global_brief)
    return f"""CONTRACTFLOW_DRAFT_UNITS

Write ONLY the requested units: {indices} (out of {contract.total_units} total {contract.unit_label} units).
Do not write any earlier or later unit.

GLOBAL_BRIEF:
{contract.global_brief}
{source_section}
GLOBAL_INVARIANTS:
{invariants_block}
{frozen_section}
ROLLING_STATE (recent context for continuity):
{rolling_state or "(start of document)"}

REQUIREMENTS:
- Output every requested index exactly once.
- Write all prose strictly in the same language as GLOBAL_BRIEF.
- Each unit must stay strictly within {min_w} to {max_w} {length_unit} of final reader-facing prose; do NOT exceed {max_w}.
- Fulfill every listed obligation naturally in its assigned unit; when an obligation specifies a concrete deliverable (such as an actual Markdown table, exact named entities/rows/columns, exact formula/values, or explicit answers), produce that exact deliverable rather than merely discussing it in prose.
- Concrete instantiation: whenever an obligation asks you to choose or construct a parameter, numeric value, or identifier within a stated range, inequality, or pattern (such as `x ∈ [a, b]`, distinct values, or digit patterns like `XXX`), you MUST pick and explicitly state a SINGLE concrete valid value or code in the prose—NEVER leave an interval `[a, b]`, inequality, placeholder `XXX`, or out-of-range value uninstantiated.
- Follow every applicable rule in GLOBAL_INVARIANTS faithfully: state domain definitions, terminology, notation, and factual rules clearly whenever relevant, while never echoing meta-instructions or boilerplate disclaimers verbatim.
- If a unit's obligation specifies an update or scoped exception to a rule in GLOBAL_INVARIANTS, follow the obligation for the updated scope while keeping all unaffected GLOBAL_INVARIANTS intact.{frozen_req}
- Vary phrasing, structure, and concrete details across units; do not copy boilerplate sentences verbatim from previous units.
- Do not include wrapper markdown headings, horizontal rules (`---` / `===`), or benchmark markers inside the prose.
- Wrap each unit in exact tags, replacing {example_idx} with each requested index:

<<<UNIT {example_idx}>>>
unit prose
<<<END UNIT {example_idx}>>>

UNITS_TO_WRITE_JSON:
{json.dumps(unit_specs, ensure_ascii=False)}
"""


def build_singleton_draft_prompt(
    contract: DocumentContract,
    unit: UnitContract,
    rolling_state: str,
    *,
    use_contracts: bool = True,
    shortfall_note: str = "",
    frozen_state: list[str] | None = None,
) -> str:
    invariants_block = (
        "\n".join(f"- {inv}" for inv in contract.global_invariants)
        if use_contracts and contract.global_invariants
        else "- Keep content concrete, coherent, and varied."
    )
    source_section = _format_source_request_section(contract, use_contracts=use_contracts)
    frozen_section = _format_frozen_state_section(frozen_state) if use_contracts else ""
    frozen_req = (
        "\n- Reuse exact numbers, identifiers, and established values from FROZEN_STATE verbatim whenever referenced; never contradict or re-invent them."
        if frozen_section
        else ""
    )
    obligations_block = (
        "\n".join(f"- {item}" for item in unit.obligations)
        if use_contracts and unit.obligations
        else "- Ordinary coherent content consistent with GLOBAL_BRIEF."
    )
    note_section = f"\nRECOVERY_NOTE:\n{shortfall_note}\n" if shortfall_note else ""
    length_unit = _draft_length_unit_phrase(contract.global_brief)
    return f"""CONTRACTFLOW_DRAFT_SINGLE_UNIT

Write ONLY unit {unit.index} ({unit.title}) out of {contract.total_units}.

GLOBAL_BRIEF:
{contract.global_brief}
{source_section}
GLOBAL_INVARIANTS:
{invariants_block}
{frozen_section}
ROLLING_STATE (recent context for continuity):
{rolling_state or "(start of document)"}

UNIT_OBLIGATIONS (must be clearly included):
{obligations_block}
{note_section}
REQUIREMENTS:
- Write strictly in the same language as GLOBAL_BRIEF.
- Stay strictly within {unit.min_words} to {unit.max_words} {length_unit} of final reader-facing prose; do NOT exceed {unit.max_words}.
- Fulfill every listed obligation; when an obligation specifies a concrete deliverable (such as an actual Markdown table, exact named entities/rows/columns, exact formula/values, or explicit answers), produce that exact deliverable rather than merely discussing it in prose.
- Concrete instantiation: whenever an obligation asks you to choose or construct a parameter, numeric value, or identifier within a stated range, inequality, or pattern (such as `x ∈ [a, b]`, distinct values, or digit patterns like `XXX`), you MUST pick and explicitly state a SINGLE concrete valid value or code in the prose—NEVER leave an interval `[a, b]`, inequality, placeholder `XXX`, or out-of-range value uninstantiated.
- Follow every applicable rule in GLOBAL_INVARIANTS faithfully: state domain definitions, terminology, notation, and factual rules clearly whenever relevant, while never echoing meta-instructions or boilerplate disclaimers verbatim.
- If UNIT_OBLIGATIONS specifies an update or scoped exception to a rule in GLOBAL_INVARIANTS, follow UNIT_OBLIGATIONS for the updated scope while keeping all unaffected GLOBAL_INVARIANTS intact.{frozen_req}
- Vary phrasing and concrete details; do not copy boilerplate sentences verbatim from previous units.
- Return ONLY the prose for unit {unit.index}. Do NOT add wrapper tags, headings, horizontal rules, or commentary.
"""


def build_window_review_prompt(
    contract: DocumentContract,
    targets: list[UnitContract],
    unit_texts: dict[int, str],
    *,
    use_contracts: bool = True,
    frozen_state: list[str] | None = None,
) -> str:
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

Check each unit below against ALL requirements in USER_REQUEST that apply to that specific unit index or range (including one-off events, range constraints, periodic/recurring constraints, and general requirements).
Return one result object for EVERY unit in UNITS_JSON.
If a unit satisfies every requirement in USER_REQUEST that applies to it (or if no special constraint applies to that unit and it is coherent), mark `"passed": true`.
Only mark `"passed": false` when a unit clearly misses or violates a requirement from USER_REQUEST that applies to that unit, and list the missing requirements in `missing_obligations` and `issues`.
Accept clear paraphrases. Do not fail a unit for minor style preferences, harmless extra detail, or whole-document total word/character-count targets (length is managed per unit externally).

Return valid JSON only:
{{
  "results": [
    {{"index": 1, "passed": true, "missing_obligations": [], "issues": []}}
  ]
}}

USER_REQUEST:
{contract.global_brief}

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
    invariants_section = (
        "\nGLOBAL_INVARIANTS:\n"
        + "\n".join(f"- {inv}" for inv in contract.global_invariants)
        + "\n"
        if contract.global_invariants
        else ""
    )
    source_section = _format_source_request_section(contract, use_contracts=True)
    frozen_section = _format_frozen_state_section(frozen_state)
    frozen_clause = (
        " Also verify that any referenced values, identifiers, or updated parameters match FROZEN_STATE verbatim (where later [Unit k] entries supersede earlier ones only for the explicitly updated scope), and check any arithmetic updates or calculations against FROZEN_STATE."
        if frozen_section
        else ""
    )
    return f"""CONTRACTFLOW_REVIEW_UNITS_JSON

Check whether each unit clearly fulfills every listed obligation in its `obligations` field and does not contradict any applicable rule in GLOBAL_INVARIANTS (where a unit's listed obligation takes precedence for any explicitly updated scope).{frozen_clause}
Treat each unit's `obligations` list as authoritative: verify whether the unit's text satisfies those obligations and respects applicable GLOBAL_INVARIANTS.
Never question, recalculate, or reject an assigned obligation, and never ask to remove content that fulfills a listed obligation.
Accept clear prose paraphrases, EXCEPT never treat prose discussion as a substitute for an explicitly required concrete deliverable: mark `"passed": false` if the unit omits a required Markdown table, drops required named entities/rows/columns, leaves a required chosen parameter as an uninstantiated interval/range (`[a, b]`) or placeholder (`XXX`) instead of committing to a concrete valid value, violates an explicit numeric range, inequality, distinctness, or identifier-format constraint, makes an arithmetic error when updating or computing from established values, contradicts a defined formula/attribute/value, or leaves an explicitly required question unanswered.
Do not fail a unit for minor style preferences, harmless extra detail, whole-document total word/character-count targets (length is managed per unit externally), or global invariants that do not apply to the unit's topic.

Return valid JSON only:
{{
  "results": [
    {{"index": 1, "passed": true, "missing_obligations": [], "issues": []}}
  ]
}}

GLOBAL_BRIEF:
{contract.global_brief}
{source_section}{invariants_section}{frozen_section}
UNITS_JSON:
{json.dumps(items, ensure_ascii=False)}
"""


def build_unit_repair_prompt(
    contract: DocumentContract,
    targets: list[UnitContract],
    unit_texts: dict[int, str],
    issues: dict[int, dict[str, Any]],
    *,
    use_contracts: bool = True,
    frozen_state: list[str] | None = None,
) -> str:
    invariants_section = (
        "\nGLOBAL_INVARIANTS:\n"
        + "\n".join(f"- {inv}" for inv in contract.global_invariants)
        + "\n"
        if use_contracts and contract.global_invariants
        else ""
    )
    source_section = _format_source_request_section(contract, use_contracts=use_contracts)
    frozen_section = _format_frozen_state_section(frozen_state) if use_contracts else ""
    frozen_req = (
        "\n- Reuse exact values, identifiers, and active parameters from FROZEN_STATE verbatim whenever referenced."
        if frozen_section
        else ""
    )
    length_unit = _repair_length_unit_phrase(contract.global_brief)
    if len(targets) == 1:
        unit = targets[0]
        issue = issues.get(unit.index, {})
        if not use_contracts:
            return f"""CONTRACTFLOW_REPAIR_SINGLE_UNIT

Rewrite unit {unit.index} ({unit.title}) to fix every listed issue while preserving valid details.

USER_REQUEST:
{contract.global_brief}

CURRENT_TEXT:
{unit_texts.get(unit.index, "")}

DIAGNOSED_ISSUES:
{json.dumps(issue, ensure_ascii=False)}

REQUIREMENTS:
- Write strictly in the same language as USER_REQUEST.
- Write {unit.min_words} to {unit.max_words} {length_unit} of final reader-facing prose.
- Resolve every issue in DIAGNOSED_ISSUES and clearly satisfy all requirements in USER_REQUEST that apply to unit {unit.index}.
- Return ONLY the revised prose for unit {unit.index}. Do NOT add wrapper tags, headings, horizontal rules, or commentary.
"""
        return f"""CONTRACTFLOW_REPAIR_SINGLE_UNIT

Rewrite unit {unit.index} ({unit.title}) to fix every listed issue while preserving valid details.

GLOBAL_BRIEF:
{contract.global_brief}
{source_section}{invariants_section}{frozen_section}
UNIT_OBLIGATIONS:
{json.dumps(unit.obligations, ensure_ascii=False)}

CURRENT_TEXT:
{unit_texts.get(unit.index, "")}

DIAGNOSED_ISSUES:
{json.dumps(issue, ensure_ascii=False)}

REQUIREMENTS:
- Write strictly in the same language as GLOBAL_BRIEF.
- Write {unit.min_words} to {unit.max_words} {length_unit} of final reader-facing prose.
- Treat UNIT_OBLIGATIONS as authoritative: clearly satisfy every listed obligation and NEVER remove or omit any listed obligation even if DIAGNOSED_ISSUES questions it.
- Respect every applicable rule in GLOBAL_INVARIANTS (with UNIT_OBLIGATIONS taking precedence for any explicitly updated scope).{frozen_req}
- Return ONLY the revised prose for unit {unit.index}. Do NOT add wrapper tags, headings, horizontal rules, or commentary.
"""

    indices = [unit.index for unit in targets]
    min_w = targets[0].min_words
    max_w = targets[0].max_words
    example_idx = indices[0]
    if not use_contracts:
        items = [
            {
                "index": unit.index,
                "title": unit.title,
                "current_text": unit_texts.get(unit.index, ""),
                "issues": issues.get(unit.index, {}),
            }
            for unit in targets
        ]
        return f"""CONTRACTFLOW_REPAIR_UNITS

Rewrite ONLY units {indices} to resolve every listed issue and satisfy all requirements in USER_REQUEST that apply to those units.
Write strictly in the same language as USER_REQUEST. Each revised unit must contain {min_w} to {max_w} {length_unit} of reader-facing prose.

Use exact tags:
<<<UNIT {example_idx}>>>
revised prose
<<<END UNIT {example_idx}>>>

USER_REQUEST:
{contract.global_brief}

FAILING_UNITS_JSON:
{json.dumps(items, ensure_ascii=False)}
"""

    items = [
        {
            "index": unit.index,
            "title": unit.title,
            "obligations": unit.obligations,
            "current_text": unit_texts.get(unit.index, ""),
            "issues": issues.get(unit.index, {}),
        }
        for unit in targets
    ]
    return f"""CONTRACTFLOW_REPAIR_UNITS

Rewrite ONLY units {indices} to resolve every listed issue and include every listed obligation.
Treat each unit's `obligations` list as authoritative: clearly satisfy every listed obligation and NEVER remove or omit any listed obligation even if `issues` questions it.
Respect every applicable rule in GLOBAL_INVARIANTS (with each unit's `obligations` taking precedence for any explicitly updated scope).{frozen_req}
Write strictly in the same language as GLOBAL_BRIEF. Each revised unit must contain {min_w} to {max_w} {length_unit} of reader-facing prose.

Use exact tags:
<<<UNIT {example_idx}>>>
revised prose
<<<END UNIT {example_idx}>>>

GLOBAL_BRIEF:
{contract.global_brief}
{source_section}{invariants_section}{frozen_section}
FAILING_UNITS_JSON:
{json.dumps(items, ensure_ascii=False)}
"""


def parse_unit_batch(
    expected: list[UnitContract],
    raw: str,
    *,
    unit_label: str,
) -> dict[int, str]:
    """Generic 3-level parser: complete tags -> unclosed tags -> generic numbered headings."""
    expected_indices = {unit.index for unit in expected}
    if not raw or not raw.strip():
        return {}

    result: dict[int, str] = {}

    # Level 1: complete <<<UNIT i>>> ... <<<END UNIT i>>> (or <<<SEGMENT i>>>)
    complete_pattern = re.compile(
        r"<<<(?:UNIT|SEGMENT)\s+(\d+)>>>\s*(.*?)\s*<<<END\s+(?:UNIT|SEGMENT)\s+\1>>>",
        flags=re.IGNORECASE | re.DOTALL,
    )
    for match in complete_pattern.finditer(raw):
        index = int(match.group(1))
        text = _clean_unit_prose(match.group(2), unit_label, index)
        if index in expected_indices and text and index not in result:
            result[index] = text

    if len(result) == len(expected_indices):
        return result

    remainder = complete_pattern.sub("\n", raw)

    # Levels 2 & 3: combine unclosed <<<UNIT i>>> tags and generic numbered headings
    # by position so a missing closing tag stops cleanly before the next unit heading.
    open_pattern = re.compile(r"<<<(?:UNIT|SEGMENT)\s+(\d+)>>>", flags=re.IGNORECASE)
    escaped_label = re.escape(unit_label)
    heading_pattern = re.compile(
        rf"(?:^|\n)[ \t]*(?:"
        rf"(?:#\*#|#{{1,6}}|\*\*|[-*])[ \t]*{escaped_label}[ \t]+(\d+)\b[^:\n]{{0,60}}(?::(?:\*\*)?[ \t]*|(?:\*\*)?[ \t]*(?=\r?$))"
        rf"|{escaped_label}[ \t]+(\d+)\b[^:\n.!?]{{0,60}}:[ \t]*"
        rf")",
        flags=re.IGNORECASE | re.MULTILINE,
    )

    markers: list[tuple[int, int, int, int]] = []  # (start, end, priority, index)
    for match in open_pattern.finditer(remainder):
        markers.append((match.start(), match.end(), 0, int(match.group(1))))
    for match in heading_pattern.finditer(remainder):
        markers.append((match.start(), match.end(), 1, int(match.group(1) or match.group(2))))

    markers.sort(key=lambda item: (item[0], item[2]))
    deduped: list[tuple[int, int, int]] = []
    for start, end, _prio, index in markers:
        if deduped and start < deduped[-1][1]:
            continue
        deduped.append((start, end, index))

    for pos, (_start, end, index) in enumerate(deduped):
        if index not in expected_indices or index in result:
            continue
        next_start = deduped[pos + 1][0] if pos + 1 < len(deduped) else len(remainder)
        body = re.split(
            r"<<<END\s+(?:UNIT|SEGMENT)\s+\d+>>>",
            remainder[end:next_start],
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        text = _clean_unit_prose(body, unit_label, index)
        if text:
            result[index] = text

    return result


def parse_singleton_unit(raw: str, unit: UnitContract, *, unit_label: str) -> str:
    """Tag-free extraction for single-unit drafting/recovery/repair."""
    parsed = parse_unit_batch([unit], raw, unit_label=unit_label)
    if unit.index in parsed:
        return parsed[unit.index]
    return _clean_unit_prose(raw, unit_label, unit.index)


def _clean_unit_prose(text: str, unit_label: str, index: int) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"^<<<(?:UNIT|SEGMENT)\s+\d+>>>\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*<<<END\s+(?:UNIT|SEGMENT)\s+\d+>>>$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.split(r"\*\*\*\s*finished", cleaned, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    escaped_label = re.escape(unit_label)
    cleaned = re.sub(
        rf"^(?:#\*#|#{{1,6}}|\*\*)?[ \t]*{escaped_label}[ \t]+{index}\b[^:\n.!?]{{0,60}}(?::(?:\*\*)?[ \t]*\n*|(?:(?:\*\*)?[ \t]*\n+))",
        "",
        cleaned,
        count=1,
        flags=re.IGNORECASE,
    )
    return cleaned.strip()


# ---------------------------------------------------------------------------
# Online Stateful Flow Engine
# ---------------------------------------------------------------------------

def run_contractflow(
    prompt: str,
    llm: ChatModel,
    *,
    config: FlowConfig | None = None,
    total_units: int | None = None,
    unit_label: str | None = None,
    min_words: int = 100,
    max_words: int = 120,
    precompiled_contract: DocumentContract | None = None,
    checkpoint_path: str | Path | None = None,
    review_llm: ChatModel | None = None,
    repair_llm: ChatModel | None = None,
    renderer: Callable[[DocumentContract, dict[int, str]], str] | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    cfg = config or FlowConfig()
    reviewer = review_llm or llm
    repairer = repair_llm or llm
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()

    checkpoint = _load_checkpoint(checkpoint_path, prompt_hash)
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
        frozen_state = [str(x) for x in checkpoint.get("frozen_state", []) if str(x).strip()]
        state_extract_records = list(checkpoint.get("state_extract_records", []))
    else:
        if precompiled_contract is not None:
            contract = precompiled_contract
        elif cfg.use_contracts:
            contract = compile_sparse_contract(
                prompt,
                llm,
                total_units=total_units,
                unit_label=unit_label,
                min_words=min_words,
                max_words=max_words,
                max_output_tokens=cfg.plan_max_output_tokens,
                retry_cap_tokens=cfg.plan_retry_cap_tokens,
            )
            if (
                contract.state_watches
                and cfg.preserve_source_prompt_max_words > 0
                and word_count(prompt) <= cfg.preserve_source_prompt_max_words
            ):
                contract.source_prompt = prompt.strip()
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
        frozen_state = []
        state_extract_records = []
        _write_checkpoint(
            checkpoint_path,
            prompt_hash=prompt_hash,
            contract=contract,
            unit_texts=unit_texts,
            completed_windows=completed_windows,
            window_records=window_records,
            review_records=review_records,
            repair_records=repair_records,
            frozen_state=frozen_state,
            state_extract_records=state_extract_records,
            stage="compiled",
        )

    watches_by_unit = {watch.unit_index: watch.track for watch in contract.state_watches}
    unit_max_words = max((unit.max_words for unit in contract.units), default=max_words)
    cjk_doc = is_cjk_dominant(contract.global_brief)
    eff_batch = effective_batch_size(
        cfg.batch_size,
        unit_max_words,
        cfg.generation_max_output_tokens,
        cjk_dominant=cjk_doc,
    )
    windows = [list(w) for w in _chunked(contract.units, eff_batch)]

    for window_idx, window in enumerate(windows):
        if window_idx in completed_windows:
            continue

        rolling_state = _rolling_state(unit_texts, max_chars=cfg.rolling_state_chars)
        window_draft_log = _draft_window(
            contract,
            window,
            llm,
            unit_texts=unit_texts,
            rolling_state=rolling_state,
            cfg=cfg,
            frozen_state=frozen_state,
        )
        window_records.append(
            {
                "window_index": window_idx,
                "indices": [u.index for u in window],
                **window_draft_log,
            }
        )

        # Online verification + localized repair for THIS window before advancing state.
        # With contracts: sparse review on constrained units only.
        # Without contracts: prompt-based full-window review (chunked self-refine ablation).
        if cfg.use_review_repair:
            review_targets = (
                [
                    u
                    for u in window
                    if (u.obligations or (cfg.use_state_memory and u.index in watches_by_unit))
                    and u.index in unit_texts
                ]
                if cfg.use_contracts
                else [u for u in window if u.index in unit_texts]
            )
            if review_targets:
                batch_review = _review_units_resilient(
                    contract,
                    review_targets,
                    unit_texts,
                    reviewer,
                    review_cap_tokens=cfg.review_max_output_tokens,
                    use_contracts=cfg.use_contracts,
                    frozen_state=frozen_state,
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
                    repairs = _repair_units_monotonic(
                        contract,
                        failing,
                        unit_texts,
                        failing_issues,
                        repairer,
                        cfg=cfg,
                        frozen_state=frozen_state,
                    )
                    repair_records.extend(repairs)

        # Contract-guided append-only frozen state extraction (only on declared watch units,
        # after final repair so extracted values are authoritative and never re-summarized).
        if cfg.use_contracts and cfg.use_state_memory and watches_by_unit:
            for unit in window:
                track = watches_by_unit.get(unit.index)
                if not track or unit.index not in unit_texts:
                    continue
                new_entries, extract_rec = _extract_frozen_state_entries(
                    contract,
                    unit,
                    unit_texts[unit.index],
                    track,
                    llm,
                    existing_frozen_state=frozen_state,
                    cfg=cfg,
                )
                for entry in new_entries:
                    if entry not in frozen_state:
                        frozen_state.append(entry)
                state_extract_records.append(extract_rec)

        completed_windows.add(window_idx)
        _write_checkpoint(
            checkpoint_path,
            prompt_hash=prompt_hash,
            contract=contract,
            unit_texts=unit_texts,
            completed_windows=completed_windows,
            window_records=window_records,
            review_records=review_records,
            repair_records=repair_records,
            frozen_state=frozen_state,
            state_extract_records=state_extract_records,
            stage=f"window_{window_idx + 1}_of_{len(windows)}",
        )

    final_structural_issues = check_structural_issues(contract.units, unit_texts)
    render_fn = renderer or render_markdown_document
    final_text = render_fn(contract, unit_texts)

    all_history = completion_history(llm)
    if reviewer is not llm:
        all_history.extend(completion_history(reviewer))
    if repairer is not llm and repairer is not reviewer:
        all_history.extend(completion_history(repairer))

    return {
        "system": system_name(cfg.use_contracts, cfg.use_review_repair),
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
        "metadata": {
            "elapsed_seconds": round(time.perf_counter() - started, 4),
            "model": llm.model,
            "pipeline_version": CONTRACTFLOW_VERSION,
            "requested_batch_size": cfg.batch_size,
            "effective_batch_size": eff_batch,
            "length_retry_ratio": cfg.length_retry_ratio,
            "use_contracts": cfg.use_contracts,
            "use_review_repair": cfg.use_review_repair,
            "use_state_memory": cfg.use_state_memory,
            "compiler_mode": contract.compiler_mode,
            "rule_count": len(contract.rules),
            "state_watch_count": len(contract.state_watches),
            "constrained_unit_count": sum(bool(u.obligations) for u in contract.units),
            "frozen_state": list(frozen_state),
            "state_extract_records": state_extract_records,
            "window_records": window_records,
            "review_results": review_records,
            "repair_records": repair_records,
            "final_structural_issues": final_structural_issues,
            "completion_history": all_history,
            "resumed_from_checkpoint": checkpoint is not None,
        },
    }


def _extract_frozen_state_entries(
    contract: DocumentContract,
    unit: UnitContract,
    unit_text: str,
    track: str,
    llm: ChatModel,
    *,
    existing_frozen_state: list[str],
    cfg: FlowConfig,
) -> tuple[list[str], dict[str, Any]]:
    prompt = build_state_extract_prompt(
        contract,
        unit,
        unit_text,
        track,
        existing_frozen_state=existing_frozen_state,
        max_entries=cfg.max_frozen_entries_per_unit,
    )
    prefix = f"[Unit {unit.index}] "
    prefix_re = re.compile(rf"^\[?Unit\s+{unit.index}\]?[:\-\s]*", flags=re.IGNORECASE)
    try:
        payload = _complete_json_resilient(
            llm,
            prompt,
            system="You extract concise exact factual state values from a document unit. Return valid JSON only.",
            temperature=0.0,
            max_output_tokens=cfg.state_extract_max_output_tokens,
            retry_cap_tokens=max(2_048, cfg.state_extract_max_output_tokens * 2),
        )
        raw_entries = payload.get("entries", [])
        cleaned: list[str] = []
        if isinstance(raw_entries, list):
            for item in raw_entries:
                line = re.sub(r"\s+", " ", str(item)).strip()
                if not line:
                    continue
                line = prefix_re.sub("", line).strip()
                if not line:
                    continue
                if len(line) > cfg.max_frozen_entry_chars:
                    line = line[: cfg.max_frozen_entry_chars].rstrip()
                formatted = f"{prefix}{line}"
                if formatted not in cleaned:
                    cleaned.append(formatted)
                if len(cleaned) >= cfg.max_frozen_entries_per_unit:
                    break
        return cleaned, {
            "index": unit.index,
            "track": track,
            "extracted_count": len(cleaned),
            "entries": cleaned,
            "status": "ok",
        }
    except ValueError as err:
        return [], {
            "index": unit.index,
            "track": track,
            "extracted_count": 0,
            "entries": [],
            "status": f"parse_error: {err}",
        }


def _draft_window(
    contract: DocumentContract,
    window: list[UnitContract],
    llm: ChatModel,
    *,
    unit_texts: dict[int, str],
    rolling_state: str,
    cfg: FlowConfig,
    frozen_state: list[str] | None = None,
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
        budget = draft_token_budget(
            len(batch),
            max_w,
            cfg.generation_max_output_tokens,
            cjk_dominant=is_cjk_dominant(contract.global_brief),
        )
        local_state = _rolling_state(unit_texts, max_chars=cfg.rolling_state_chars) or rolling_state

        if len(batch) == 1:
            unit = batch[0]
            prior = unit_texts.get(unit.index, "")
            shortfall = (
                f"Previous draft was too short ({word_count(prior)} words); expand cleanly to {unit.min_words}-{unit.max_words} words."
                if prior
                else ""
            )
            prompt = build_singleton_draft_prompt(
                contract,
                unit,
                local_state,
                use_contracts=cfg.use_contracts,
                shortfall_note=shortfall,
                frozen_state=frozen_state,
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
            prompt = build_window_draft_prompt(
                contract,
                batch,
                local_state,
                use_contracts=cfg.use_contracts,
                frozen_state=frozen_state,
            )
            raw = llm.complete(
                prompt,
                system="Write only the requested units using the required tags.",
                temperature=cfg.draft_temperature,
                max_output_tokens=budget,
            )
            parsed = parse_unit_batch(batch, raw, unit_label=contract.unit_label)

        need_retry: list[UnitContract] = []
        for unit in batch:
            candidate = parsed.get(unit.index, "").strip()
            existing = unit_texts.get(unit.index, "")
            if candidate and word_count(candidate) >= word_count(existing):
                unit_texts[unit.index] = candidate
                if calls > 1:
                    recovered_indices.append(unit.index)
            current = unit_texts.get(unit.index, "")
            retry_floor = _length_retry_floor(unit.min_words, cfg.length_retry_ratio)
            if not current or word_count(current) < retry_floor:
                need_retry.append(unit)

        # In open-loop ablation (use_review_repair=False), stop after the single initial draft call.
        if not cfg.use_review_repair or not need_retry:
            continue

        if len(need_retry) > 1:
            mid = max(1, len(need_retry) // 2)
            pending.insert(0, need_retry[mid:])
            pending.insert(0, need_retry[:mid])
        else:
            idx = need_retry[0].index
            singleton_attempts[idx] = singleton_attempts.get(idx, 0) + 1
            if singleton_attempts[idx] <= cfg.max_singleton_retries:
                pending.insert(0, need_retry)

    return {
        "draft_calls": calls,
        "recovered_indices": sorted(set(recovered_indices)),
        "present_indices": [u.index for u in window if u.index in unit_texts],
    }


def _review_units_resilient(
    contract: DocumentContract,
    targets: list[UnitContract],
    unit_texts: dict[int, str],
    llm: ChatModel,
    *,
    review_cap_tokens: int,
    use_contracts: bool = True,
    frozen_state: list[str] | None = None,
) -> dict[int, dict[str, Any]]:
    budget = review_token_budget(len(targets), review_cap_tokens)
    system_msg = (
        "You verify document units against explicit obligations. Return valid JSON only."
        if use_contracts
        else "You verify document units against the user's original request. Return valid JSON only."
    )
    try:
        payload = _complete_json_resilient(
            llm,
            build_window_review_prompt(
                contract,
                targets,
                unit_texts,
                use_contracts=use_contracts,
                frozen_state=frozen_state,
            ),
            system=system_msg,
            temperature=0.0,
            max_output_tokens=budget,
            retry_cap_tokens=review_cap_tokens,
        )
        return _parse_review_payload(payload)
    except ValueError:
        if len(targets) > 1:
            mid = len(targets) // 2
            left = _review_units_resilient(
                contract,
                targets[:mid],
                unit_texts,
                llm,
                review_cap_tokens=review_cap_tokens,
                use_contracts=use_contracts,
                frozen_state=frozen_state,
            )
            right = _review_units_resilient(
                contract,
                targets[mid:],
                unit_texts,
                llm,
                review_cap_tokens=review_cap_tokens,
                use_contracts=use_contracts,
                frozen_state=frozen_state,
            )
            return {**left, **right}
        unit = targets[0]
        return {
            unit.index: {
                "passed": not use_contracts,
                "missing_obligations": list(unit.obligations),
                "issues": ["review json parsing failed"],
            }
        }


def _repair_units_monotonic(
    contract: DocumentContract,
    failing: list[UnitContract],
    unit_texts: dict[int, str],
    issues: dict[int, dict[str, Any]],
    llm: ChatModel,
    *,
    cfg: FlowConfig,
    frozen_state: list[str] | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    repair_chunk_size = max(1, cfg.batch_size // 2)
    queue = [list(chunk) for chunk in _chunked(failing, repair_chunk_size)]

    while queue:
        batch = queue.pop(0)
        max_w = max(u.max_words for u in batch)
        budget = repair_token_budget(
            len(batch),
            max_w,
            cfg.repair_max_output_tokens,
            cjk_dominant=is_cjk_dominant(contract.global_brief),
        )
        prompt = build_unit_repair_prompt(
            contract,
            batch,
            unit_texts,
            issues,
            use_contracts=cfg.use_contracts,
            frozen_state=frozen_state,
        )
        system_msg = (
            "Return only revised clean prose for the requested unit."
            if len(batch) == 1
            else "Repair only the requested units using the required tags."
        )
        raw = llm.complete(
            prompt,
            system=system_msg,
            temperature=0.1,
            max_output_tokens=budget,
        )
        if len(batch) == 1:
            unit = batch[0]
            text = parse_singleton_unit(raw, unit, unit_label=contract.unit_label)
            repaired = {unit.index: text} if text else {}
        else:
            repaired = parse_unit_batch(batch, raw, unit_label=contract.unit_label)

        unparsed: list[UnitContract] = []
        for unit in batch:
            before_text = unit_texts.get(unit.index, "")
            before_words = word_count(before_text)
            candidate = repaired.get(unit.index, "").strip()
            after_words = word_count(candidate)
            min_accept_words = _length_retry_floor(unit.min_words, cfg.length_retry_ratio)
            accepted = bool(candidate) and (
                after_words >= min_accept_words or after_words > before_words
            )
            if accepted:
                unit_texts[unit.index] = candidate
            elif len(batch) > 1 and not candidate:
                unparsed.append(unit)
            records.append(
                {
                    "index": unit.index,
                    "accepted": accepted,
                    "before_words": before_words,
                    "after_words": after_words,
                }
            )

        if unparsed:
            for unit in reversed(unparsed):
                queue.insert(0, [unit])

    return records


# ---------------------------------------------------------------------------
# Rendering & Helpers
# ---------------------------------------------------------------------------

def render_markdown_document(contract: DocumentContract, unit_texts: dict[int, str]) -> str:
    blocks = []
    for unit in contract.units:
        text = unit_texts.get(unit.index, "").strip()
        if not text:
            continue
        blocks.append(f"## {unit.title}\n\n{text}")
    return "\n\n".join(blocks)


def system_name(use_contracts: bool, use_review_repair: bool) -> str:
    if use_contracts and use_review_repair:
        return "contractflow"
    if not use_contracts and use_review_repair:
        return "no_contract"
    if use_contracts and not use_review_repair:
        return "no_review_repair"
    return "chunked"


_CJK_SCRIPT_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_UNICODE_WORD_RE = re.compile(
    r"[^\W_\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+"
    r"(?:['-][^\W_\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+)*"
)


def word_count(text: str) -> int:
    cjk = len(_CJK_SCRIPT_RE.findall(text))
    words = len(_UNICODE_WORD_RE.findall(text))
    return cjk + words


def _length_retry_floor(min_words: int, ratio: float) -> int:
    if min_words <= 0 or ratio <= 0.0:
        return 0
    return max(1, math.ceil(round(min_words * ratio, 6)))


def check_structural_issues(
    units: list[UnitContract],
    unit_texts: dict[int, str],
) -> dict[int, dict[str, Any]]:
    issues: dict[int, dict[str, Any]] = {}
    for unit in units:
        text = unit_texts.get(unit.index, "")
        count = word_count(text)
        msgs = []
        if not text:
            msgs.append("unit is missing")
        elif count < unit.min_words:
            msgs.append(f"word count {count} is below {unit.min_words}")
        if msgs:
            issues[unit.index] = {
                "passed": False,
                "missing_obligations": list(unit.obligations),
                "issues": msgs,
            }
    return issues


def _complete_json_resilient(
    llm: ChatModel,
    prompt: str,
    *,
    system: str,
    temperature: float,
    max_output_tokens: int,
    retry_cap_tokens: int,
    max_retries: int = 2,
) -> dict[str, Any]:
    raw = ""
    error: Exception | None = None
    truncated = False
    budget = max_output_tokens
    for attempt in range(max_retries + 1):
        request_prompt = prompt
        request_temperature = temperature
        request_format: Literal["json_object"] | None = "json_object"
        if attempt:
            if truncated:
                budget = min(max(budget, retry_cap_tokens), max(budget * 2, budget + 1_024))
                if attempt == 1:
                    request_temperature = max(temperature, 0.2)
                    request_prompt = (
                        "Previous JSON response hit the token limit (likely due to repetition or verbose entries). "
                        "Return a compact, concise, valid JSON object only—do NOT enumerate individual ordinary "
                        "units or repeat entries; keep every string brief.\n\n" + prompt
                    )
                else:
                    request_temperature = max(temperature, 0.3)
                    request_format = None
                    request_prompt = (
                        "Previous JSON responses hit the token limit. "
                        "Output ONE compact, valid JSON object matching the schema below and stop immediately "
                        "after the closing brace. Keep every rule and field concise and never repeat entries.\n\n"
                        + prompt
                    )
            else:
                if attempt == 1 and len(raw) <= 16_000:
                    request_temperature = 0.0
                    request_prompt = (
                        "Repair the malformed JSON below into valid JSON without losing content. "
                        "Escape all backslashes inside JSON strings (e.g., \\\\alpha) and return valid JSON only.\n\n"
                        f"MALFORMED_RESPONSE:\n{raw}\n\nPARSER_ERROR:\n{error}\n"
                    )
                else:
                    request_temperature = max(temperature, 0.2)
                    request_format = None
                    request_prompt = (
                        "Previous JSON responses could not be parsed. "
                        "Return ONE clean, compact, valid JSON object matching the schema below "
                        "(escape all backslashes inside strings, e.g., \\\\alpha).\n\n" + prompt
                    )
        raw = llm.complete(
            request_prompt,
            system=system,
            temperature=request_temperature,
            response_format=request_format,
            max_output_tokens=budget,
        )
        truncated = _was_truncated(llm)
        try:
            return extract_json_object(raw)
        except ValueError as caught:
            error = caught
    raise ValueError(f"JSON completion failed: {error}")


def _was_truncated(llm: ChatModel) -> bool:
    getter = getattr(llm, "completion_metadata", None)
    if not callable(getter):
        return False
    meta = getter()
    return isinstance(meta, dict) and meta.get("finish_reason") == "length"


def _parse_review_payload(payload: dict[str, Any]) -> dict[int, dict[str, Any]]:
    results: dict[int, dict[str, Any]] = {}
    raw_results = payload.get("results", [])
    if not isinstance(raw_results, list):
        return results
    for raw in raw_results:
        if not isinstance(raw, dict):
            continue
        idx = _as_int(raw.get("index"))
        if idx is None:
            continue
        missing = raw.get("missing_obligations")
        if missing is None:
            missing = raw.get("missing_events", [])
        issues = raw.get("issues", [])
        results[idx] = {
            "passed": bool(raw.get("passed", False)),
            "missing_obligations": [str(x).strip() for x in missing if str(x).strip()]
            if isinstance(missing, list)
            else [],
            "issues": [str(x).strip() for x in issues if str(x).strip()]
            if isinstance(issues, list)
            else [],
        }
    return results


def _rolling_state(unit_texts: dict[int, str], *, max_chars: int) -> str:
    if not unit_texts or max_chars <= 0:
        return ""
    latest_index = max(unit_texts)
    latest_text = unit_texts[latest_index].strip()
    if len(latest_text) <= max_chars:
        return f"[Latest Unit {latest_index}]\n{latest_text}"
    return f"[Latest Unit {latest_index} tail]\n...{latest_text[-max_chars:]}"


def _fallback_brief(prompt: str, total_units: int, unit_label: str) -> str:
    normalized = re.sub(r"\s+", " ", prompt).strip()
    first = re.split(r"(?<=[.!?])\s+", normalized, maxsplit=1)[0]
    return f"{first} Produce {total_units} coherent {unit_label} units."


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_positive_int(value: Any, default: int) -> int:
    parsed = _as_int(value)
    return parsed if parsed is not None and parsed > 0 else default


def _chunked(items: list[Any], size: int) -> Iterable[list[Any]]:
    step = max(1, size)
    for start in range(0, len(items), step):
        yield items[start : start + step]


def contract_from_dict(data: dict[str, Any]) -> DocumentContract:
    rules = [
        ContractRule(
            scope=item["scope"],
            obligation=item["obligation"],
            index=item.get("index"),
            start=item.get("start"),
            end=item.get("end"),
            step=item.get("step"),
            derivation=item.get("derivation", ""),
        )
        for item in data.get("rules", [])
        if isinstance(item, dict)
    ]
    units = [
        UnitContract(
            index=int(item["index"]),
            title=str(item.get("title", "")),
            min_words=int(item.get("min_words", 100)),
            max_words=int(item.get("max_words", 120)),
            obligations=[str(x) for x in item.get("obligations", [])],
        )
        for item in data.get("units", [])
        if isinstance(item, dict)
    ]
    state_watches = [
        StateWatch(
            unit_index=int(item["unit_index"]),
            track=str(item.get("track", "")),
        )
        for item in data.get("state_watches", [])
        if isinstance(item, dict) and item.get("unit_index") is not None and str(item.get("track", "")).strip()
    ]
    return DocumentContract(
        global_brief=str(data.get("global_brief", "")),
        global_invariants=[str(x) for x in data.get("global_invariants", [])],
        unit_label=str(data.get("unit_label", "Section")),
        total_units=int(data.get("total_units", len(units))),
        rules=rules,
        units=units,
        compiler_mode=str(data.get("compiler_mode", "sparse_ir")),
        state_watches=state_watches,
        source_prompt=str(data.get("source_prompt", "")),
    )


_contract_from_dict = contract_from_dict


def _load_checkpoint(path: str | Path | None, prompt_hash: str) -> dict[str, Any] | None:
    if path is None:
        return None
    file_path = Path(path)
    if not file_path.exists():
        return None
    data = read_json(file_path)
    if data.get("pipeline_version") not in {CONTRACTFLOW_VERSION, "contractflow_v2"}:
        raise ValueError(f"incompatible checkpoint version: {data.get('pipeline_version')}")
    if data.get("prompt_hash") != prompt_hash:
        raise ValueError("checkpoint belongs to a different prompt")
    return data


def _write_checkpoint(
    path: str | Path | None,
    *,
    prompt_hash: str,
    contract: DocumentContract,
    unit_texts: dict[int, str],
    completed_windows: set[int],
    window_records: list[dict[str, Any]],
    review_records: list[dict[str, Any]],
    repair_records: list[dict[str, Any]],
    frozen_state: list[str] | None = None,
    state_extract_records: list[dict[str, Any]] | None = None,
    stage: str,
) -> None:
    if path is None:
        return
    write_json(
        path,
        {
            "pipeline_version": CONTRACTFLOW_VERSION,
            "prompt_hash": prompt_hash,
            "stage": stage,
            "contract": contract.to_dict(),
            "unit_texts": {str(k): v for k, v in sorted(unit_texts.items())},
            "completed_windows": sorted(completed_windows),
            "window_records": window_records,
            "review_records": review_records,
            "repair_records": repair_records,
            "frozen_state": list(frozen_state or []),
            "state_extract_records": list(state_extract_records or []),
        },
    )

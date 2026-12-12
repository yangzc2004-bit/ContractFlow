from __future__ import annotations

import json
import re
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(to_plain(value), handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def append_jsonl(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(to_plain(value), ensure_ascii=False))
        handle.write("\n")


def to_plain(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {key: to_plain(item) for key, item in asdict(value).items()}
    if isinstance(value, dict):
        return {str(key): to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_plain(item) for item in value]
    return value


_VALID_JSON_ESCAPES = frozenset({'"', "\\", "/", "b", "f", "n", "r", "t"})
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


def extract_json_object(text: str) -> dict[str, Any]:
    candidate = _json_candidate(text)
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as first_error:
        repaired = _repair_common_json(candidate)
        if repaired != candidate:
            try:
                parsed = json.loads(repaired)
            except json.JSONDecodeError as repaired_error:
                decoded = _raw_decode_dict(repaired)
                if decoded is not None:
                    return decoded
                raise ValueError(_json_decode_message(repaired, repaired_error)) from repaired_error
        else:
            decoded = _raw_decode_dict(candidate)
            if decoded is not None:
                return decoded
            raise ValueError(_json_decode_message(candidate, first_error)) from first_error
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected a JSON object, got {type(parsed).__name__}")
    return parsed


def _json_candidate(text: str) -> str:
    candidate = text.strip()
    if candidate.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", candidate, count=1, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```\s*$", "", stripped, count=1)
        candidate = stripped.strip()
    elif not candidate.startswith("{"):
        fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", candidate, re.IGNORECASE)
        if fenced:
            candidate = fenced.group(1).strip()
    if not candidate.startswith("["):
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start >= 0 and end > start and (start > 0 or end < len(candidate) - 1):
            candidate = candidate[start : end + 1]
    return candidate


def _raw_decode_dict(candidate: str) -> dict[str, Any] | None:
    if not candidate.startswith("{"):
        return None
    try:
        parsed, _ = json.JSONDecoder().raw_decode(candidate)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _repair_common_json(candidate: str) -> str:
    out: list[str] = []
    in_string = False
    i = 0
    n = len(candidate)
    while i < n:
        ch = candidate[i]
        if in_string:
            if ch == '"':
                in_string = False
                out.append(ch)
                i += 1
            elif ch == "\\":
                if i + 1 >= n:
                    out.append("\\\\")
                    i += 1
                else:
                    nxt = candidate[i + 1]
                    if nxt in _VALID_JSON_ESCAPES:
                        out.append(ch)
                        out.append(nxt)
                        i += 2
                    elif (
                        nxt == "u"
                        and i + 6 <= n
                        and all(c in _HEX_DIGITS for c in candidate[i + 2 : i + 6])
                    ):
                        out.append(candidate[i : i + 6])
                        i += 6
                    else:
                        # Escape invalid single backslashes (e.g., LaTeX \alpha, \sigma, \cdot, \(, \underline).
                        out.append("\\\\")
                        i += 1
            elif ch == "\n":
                out.append("\\n")
                i += 1
            elif ch == "\r":
                out.append("\\r")
                i += 1
            elif ch == "\t":
                out.append("\\t")
                i += 1
            elif ord(ch) < 0x20:
                out.append(f"\\u{ord(ch):04x}")
                i += 1
            else:
                out.append(ch)
                i += 1
        else:
            if ch == '"':
                in_string = True
                out.append(ch)
                i += 1
            elif ch == ",":
                j = i + 1
                while j < n and candidate[j] in " \t\r\n":
                    j += 1
                if j < n and candidate[j] in "}]":
                    # Strip trailing comma outside string literals.
                    i += 1
                else:
                    out.append(ch)
                    i += 1
            else:
                out.append(ch)
                i += 1
    return "".join(out)


def _json_decode_message(candidate: str, error: json.JSONDecodeError) -> str:
    context_radius = 180
    start = max(0, error.pos - context_radius)
    end = min(len(candidate), error.pos + context_radius)
    snippet = candidate[start:end]
    return (
        f"Failed to parse JSON at line {error.lineno}, column {error.colno}: {error.msg}\n"
        f"Context around error:\n{snippet}"
    )

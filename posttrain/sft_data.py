from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

from .synthesis import (
    FORBIDDEN_PROMPT_PATTERNS,
    _extract_reference_records,
    _iter_reference_files,
    _shingles,
    strip_contract_prefix,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl_or_json(path: str | Path) -> list[dict[str, Any]]:
    """Load records from a .jsonl or .json file (list, wrapper dict, or line-delimited JSON)."""
    file_path = Path(path)
    raw = file_path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if file_path.suffix.lower() == ".json" or raw.startswith("["):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            return [r for r in parsed if isinstance(r, dict)]
        if isinstance(parsed, dict):
            for key in ("data", "records", "items", "samples", "examples", "tasks"):
                val = parsed.get(key)
                if isinstance(val, list):
                    return [r for r in val if isinstance(r, dict)]
            return [parsed]
    records: list[dict[str, Any]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if isinstance(obj, dict):
            records.append(obj)
    return records


def iter_input_files(paths: Sequence[str | Path]) -> list[Path]:
    files: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"Input path does not exist: {p}")
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in {".jsonl", ".json"}:
                    files.append(child)
        else:
            files.append(p)
    return files


def _extract_plain_str(value: Any) -> str | None:
    """Accept only non-empty plain strings (for roles, spec_id, and metadata identifiers — never multipart lists)."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


def _extract_plain_text(value: Any) -> str | None:
    """Accept plain strings or valid OpenAI pure-text multipart lists; reject None, dicts, or multimodal payloads."""
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned if cleaned else None
    if isinstance(value, list) and value:
        parts: list[str] = []
        for item in value:
            if not isinstance(item, dict):
                return None
            if item.get("type") != "text" or not isinstance(item.get("text"), str):
                return None
            parts.append(item["text"])
        joined = "".join(parts).strip()
        return joined if joined else None
    return None


def _extract_optional_plain_text(value: Any) -> tuple[bool, str]:
    """Return (valid, text) for optional fields where None/'' means absent, but structured values are invalid."""
    if value is None:
        return True, ""
    if not isinstance(value, str):
        return False, ""
    return True, value.strip()


def normalize_chat_record(
    record: dict[str, Any],
    *,
    max_total_chars: int | None = None,
    min_assistant_chars: int = 10,
) -> list[dict[str, str]] | None:
    """Normalize OpenAI messages, ShareGPT conversations, or Alpaca dicts into standard OpenAI messages."""
    messages: list[dict[str, str]] = []
    if isinstance(record.get("messages"), list):
        for turn in record["messages"]:
            if not isinstance(turn, dict):
                return None
            raw_role = _extract_plain_str(turn.get("role"))
            content = _extract_plain_text(turn.get("content"))
            if raw_role is None or content is None:
                return None
            role = raw_role.lower()
            if role not in {"system", "user", "assistant"}:
                return None
            rc_ok, rc_text = _extract_optional_plain_text(turn.get("reasoning_content"))
            if not rc_ok:
                return None
            msg: dict[str, str] = {"role": role, "content": content}
            if role == "assistant" and rc_text:
                msg["reasoning_content"] = rc_text
            messages.append(msg)
    elif isinstance(record.get("conversations"), list):
        role_map = {
            "system": "system",
            "human": "user",
            "user": "user",
            "gpt": "assistant",
            "assistant": "assistant",
            "model": "assistant",
        }
        for turn in record["conversations"]:
            if not isinstance(turn, dict):
                return None
            raw_role_val = turn.get("from") if "from" in turn else turn.get("role")
            raw_role = _extract_plain_text(raw_role_val) if isinstance(raw_role_val, str) else None
            content = _extract_plain_text(turn.get("value") if "value" in turn else turn.get("content"))
            if raw_role is None or content is None:
                return None
            role = role_map.get(raw_role.lower())
            if role is None:
                return None
            messages.append({"role": role, "content": content})
    elif "instruction" in record and "output" in record:
        instruction = _extract_plain_text(record.get("instruction"))
        inp_ok, inp = _extract_optional_plain_text(record.get("input"))
        output = _extract_plain_text(record.get("output"))
        sys_ok, sys_text = _extract_optional_plain_text(record.get("system"))
        if instruction is None or output is None or not inp_ok or not sys_ok:
            return None
        user_text = f"{instruction}\n\n{inp}" if inp else instruction
        if sys_text:
            messages.append({"role": "system", "content": sys_text})
        messages.append({"role": "user", "content": user_text})
        messages.append({"role": "assistant", "content": output})
    elif "prompt" in record and ("response" in record or "completion" in record):
        prompt = _extract_plain_text(record.get("prompt"))
        resp = _extract_plain_text(record.get("response") if "response" in record else record.get("completion"))
        if prompt is None or resp is None:
            return None
        messages.append({"role": "user", "content": prompt})
        messages.append({"role": "assistant", "content": resp})
    else:
        return None

    if len(messages) < 2:
        return None
    # Require alternating user/assistant after optional single leading system message and ending on assistant
    non_sys = messages[1:] if messages[0]["role"] == "system" else messages
    if len(non_sys) < 2 or non_sys[0]["role"] != "user" or non_sys[-1]["role"] != "assistant":
        return None
    for idx, turn in enumerate(non_sys):
        expected = "user" if idx % 2 == 0 else "assistant"
        if turn["role"] != expected:
            return None

    assistant_chars = sum(len(t["content"]) for t in non_sys if t["role"] == "assistant")
    if assistant_chars < min_assistant_chars:
        return None
    total_chars = sum(len(t["content"]) + len(t.get("reasoning_content", "")) for t in messages)
    if max_total_chars is not None and total_chars > max_total_chars:
        return None
    return messages


def _norm_leak_text(text: str) -> str:
    """Canonical lowercase whitespace-collapsed form for exact/containment short-prompt leakage checks."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def _cjk_only(text: str) -> str:
    return "".join(re.findall(r"[\u4e00-\u9fff]", text))


def load_strict_leakage_index(paths: Sequence[str | Path]) -> dict[str, Any]:
    """Load leakage references strictly: EVERY path must exist and individually yield >=1 reference prompt."""
    if not paths:
        return {"total_prompts": 0, "shingles": [], "exact_texts": set(), "short_texts": [], "short_cjk": []}

    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"Leakage reference path(s) do not exist: {', '.join(missing)}")

    shingles_list: list[set[str]] = []
    exact_texts: set[str] = set()
    short_texts: list[str] = []
    short_cjk: list[str] = []
    total_prompts = 0

    for raw_path in paths:
        path_files = _iter_reference_files([raw_path])
        if not path_files:
            raise ValueError(f"No .json/.jsonl reference files found under leakage_ref: {raw_path}")
        path_prompts = 0
        for file_path in path_files:
            content = file_path.read_text(encoding="utf-8").strip()
            if not content:
                continue
            for rec in _extract_reference_records(content):
                prompt = _extract_plain_text(rec.get("prompt") if "prompt" in rec else rec.get("input"))
                if not prompt:
                    continue
                path_prompts += 1
                total_prompts += 1
                norm = _norm_leak_text(prompt)
                cjk = _cjk_only(prompt)
                if norm:
                    exact_texts.add(norm)
                sh = _shingles(prompt)
                if sh:
                    shingles_list.append(sh)
                else:
                    # Short prompts (<8 English words and <12 CJK chars): keep substring matchers for both EN and short ZH
                    if len(norm) >= 12 or len(cjk) >= 6:
                        short_texts.append(norm)
                    if len(cjk) >= 6:
                        short_cjk.append(cjk)
        if path_prompts == 0:
            raise ValueError(f"Loaded 0 reference prompts from leakage_ref: {raw_path}")

    return {
        "total_prompts": total_prompts,
        "shingles": shingles_list,
        "exact_texts": exact_texts,
        "short_texts": short_texts,
        "short_cjk": short_cjk,
    }


def check_text_against_leakage_index(
    text: str,
    leakage_index: dict[str, Any],
    *,
    max_overlap_ratio: float = 0.20,
) -> tuple[bool, str]:
    lower = text.lower()
    for bad in FORBIDDEN_PROMPT_PATTERNS:
        if bad in lower:
            return False, f"forbidden_marker:{bad}"

    norm = _norm_leak_text(text)
    if norm and norm in leakage_index.get("exact_texts", set()):
        return False, "exact_test_match"

    for short_ref in leakage_index.get("short_texts", []):
        if short_ref in norm or (len(norm) >= 12 and norm in short_ref):
            return False, "short_test_substring_match"

    cjk = _cjk_only(text)
    if len(cjk) >= 6:
        for short_cjk_ref in leakage_index.get("short_cjk", []):
            if short_cjk_ref in cjk or cjk in short_cjk_ref:
                return False, "short_cjk_test_substring_match"

    ref_shingles: list[set[str]] = leakage_index.get("shingles", [])
    cand = _shingles(text)
    if cand and ref_shingles:
        for idx, ref in enumerate(ref_shingles):
            inter = len(cand & ref)
            if not inter:
                continue
            ratio = inter / max(1, min(len(cand), len(ref)))
            if ratio > max_overlap_ratio:
                return False, f"test_overlap:{ratio:.3f}:ref_{idx}"
    return True, "ok"


def check_messages_leakage(
    messages: Sequence[dict[str, str]],
    leakage_index: dict[str, Any],
    *,
    max_overlap_ratio: float = 0.20,
) -> tuple[bool, str]:
    """Check EVERY user and system turn (not just turn 1) for benchmark leakage."""
    for turn_idx, msg in enumerate(messages):
        if msg["role"] not in {"user", "system"}:
            continue
        ok, reason = check_text_against_leakage_index(
            msg["content"],
            leakage_index,
            max_overlap_ratio=max_overlap_ratio,
        )
        if not ok:
            return False, f"turn_{turn_idx}:{reason}"
    return True, "ok"


def verify_paired_sft_rows(
    direct_rows: Sequence[dict[str, Any]],
    prefix_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Assert strict 1:1 pairing between direct_sft.jsonl and contract_prefix_sft.jsonl."""
    if not direct_rows:
        raise ValueError("direct_sft.jsonl contains 0 rows.")
    if len(direct_rows) != len(prefix_rows):
        raise ValueError(
            f"Row count mismatch between direct ({len(direct_rows)}) and prefix ({len(prefix_rows)})."
        )

    prefix_overhead_chars: list[int] = []
    seen_spec_ids: set[str] = set()
    for idx, (d_row, p_row) in enumerate(zip(direct_rows, prefix_rows)):
        d_meta = d_row.get("meta") if isinstance(d_row.get("meta"), dict) else {}
        p_meta = p_row.get("meta") if isinstance(p_row.get("meta"), dict) else {}
        d_sid = _extract_plain_str(d_meta.get("spec_id"))
        p_sid = _extract_plain_str(p_meta.get("spec_id"))
        if d_sid is None or p_sid is None:
            raise ValueError(
                f"Missing required non-empty plain-string meta.spec_id at index {idx}: direct={d_meta.get('spec_id')!r} vs prefix={p_meta.get('spec_id')!r}"
            )
        if d_sid != p_sid:
            raise ValueError(f"Spec ID mismatch at index {idx}: direct={d_sid!r} vs prefix={p_sid!r}")
        if d_sid in seen_spec_ids:
            raise ValueError(f"Duplicate spec_id detected in paired SFT export: {d_sid!r}")
        seen_spec_ids.add(d_sid)

        d_msgs = normalize_chat_record(d_row, min_assistant_chars=1)
        p_msgs = normalize_chat_record(p_row, min_assistant_chars=1)
        if (
            d_msgs is None
            or p_msgs is None
            or len(d_msgs) != 2
            or len(p_msgs) != 2
            or d_msgs[0]["role"] != "user"
            or d_msgs[1]["role"] != "assistant"
            or p_msgs[0]["role"] != "user"
            or p_msgs[1]["role"] != "assistant"
        ):
            raise ValueError(f"Invalid 2-turn chat messages at index {idx} ({d_sid}).")
        if d_msgs[0]["content"] != p_msgs[0]["content"]:
            raise ValueError(f"User prompt mismatch at index {idx} ({d_sid}).")
        if d_msgs[1].get("reasoning_content") != p_msgs[1].get("reasoning_content"):
            raise ValueError(f"Assistant reasoning_content mismatch at index {idx} ({d_sid}).")

        direct_content = d_msgs[1]["content"]
        d_contract_raw, _ = split_leading_contract_prefix(direct_content)
        d_post_think, _, _ = _strip_leading_think_blocks(direct_content)
        d_contract_post_think, _ = split_leading_contract_prefix(d_post_think)
        d_unclosed_contract = bool(
            _OPEN_CONTRACT_EXACT_RE.match(direct_content) or _OPEN_CONTRACT_EXACT_RE.match(d_post_think)
        )
        if d_contract_raw is not None or d_contract_post_think is not None or d_unclosed_contract:
            raise ValueError(
                f"Direct arm unexpectedly starts with <contract> prefix (raw, unclosed, or after <think>) at index {idx} ({d_sid})."
            )
        p_contract, p_remainder = split_leading_contract_prefix(p_msgs[1]["content"])
        if p_contract is None:
            raise ValueError(f"Missing <contract>...</contract> prefix at index {idx} ({d_sid}).")
        stripped_body = p_remainder.strip()
        if stripped_body != direct_content.strip():
            raise ValueError(f"Post-prefix body mismatch vs direct output at index {idx} ({d_sid}).")
        prefix_overhead_chars.append(len(p_msgs[1]["content"]) - len(direct_content))

    avg_overhead = round(sum(prefix_overhead_chars) / max(1, len(prefix_overhead_chars)), 1)
    return {
        "paired_count": len(direct_rows),
        "avg_prefix_overhead_chars": avg_overhead,
        "max_prefix_overhead_chars": max(prefix_overhead_chars, default=0),
    }


def _record_char_stats(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0, "avg_chars": 0.0, "p50_chars": 0, "p95_chars": 0, "max_chars": 0}
    lengths = sorted(
        sum(
            len(str(m.get("content", ""))) + len(str(m.get("reasoning_content", "")))
            for m in r.get("messages", [])
        )
        for r in rows
    )
    n = len(lengths)
    return {
        "count": n,
        "avg_chars": round(sum(lengths) / n, 1),
        "p50_chars": lengths[n // 2],
        "p95_chars": lengths[min(n - 1, int(round(0.95 * (n - 1))))],
        "max_chars": lengths[-1],
    }


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def build_paired_sft_mixes(
    *,
    direct_jsonl: str | Path,
    prefix_jsonl: str | Path,
    out_dir: str | Path,
    replay_paths: Sequence[str | Path] = (),
    replay_count: int | None = None,
    replay_ratio: float | None = None,
    replay_max_chars: int = 12_000,
    val_ratio: float = 0.05,
    seed: int = 42,
    leakage_refs: Sequence[str | Path] = (),
    tokenizer: Any | None = None,
    max_seq_length: int | None = None,
    disable_thinking: bool = True,
) -> dict[str, Any]:
    """Create strictly paired Direct-SFT and Contract-Prefix-SFT train/val mixes with optional general replay.

    Scientific control guarantees:
    1) Long-form rows are verified 1:1 paired (explicit identical spec_id, identical prompt, identical body post-prefix).
    2) General replay rows remain unprefixed in BOTH mixes so Contract-Prefix-SFT learns automatic routing
       (no <contract> overhead on short general chat / IFEval prompts).
    3) Every user and system turn (including multi-turn turn 2+) is checked against benchmark leakage refs
       (both shingles and short-prompt exact/substring matching).
    4) When tokenizer + max_seq_length are supplied, overlong pairs are filtered JOINTLY across both arms
       before splitting so neither arm suffers asymmetric truncation or sample drop.
    5) Both mixes use the EXACT same train/val split and EXACT same shuffled row order.
    """
    if not (0.0 <= val_ratio < 0.5):
        raise ValueError("val_ratio must satisfy 0.0 <= val_ratio < 0.5")
    if replay_count is not None and replay_ratio is not None:
        raise ValueError("Specify at most one of replay_count or replay_ratio")
    if max_seq_length is not None and max_seq_length <= 0:
        raise ValueError("max_seq_length must be positive")

    direct_raw = load_jsonl_or_json(direct_jsonl)
    prefix_raw = load_jsonl_or_json(prefix_jsonl)
    pair_audit = verify_paired_sft_rows(direct_raw, prefix_raw)

    leakage_index = load_strict_leakage_index(leakage_refs)

    # Verify zero leakage on long-form prompts as an additional safety net
    long_leak_hits = 0
    for row in direct_raw:
        msgs = normalize_chat_record(row, min_assistant_chars=1)
        assert msgs is not None
        ok, _ = check_messages_leakage(msgs, leakage_index)
        if not ok:
            long_leak_hits += 1
    if long_leak_hits > 0:
        raise ValueError(f"Detected {long_leak_hits} leakage hits inside paired long-form SFT dataset!")

    # Optional joint token-length filter across BOTH long arms to prevent asymmetric truncation/drops
    token_filter_stats: dict[str, Any] = {
        "enabled": bool(tokenizer is not None and max_seq_length is not None),
        "max_seq_length": max_seq_length,
        "dropped_overlong_long_pairs": 0,
        "dropped_unsupervised_long_pairs": 0,
        "dropped_overlong_replay": 0,
        "dropped_unsupervised_replay": 0,
        "max_kept_direct_tokens": None,
        "max_kept_prefix_tokens": None,
    }
    kept_direct_raw = list(direct_raw)
    kept_prefix_raw = list(prefix_raw)
    if tokenizer is not None and max_seq_length is not None:
        filtered_d: list[dict[str, Any]] = []
        filtered_p: list[dict[str, Any]] = []
        max_d_tok = 0
        max_p_tok = 0
        for d_row, p_row in zip(direct_raw, prefix_raw):
            d_msgs = normalize_chat_record(d_row, min_assistant_chars=1)
            p_msgs = normalize_chat_record(p_row, min_assistant_chars=1)
            assert d_msgs is not None and p_msgs is not None
            d_ex = build_assistant_masked_example(
                tokenizer,
                d_msgs,
                max_seq_length=max_seq_length,
                disable_thinking=disable_thinking,
            )
            p_ex = build_assistant_masked_example(
                tokenizer,
                p_msgs,
                max_seq_length=max_seq_length,
                disable_thinking=disable_thinking,
            )
            if d_ex["truncated"] or p_ex["truncated"]:
                token_filter_stats["dropped_overlong_long_pairs"] += 1
                continue
            if d_ex["supervised_tokens"] <= 0 or p_ex["supervised_tokens"] <= 0:
                token_filter_stats["dropped_unsupervised_long_pairs"] += 1
                continue
            max_d_tok = max(max_d_tok, len(d_ex["input_ids"]))
            max_p_tok = max(max_p_tok, len(p_ex["input_ids"]))
            filtered_d.append(d_row)
            filtered_p.append(p_row)
        if not filtered_d:
            raise ValueError(f"All {len(direct_raw)} long pairs exceeded max_seq_length={max_seq_length} or had 0 supervised tokens.")
        kept_direct_raw = filtered_d
        kept_prefix_raw = filtered_p
        token_filter_stats["max_kept_direct_tokens"] = max_d_tok
        token_filter_stats["max_kept_prefix_tokens"] = max_p_tok

    # Load, normalize, deduplicate, and leakage-filter optional general replay (ALL turns checked)
    replay_pool: list[dict[str, Any]] = []
    replay_seen_prompts: set[str] = set()
    replay_stats = {
        "files_loaded": 0,
        "raw_records": 0,
        "dropped_invalid_or_overlong": 0,
        "dropped_leakage": 0,
        "dropped_duplicate": 0,
    }
    if replay_paths:
        replay_files = iter_input_files(replay_paths)
        replay_stats["files_loaded"] = len(replay_files)
        for rf in replay_files:
            recs = load_jsonl_or_json(rf)
            replay_stats["raw_records"] += len(recs)
            for idx, rec in enumerate(recs):
                msgs = normalize_chat_record(rec, max_total_chars=replay_max_chars)
                if msgs is None:
                    replay_stats["dropped_invalid_or_overlong"] += 1
                    continue
                user_turns_key = "\n\x00\n".join(
                    _norm_leak_text(m["content"]) for m in msgs if m["role"] == "user"
                )
                key = hashlib.sha256(user_turns_key.encode("utf-8")).hexdigest()
                if key in replay_seen_prompts:
                    replay_stats["dropped_duplicate"] += 1
                    continue
                ok, _ = check_messages_leakage(msgs, leakage_index)
                if not ok:
                    replay_stats["dropped_leakage"] += 1
                    continue
                if tokenizer is not None and max_seq_length is not None:
                    r_ex = build_assistant_masked_example(
                        tokenizer,
                        msgs,
                        max_seq_length=max_seq_length,
                        disable_thinking=disable_thinking,
                    )
                    if r_ex["truncated"]:
                        token_filter_stats["dropped_overlong_replay"] += 1
                        continue
                    if r_ex["supervised_tokens"] <= 0:
                        token_filter_stats["dropped_unsupervised_replay"] += 1
                        continue
                replay_seen_prompts.add(key)
                replay_pool.append(
                    {
                        "messages": msgs,
                        "meta": {
                            "source": "general_replay",
                            "replay_file": rf.name,
                            "replay_id": f"{rf.stem}_{idx:06d}",
                        },
                    }
                )

    rng = random.Random(seed)
    rng.shuffle(replay_pool)

    target_replay = 0
    if replay_pool:
        if replay_count is not None:
            target_replay = min(len(replay_pool), max(0, replay_count))
        elif replay_ratio is not None:
            target_replay = min(len(replay_pool), max(0, int(round(len(kept_direct_raw) * replay_ratio))))
        else:
            target_replay = len(replay_pool)
    selected_replay = replay_pool[:target_replay]

    # Stratified train/val split: split long pairs and replay separately so val reflects both groups cleanly
    n_long = len(kept_direct_raw)
    long_indices = list(range(n_long))
    rng.shuffle(long_indices)
    n_long_val = int(round(n_long * val_ratio)) if (val_ratio > 0 and n_long >= 2) else 0
    if val_ratio > 0 and n_long >= 2 and n_long_val == 0:
        n_long_val = 1
    long_val_idx = long_indices[:n_long_val]
    long_train_idx = long_indices[n_long_val:]

    n_rep = len(selected_replay)
    rep_indices = list(range(n_rep))
    rng.shuffle(rep_indices)
    n_rep_val = int(round(n_rep * val_ratio)) if (val_ratio > 0 and n_rep >= 2) else 0
    rep_val_idx = rep_indices[:n_rep_val]
    rep_train_idx = rep_indices[n_rep_val:]

    def _tag_long(row: dict[str, Any], variant: str) -> dict[str, Any]:
        norm_msgs = normalize_chat_record(row, min_assistant_chars=1)
        assert norm_msgs is not None
        meta = dict(row.get("meta") or {})
        canonical_sid = _extract_plain_str(meta.get("spec_id"))
        assert canonical_sid is not None
        meta.pop("replay_id", None)
        meta["spec_id"] = canonical_sid
        meta["source"] = "contractflow_self_bootstrap"
        meta["variant"] = variant
        return {"messages": norm_msgs, "meta": meta}

    # Build aligned train/val pairs and shuffle ONCE with shared permutation
    train_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = [
        (_tag_long(kept_direct_raw[i], "direct"), _tag_long(kept_prefix_raw[i], "contract_prefix"))
        for i in long_train_idx
    ] + [
        (selected_replay[i], selected_replay[i])
        for i in rep_train_idx
    ]
    val_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = [
        (_tag_long(kept_direct_raw[i], "direct"), _tag_long(kept_prefix_raw[i], "contract_prefix"))
        for i in long_val_idx
    ] + [
        (selected_replay[i], selected_replay[i])
        for i in rep_val_idx
    ]
    rng.shuffle(train_pairs)
    rng.shuffle(val_pairs)

    direct_train = [d for d, _ in train_pairs]
    prefix_train = [p for _, p in train_pairs]
    direct_val = [d for d, _ in val_pairs]
    prefix_val = [p for _, p in val_pairs]

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    p_direct_train = out_path / "direct_train.jsonl"
    p_direct_val = out_path / "direct_val.jsonl"
    p_prefix_train = out_path / "contract_prefix_train.jsonl"
    p_prefix_val = out_path / "contract_prefix_val.jsonl"

    _write_jsonl(p_direct_train, direct_train)
    _write_jsonl(p_direct_val, direct_val)
    _write_jsonl(p_prefix_train, prefix_train)
    _write_jsonl(p_prefix_val, prefix_val)

    dataset_info = {
        "contractflow_direct_train": {
            "file_name": p_direct_train.name,
            "formatting": "sharegpt",
            "columns": {"messages": "messages"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant", "system_tag": "system"},
        },
        "contractflow_direct_val": {
            "file_name": p_direct_val.name,
            "formatting": "sharegpt",
            "columns": {"messages": "messages"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant", "system_tag": "system"},
        },
        "contractflow_prefix_train": {
            "file_name": p_prefix_train.name,
            "formatting": "sharegpt",
            "columns": {"messages": "messages"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant", "system_tag": "system"},
        },
        "contractflow_prefix_val": {
            "file_name": p_prefix_val.name,
            "formatting": "sharegpt",
            "columns": {"messages": "messages"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant", "system_tag": "system"},
        },
    }
    (out_path / "dataset_info.json").write_text(
        json.dumps(dataset_info, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    manifest = {
        "seed": seed,
        "val_ratio": val_ratio,
        "pair_audit": pair_audit,
        "token_filter": token_filter_stats,
        "leakage_references_loaded": leakage_index["total_prompts"],
        "long_leak_hits": long_leak_hits,
        "replay_stats": {
            **replay_stats,
            "pool_available": len(replay_pool),
            "selected_count": len(selected_replay),
        },
        "splits": {
            "train_total": len(train_pairs),
            "train_long": len(long_train_idx),
            "train_replay": len(rep_train_idx),
            "val_total": len(val_pairs),
            "val_long": len(long_val_idx),
            "val_replay": len(rep_val_idx),
        },
        "char_stats": {
            "direct_train": _record_char_stats(direct_train),
            "contract_prefix_train": _record_char_stats(prefix_train),
            "direct_val": _record_char_stats(direct_val),
            "contract_prefix_val": _record_char_stats(prefix_val),
        },
        "long_by_bucket": dict(Counter(str((r.get("meta") or {}).get("bucket", "unknown")) for r in kept_direct_raw)),
        "long_by_language": dict(Counter(str((r.get("meta") or {}).get("language", "unknown")) for r in kept_direct_raw)),
        "long_by_length_tier": dict(Counter(str((r.get("meta") or {}).get("length_tier", "unknown")) for r in kept_direct_raw)),
        "files": {
            "direct_train": {"path": str(p_direct_train), "sha256": sha256_file(p_direct_train)},
            "direct_val": {"path": str(p_direct_val), "sha256": sha256_file(p_direct_val)},
            "contract_prefix_train": {"path": str(p_prefix_train), "sha256": sha256_file(p_prefix_train)},
            "contract_prefix_val": {"path": str(p_prefix_val), "sha256": sha256_file(p_prefix_val)},
        },
    }
    (out_path / "mix_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


# Completely disjoint leading/trailing ASCII classes so BPE tokenizers NEVER share a boundary token across A & B.
_SENTINEL_A = "X9Q7Z3M1K5V8B2N4"
_SENTINEL_B = "q6r2p8j4t0h3d7lk"
_LEADING_THINK_BLOCK_RE = re.compile(r"^\s*<think>([\s\S]*?)</think>\s*", flags=re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"^\s*<think>(?!.*?</think>)", flags=re.IGNORECASE | re.DOTALL)
_OPEN_CONTRACT_EXACT_RE = re.compile(r"^\s*<contract>", flags=re.IGNORECASE)
_CLOSE_CONTRACT_EXACT_RE = re.compile(r"\s*</contract>", flags=re.IGNORECASE)
_FALLBACK_CONTRACT_BLOCK_RE = re.compile(r"^\s*(<contract>[\s\S]*?</contract>)", flags=re.IGNORECASE)
_JSON_RAW_DECODER = json.JSONDecoder()


def _find_close_contract_outside_json_strings(text: str, start: int) -> re.Match[str] | None:
    """Find a `</contract>` tag at or after `start` while skipping over JSON double-quoted string literals."""
    i = start
    n = len(text)
    in_string = False
    escaped = False
    while i < n:
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            i += 1
            continue
        if ch == "<":
            m_close = _CLOSE_CONTRACT_EXACT_RE.match(text, i)
            if m_close:
                return m_close
        i += 1
    return None


def split_leading_contract_prefix(text: str) -> tuple[str | None, str]:
    """Split a leading `<contract>...</contract>` block from `text` without truncating on `</contract>` inside JSON strings.

    Returns `(contract_block, remainder)` where `contract_block` is `None` if `text` does not start with a closed
    `<contract>...</contract>` block. When the block body starts with `{`, uses `json.JSONDecoder().raw_decode`
    (and a JSON-string-aware scanner if JSON is malformed/truncated) so literal `</contract>` inside JSON string
    values is never mistaken for the outer closing tag.
    """
    m_open = _OPEN_CONTRACT_EXACT_RE.match(text)
    if not m_open:
        return None, text

    ws_pos = m_open.end()
    n = len(text)
    while ws_pos < n and text[ws_pos].isspace():
        ws_pos += 1

    if ws_pos < n and text[ws_pos] == "{":
        try:
            _, json_end = _JSON_RAW_DECODER.raw_decode(text, ws_pos)
        except json.JSONDecodeError:
            json_end = -1
        if json_end > ws_pos:
            m_close = _CLOSE_CONTRACT_EXACT_RE.match(text, json_end)
            if m_close:
                contract_block = text[m_open.start() : m_close.end()].strip()
                return contract_block, text[m_close.end() :]
            # Valid JSON object was decoded without an outer closing </contract>; do NOT fall back to
            # regex matching, which could wrongly match a literal `</contract>` inside a JSON string value.
            return None, text
        # Malformed/truncated JSON starting with `{`: scan outside double-quoted strings only so an
        # unclosed JSON string containing literal `</contract>` is never truncated at the inner tag.
        m_close_scanned = _find_close_contract_outside_json_strings(text, ws_pos)
        if m_close_scanned:
            contract_block = text[m_open.start() : m_close_scanned.end()].strip()
            return contract_block, text[m_close_scanned.end() :]
        return None, text

    m_fallback = _FALLBACK_CONTRACT_BLOCK_RE.match(text)
    if m_fallback:
        return m_fallback.group(1).strip(), text[m_fallback.end() :]
    return None, text


_OPEN_CONTRACT_TAG_RE = re.compile(r"^\s*<contract\b", flags=re.IGNORECASE)


def extract_contract_prefix_telemetry(
    raw_text: str,
    *,
    strip_prefix: bool,
) -> tuple[str, dict[str, Any]]:
    """Inspect (and optionally strip) a leading `<contract>...</contract>` block with rich telemetry.

    Uses JSON-string-aware `split_leading_contract_prefix` so literal `</contract>` inside JSON strings
    never truncates the contract block. Always records closed/unclosed prefix emission, JSON validity,
    prefix character length, and preserves the exact `<contract>...</contract>` block for analysis.
    """
    text_str = str(raw_text or "")
    contract_block, remainder = split_leading_contract_prefix(text_str)
    has_closed = contract_block is not None
    has_open = bool(_OPEN_CONTRACT_TAG_RE.match(text_str))
    has_unclosed = has_open and not has_closed
    has_any = has_closed or has_open

    valid_json: bool | None = None
    if contract_block is not None:
        inner = re.sub(r"^\s*<contract>\s*", "", contract_block, count=1, flags=re.IGNORECASE)
        inner = re.sub(r"\s*</contract>\s*$", "", inner, count=1, flags=re.IGNORECASE).strip()
        try:
            parsed = json.loads(inner)
            valid_json = isinstance(parsed, dict)
        except Exception:
            valid_json = False

    was_stripped = bool(strip_prefix and has_closed)
    final_text = remainder.strip() if was_stripped else text_str.strip()
    telemetry = {
        "has_contract_prefix": has_any,
        "has_unclosed_contract_prefix": has_unclosed,
        "stripped_contract_prefix": was_stripped,
        "contract_prefix_chars": len(contract_block) if contract_block is not None else 0,
        "contract_prefix_valid_json": valid_json,
        "contract_prefix": contract_block,
    }
    return final_text, telemetry



def _extract_leading_think_blocks(text: str) -> tuple[list[str], str, bool]:
    """Extract all consecutive leading `<think>...</think>` blocks; return `(think_chunks, cleaned, has_unclosed)`."""
    cleaned = text
    chunks: list[str] = []
    while True:
        m_think = _LEADING_THINK_BLOCK_RE.match(cleaned)
        if not m_think:
            break
        chunks.append(m_think.group(1).strip())
        cleaned = cleaned[m_think.end() :]
    has_unclosed = bool(_UNCLOSED_THINK_RE.match(cleaned))
    return chunks, cleaned, has_unclosed


def _strip_leading_think_blocks(text: str) -> tuple[str, bool, bool]:
    """Strip all leading `<think>...</think>` blocks; return `(cleaned, had_think, has_unclosed_think)`."""
    chunks, cleaned, has_unclosed = _extract_leading_think_blocks(text)
    return cleaned, bool(chunks), has_unclosed


def _prepare_messages_for_template(
    messages: Sequence[dict[str, Any]],
    *,
    disable_thinking: bool,
) -> tuple[list[dict[str, Any]], set[int]]:
    """Sanitize assistant turns for Qwen3/3.5 and general chat templates before tokenization.

    Official Qwen3/3.5 chat_template.jinja checks:
        {%- if message.reasoning_content is string %}
            {%- set reasoning_content = message.reasoning_content %}
        {%- else %}
            {%- if '</think>' in content %}
                {%- set reasoning_content = content.split('</think>')[0].rstrip('\\n').split('<think>')[-1].lstrip('\\n') %}
                {%- set content = content.split('</think>')[-1].lstrip('\\n') %}
            {%- endif %}
        {%- endif %}
    Without an explicit string `reasoning_content`, ANY assistant message mentioning `</think>` in its body
    (including `<contract>...</contract>` followed by prose mentioning `</think>` or `<think>...</think>`)
    causes the Qwen template to delete/swallow `<contract>` and move text into `<think>...</think>`.

    Therefore:
    - When `disable_thinking=True`: strip all leading `<think>...</think>` blocks from assistant content
      BOTH at the start of the turn AND immediately after a leading `<contract>...</contract>` prefix
      (marking think-only or unclosed `<think>` turns in `skip_turn_indices` so they stay masked with -100,
      while preserving pure-XML `<contract>...</contract>` replay answers that have no post-contract `<think>`),
      and ALWAYS set `reasoning_content=""` so Qwen renders an empty `<think>\\n\\n</think>\\n\\n` header
      matching non-thinking inference and NEVER splits content on `</think>` or puts reasoning text into loss.
    - When `disable_thinking=False`: preserve explicit non-empty `reasoning_content` (or extract leading
      `<think>...</think>` blocks either at the start of the turn OR immediately after `<contract>...</contract>`
      into `reasoning_content` so Direct and Prefix place identical reasoning blocks in the exact same `<think>`
      slot, while masking unclosed `<think>` turns in `skip_turn_indices`), and otherwise set `reasoning_content=""`
      so interior `</think>` tags still never swallow `<contract>`.
    """
    prepared: list[dict[str, Any]] = []
    skip_turn_indices: set[int] = set()
    for idx, raw_turn in enumerate(messages):
        turn = dict(raw_turn)
        if turn.get("role") != "assistant":
            prepared.append(turn)
            continue

        raw_content = str(turn.get("content", ""))
        if disable_thinking:
            cleaned, had_leading_think, has_unclosed = _strip_leading_think_blocks(raw_content)
            if has_unclosed or not cleaned.strip():
                skip_turn_indices.add(idx)
                turn["content"] = ""
                turn["reasoning_content"] = ""
            else:
                contract_block, post_body = split_leading_contract_prefix(cleaned)
                if contract_block is not None:
                    post_cleaned, had_post_think, has_post_unclosed = _strip_leading_think_blocks(post_body)
                    if has_post_unclosed or (had_post_think and not post_cleaned.strip()):
                        skip_turn_indices.add(idx)
                        turn["content"] = ""
                        turn["reasoning_content"] = ""
                    elif had_post_think:
                        turn["content"] = f"{contract_block}\n\n{post_cleaned.strip()}"
                        turn["reasoning_content"] = ""
                    else:
                        # Preserves both normal Contract-Prefix samples and pure-XML `<contract>...</contract>` replay answers
                        turn["content"] = cleaned.strip() if had_leading_think else raw_content
                        turn["reasoning_content"] = ""
                else:
                    turn["content"] = cleaned.strip() if had_leading_think else raw_content
                    turn["reasoning_content"] = ""
        else:
            existing_rc = turn.get("reasoning_content")
            if isinstance(existing_rc, str) and existing_rc.strip():
                turn["reasoning_content"] = existing_rc
            else:
                lead_chunks, lead_cleaned, lead_has_unclosed = _extract_leading_think_blocks(raw_content)
                if lead_has_unclosed:
                    skip_turn_indices.add(idx)
                    turn["content"] = ""
                    turn["reasoning_content"] = ""
                elif lead_chunks:
                    turn["reasoning_content"] = "\n\n".join(c for c in lead_chunks if c)
                    turn["content"] = lead_cleaned.lstrip("\r\n")
                else:
                    contract_block, post_body = split_leading_contract_prefix(raw_content)
                    if contract_block is not None:
                        post_chunks, post_cleaned, post_has_unclosed = _extract_leading_think_blocks(post_body)
                        if post_has_unclosed:
                            skip_turn_indices.add(idx)
                            turn["content"] = ""
                            turn["reasoning_content"] = ""
                        elif post_chunks:
                            turn["reasoning_content"] = "\n\n".join(c for c in post_chunks if c)
                            post_answer = post_cleaned.lstrip("\r\n")
                            turn["content"] = f"{contract_block}\n\n{post_answer}" if post_answer else contract_block
                        else:
                            turn["reasoning_content"] = ""
                    else:
                        turn["reasoning_content"] = ""
        prepared.append(turn)
    return prepared, skip_turn_indices


def _apply_template_ids(
    tokenizer: Any,
    messages: Sequence[dict[str, Any]],
    *,
    add_generation_prompt: bool,
    disable_thinking: bool,
    _already_prepared: bool = False,
) -> list[int]:
    templated_messages: Sequence[dict[str, Any]]
    if _already_prepared:
        templated_messages = messages
    else:
        templated_messages, _ = _prepare_messages_for_template(messages, disable_thinking=disable_thinking)
    kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": add_generation_prompt,
    }
    if disable_thinking:
        kwargs["enable_thinking"] = False
    try:
        out = tokenizer.apply_chat_template(templated_messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        out = tokenizer.apply_chat_template(templated_messages, **kwargs)
    if isinstance(out, dict):
        out = out["input_ids"]
    if hasattr(out, "input_ids"):
        out = out.input_ids
    if out and isinstance(out[0], list):
        out = out[0]
    return [int(x) for x in out]


def _lcp_len(a: Sequence[int], b: Sequence[int]) -> int:
    limit = min(len(a), len(b))
    k = 0
    while k < limit and a[k] == b[k]:
        k += 1
    return k


def _lcs_len(a: Sequence[int], b: Sequence[int], *, max_len: int) -> int:
    limit = min(len(a), len(b), max_len)
    k = 0
    while k < limit and a[len(a) - 1 - k] == b[len(b) - 1 - k]:
        k += 1
    return k


def _assistant_turn_eos_tokens(tokenizer: Any, *, disable_thinking: bool) -> list[int]:
    """Determine the exact closing token suffix of an assistant turn (e.g., <|im_end|>\\n) via disjoint sentinels."""
    probe_a = _apply_template_ids(
        tokenizer,
        [{"role": "user", "content": "u"}, {"role": "assistant", "content": _SENTINEL_A, "reasoning_content": ""}],
        add_generation_prompt=False,
        disable_thinking=disable_thinking,
        _already_prepared=True,
    )
    probe_b = _apply_template_ids(
        tokenizer,
        [{"role": "user", "content": "u"}, {"role": "assistant", "content": _SENTINEL_B, "reasoning_content": ""}],
        add_generation_prompt=False,
        disable_thinking=disable_thinking,
        _already_prepared=True,
    )
    lcp = _lcp_len(probe_a, probe_b)
    lcs = _lcs_len(probe_a, probe_b, max_len=min(len(probe_a), len(probe_b)) - lcp)
    return probe_a[len(probe_a) - lcs :] if lcs > 0 else []


def build_assistant_masked_example(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    max_seq_length: int = 36_864,
    disable_thinking: bool = True,
) -> dict[str, Any]:
    """Tokenize a multi-turn chat example and mask ALL non-assistant tokens with -100.

    Locates each assistant turn in-place inside the FULL conversation using disjoint non-empty
    sentinel substitutions (never substring searching across the sequence). This guarantees:
    1) User/system tokens can NEVER receive loss—even when user text is identical to assistant text.
    2) Official Qwen3/3.5 chat templates receive explicit `reasoning_content=""` on non-thinking turns
       so interior `</think>` tags in prose NEVER swallow `<contract>...</contract>` prefixes or leak
       reasoning into loss.
    3) Leading `<think>...</think>` reasoning traces inside replay turns are stripped before templating
       when `disable_thinking=True` (and think-only / unclosed `<think>` turns stay fully masked with -100).
    4) Sentinels share zero leading/trailing BPE tokens, so leading reply tokens (e.g. 'CF...') are never skipped.
    """
    if max_seq_length <= 0:
        raise ValueError("max_seq_length must be positive")
    prepared_messages, skip_turn_indices = _prepare_messages_for_template(
        messages,
        disable_thinking=disable_thinking,
    )
    full_ids = _apply_template_ids(
        tokenizer,
        prepared_messages,
        add_generation_prompt=False,
        disable_thinking=disable_thinking,
        _already_prepared=True,
    )
    labels = [-100] * len(full_ids)
    eos_tokens = _assistant_turn_eos_tokens(tokenizer, disable_thinking=disable_thinking)

    for idx, turn in enumerate(prepared_messages):
        if turn["role"] != "assistant":
            continue
        if idx in skip_turn_indices:
            continue

        # Substitute turn `idx` in-place with disjoint sentinels on the exact same sanitized conversation
        msg_a = [dict(m) for m in prepared_messages]
        msg_b = [dict(m) for m in prepared_messages]
        if disable_thinking:
            msg_a[idx] = {"role": "assistant", "content": _SENTINEL_A, "reasoning_content": ""}
            msg_b[idx] = {"role": "assistant", "content": _SENTINEL_B, "reasoning_content": ""}
        else:
            msg_a[idx] = {"role": "assistant", "content": _SENTINEL_A, "reasoning_content": _SENTINEL_A}
            msg_b[idx] = {"role": "assistant", "content": _SENTINEL_B, "reasoning_content": _SENTINEL_B}

        ids_a = _apply_template_ids(
            tokenizer,
            msg_a,
            add_generation_prompt=False,
            disable_thinking=disable_thinking,
            _already_prepared=True,
        )
        ids_b = _apply_template_ids(
            tokenizer,
            msg_b,
            add_generation_prompt=False,
            disable_thinking=disable_thinking,
            _already_prepared=True,
        )
        # Because _SENTINEL_A and _SENTINEL_B have disjoint leading/trailing chars, lcp_ab and lcs_ab
        # locate the exact template prefix and closing suffix without consuming any content tokens.
        lcp_ab = _lcp_len(ids_a, ids_b)
        lcs_ab = _lcs_len(ids_a, ids_b, max_len=min(len(ids_a), len(ids_b)) - lcp_ab)

        prefix_ref = ids_a[:lcp_ab]
        if full_ids[:lcp_ab] == prefix_ref:
            span_start = lcp_ab
        else:
            span_start = _lcp_len(full_ids, prefix_ref)

        suffix_ref = ids_a[len(ids_a) - lcs_ab :] if lcs_ab > 0 else []
        if lcs_ab > 0 and len(full_ids) - span_start >= lcs_ab and full_ids[len(full_ids) - lcs_ab :] == suffix_ref:
            suffix_len = lcs_ab
        else:
            suffix_len = _lcs_len(full_ids, suffix_ref, max_len=min(lcs_ab, len(full_ids) - span_start))
        content_end = len(full_ids) - suffix_len

        span_end = content_end
        if eos_tokens and full_ids[content_end : content_end + len(eos_tokens)] == eos_tokens:
            span_end = content_end + len(eos_tokens)

        for pos in range(span_start, min(span_end, len(full_ids))):
            labels[pos] = full_ids[pos]

    truncated = len(full_ids) > max_seq_length
    if truncated:
        full_ids = full_ids[:max_seq_length]
        labels = labels[:max_seq_length]

    supervised_tokens = sum(1 for y in labels if y != -100)
    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
        "truncated": truncated,
        "supervised_tokens": supervised_tokens,
    }

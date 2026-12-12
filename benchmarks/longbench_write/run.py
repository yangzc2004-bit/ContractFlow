from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contractflow.core import (
    DocumentContract,
    FlowConfig,
    compile_sparse_contract,
    run_contractflow,
)
from contractflow.io_utils import extract_json_object
from contractflow.llm import ChatModel, OpenAICompatibleClient, completion_history


QUALITY_DIMS: tuple[str, ...] = (
    "Relevance",
    "Accuracy",
    "Coherence",
    "Clarity",
    "Breadth and Depth",
    "Reading Experience",
)

# Official LongBench-Write quality evaluation prompt (THUDM/LongWriter evaluation/judge.txt).
OFFICIAL_JUDGE_PROMPT = """You are an expert in evaluating text quality. Please evaluate the quality of an AI assistant's response to a user's writing request. Be as strict as possible.

You need to evaluate across the following six dimensions, with scores ranging from 1 to 5. The scoring criteria from 5 to 1 for each dimension are as follows:

1. Relevance: From content highly relevant and fully applicable to the user's request to completely irrelevant or inapplicable.

2. Accuracy: From content completely accurate with no factual errors or misleading information to content with numerous errors and highly misleading.

3. Coherence: From clear structure with smooth logical connections to disorganized structure with no coherence.

4. Clarity: From clear language, rich in detail, and easy to understand to confusing expression with minimal details.

5. Breadth and Depth: From both broad and deep content with a lot of information to seriously lacking breadth and depth with minimal information.

6. Reading Experience: From excellent reading experience, engaging and easy to understand content to very poor reading experience, boring and hard to understand content.

Please evaluate the quality of the following response to a user's request according to the above requirements.

<User Request>

$INST$

</User Request>

<Response>

$RESPONSE$

</Response>

Please evaluate the quality of the response. You must first provide a brief analysis of its quality, then give a comprehensive analysis with scores for each dimension. The output must strictly follow the JSON format: {"Analysis": ..., "Relevance": ..., "Accuracy": ..., "Coherence": ..., "Clarity": ..., "Breadth and Depth": ..., "Reading Experience": ...}. You do not need to consider whether the response meets the user's length requirements in your evaluation. Ensure that only one integer between 1 and 5 is output for each dimension score."""


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def load_env(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        os.environ.setdefault(name.strip(), value.strip())


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_longbench_write(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for idx, raw in enumerate(handle):
            s = raw.strip()
            if not s:
                continue
            rec = json.loads(s)
            rows.append(
                {
                    "index": idx,
                    "id": f"lbw_{idx:03d}",
                    "prompt": str(rec["prompt"]),
                    "type": str(rec.get("type", "")),
                    "length": int(rec["length"]),
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Official LongBench-Write metrics (THUDM/LongWriter pred.py & eval_length.py)
# ---------------------------------------------------------------------------

def official_count_words(text: str) -> int:
    """Official LongBench-Write length counter: CJK chars + ASCII English words."""
    cjk = re.findall(r"[\u4e00-\u9fff]", text)
    eng = re.findall(r"\b[a-zA-Z]+\b", text)
    return len(cjk) + len(eng)


def official_length_score(required: float, actual: float) -> float:
    """Official LongBench-Write piecewise length score S_l in [0, 100]."""
    if required <= 0 or actual <= 0:
        return 0.0
    if actual > required:
        return 100.0 * max(0.0, 1.0 - (actual / required - 1.0) / 3.0)
    return 100.0 * max(0.0, 1.0 - (required / actual - 1.0) / 2.0)


def length_bin_name(required_length: int) -> str:
    if required_length < 500:
        return "[0,500)"
    if required_length < 2_000:
        return "[500,2k)"
    if required_length < 4_000:
        return "[2k,4k)"
    return "[4k,20k)"


def repetition_rate(text: str) -> float:
    """Fraction of repeated 8-word English n-grams or 16-char CJK n-grams."""
    words = re.findall(r"[a-z0-9']+", text.lower())
    cjk = "".join(re.findall(r"[\u4e00-\u9fff]", text))
    scores: list[float] = []
    if len(words) >= 40:
        grams = [tuple(words[i : i + 8]) for i in range(len(words) - 7)]
        seen: dict[tuple[str, ...], int] = {}
        for g in grams:
            seen[g] = seen.get(g, 0) + 1
        repeated = sum(c - 1 for c in seen.values() if c > 1)
        scores.append(repeated / max(1, len(grams)))
    if len(cjk) >= 60:
        grams_c = [cjk[i : i + 16] for i in range(len(cjk) - 15)]
        seen_c: dict[str, int] = {}
        for g in grams_c:
            seen_c[g] = seen_c.get(g, 0) + 1
        repeated_c = sum(c - 1 for c in seen_c.values() if c > 1)
        scores.append(repeated_c / max(1, len(grams_c)))
    return round(max(scores, default=0.0), 4)


def strip_contract_prefix(text: str) -> tuple[str, bool]:
    """Strip optional <contract>...</contract> prefix emitted by Contract-Prefix SFT models."""
    from posttrain.sft_data import split_leading_contract_prefix

    contract_block, remainder = split_leading_contract_prefix(str(text or ""))
    if contract_block is not None:
        return remainder.strip(), True
    return str(text or "").strip(), False


# ---------------------------------------------------------------------------
# General prompt-only target length extraction (zero benchmark metadata leakage)
# ---------------------------------------------------------------------------

_CN_DIGITS = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "兩": 2,
    "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
_CN_UNITS = {"十": 10, "百": 100, "千": 1_000, "万": 10_000, "萬": 10_000}


def parse_chinese_number(token: str) -> int | None:
    token = token.strip()
    if not token:
        return None
    if re.fullmatch(r"\d+(?:\.\d+)?", token):
        return int(round(float(token)))
    # Handle forms like "1.5万", "2千"
    mixed = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([十百千万萬])", token)
    if mixed:
        return int(round(float(mixed.group(1)) * _CN_UNITS[mixed.group(2)]))
    # Handle colloquial "两千五" (= 2500), "一万二" (= 12000), "三千八" (= 3800)
    short_tail = re.fullmatch(r"([一二两兩三四五六七八九])([千万萬])([一二两兩三四五六七八九])", token)
    if short_tail:
        head = _CN_DIGITS[short_tail.group(1)] * _CN_UNITS[short_tail.group(2)]
        tail_unit = _CN_UNITS[short_tail.group(2)] // 10
        return head + _CN_DIGITS[short_tail.group(3)] * tail_unit

    total = 0
    section = 0
    num = 0
    saw_any = False
    for ch in token:
        if ch in _CN_DIGITS:
            num = _CN_DIGITS[ch]
            saw_any = True
        elif ch in ("万", "萬"):
            section = (section + num) if (section + num) > 0 else 1
            total += section * 10_000
            section = 0
            num = 0
            saw_any = True
        elif ch in _CN_UNITS:
            unit = _CN_UNITS[ch]
            val = num if num > 0 else 1
            section += val * unit
            num = 0
            saw_any = True
        else:
            return None
    if not saw_any:
        return None
    result = total + section + num
    return result if result > 0 else None


def extract_prompt_target_length(prompt: str) -> int | None:
    """Parse requested target word/character count strictly from prompt text."""
    candidates: list[int] = []

    # 1. Explicit English numeric length specs: "4000 words", "4,000-word", "10k words", "2000 to 3000 words"
    masked = prompt
    for m in re.finditer(
        r"\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*([kK])?\s*(?:[-–~]|to)\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*([kK])?\s*"
        r"(?:words?|characters?|chars?)\b",
        masked,
        flags=re.IGNORECASE,
    ):
        a = float(m.group(1).replace(",", "")) * (1000.0 if m.group(2) else 1.0)
        b = float(m.group(3).replace(",", "")) * (1000.0 if m.group(4) else 1.0)
        if 50 <= max(a, b) <= 100_000:
            candidates.append(int(round((a + b) / 2.0)))
    masked = re.sub(
        r"\b\d+(?:,\d{3})*(?:\.\d+)?\s*[kK]?\s*(?:[-–~]|to)\s*\d+(?:,\d{3})*(?:\.\d+)?\s*[kK]?\s*"
        r"(?:words?|characters?|chars?)\b",
        " ",
        masked,
        flags=re.IGNORECASE,
    )

    for m in re.finditer(
        r"\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*([kK])?\s*[-\s]*"
        r"(?:words?|word\s+count|characters?|chars?)\b",
        masked,
        flags=re.IGNORECASE,
    ):
        val = float(m.group(1).replace(",", "")) * (1000.0 if m.group(2) else 1.0)
        if 50 <= val <= 100_000:
            candidates.append(int(round(val)))

    # 2. Chinese range & numeric specs: "100至200字", "4000-5000字", "不少于4000字", "5000字以上", "五千字", "一万字"
    for m in re.finditer(
        r"(\d+(?:,\d{3})*(?:\.\d+)?[千万萬]?)\s*(?:[-–~到至])\s*(\d+(?:,\d{3})*(?:\.\d+)?[千万萬]?)\s*(?:余|多|左右)?\s*[字词]",
        masked,
    ):
        a = parse_chinese_number(m.group(1).replace(",", ""))
        b = parse_chinese_number(m.group(2).replace(",", ""))
        if a and b and 50 <= max(a, b) <= 100_000:
            candidates.append(int(round((a + b) / 2.0)))
    masked = re.sub(
        r"\d+(?:,\d{3})*(?:\.\d+)?[千万萬]?\s*(?:[-–~到至])\s*\d+(?:,\d{3})*(?:\.\d+)?[千万萬]?\s*(?:余|多|左右)?\s*[字词]",
        " ",
        masked,
    )

    for m in re.finditer(
        r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*([kK])?\s*(?:余|多|左右|以上|以内)?\s*(?:个)?\s*[字词]",
        masked,
    ):
        val = float(m.group(1).replace(",", "")) * (1000.0 if m.group(2) else 1.0)
        if 50 <= val <= 100_000:
            candidates.append(int(round(val)))

    for m in re.finditer(
        r"([一二两兩三四五六七八九十百千万萬\d\.]+)\s*(?:余|多|左右|以上|以内)?\s*(?:个)?\s*[字词]",
        masked,
    ):
        parsed = parse_chinese_number(m.group(1))
        if parsed and 50 <= parsed <= 100_000:
            candidates.append(parsed)

    # 3. Trailing "字数要求/字数：3000" or "length: 3000"
    for m in re.finditer(
        r"(?:字数(?:要求|限制)?|length(?:\s+requirement)?|word\s+count)\s*[:：为是]?\s*(?:约|大约|不少于|至少|大约为)?\s*(\d+(?:,\d{3})*)",
        prompt,
        flags=re.IGNORECASE,
    ):
        val = int(m.group(1).replace(",", ""))
        if 50 <= val <= 100_000:
            candidates.append(val)

    # 4. Page-count specifications: "50-page novel", "20 pages", "10页" (~200 words/page)
    for m in re.finditer(r"\b(\d+)\s*[-\s]?pages?\b", prompt, flags=re.IGNORECASE):
        pages = int(m.group(1))
        if 1 <= pages <= 500:
            candidates.append(pages * 200)
    for m in re.finditer(r"(\d+|[一二两兩三四五六七八九十百]+)\s*页", prompt):
        pages = parse_chinese_number(m.group(1))
        if pages and 1 <= pages <= 500:
            candidates.append(pages * 200)

    # 5. Multiplicative per-unit length: "分两部分写，各写1000字", "五篇...每篇400字", "5 sections, 500 words each"
    en_each = re.search(
        r"\b(\d+)\s+(?:parts?|sections?|chapters?|entries|days?|essays?|stories|paragraphs?)\b"
        r"[\s\S]{0,80}?\b(\d+(?:,\d{3})*)\s*words?\s+each\b",
        prompt,
        flags=re.IGNORECASE,
    )
    if en_each:
        mult = int(en_each.group(1)) * int(en_each.group(2).replace(",", ""))
        if 50 <= mult <= 100_000:
            candidates.append(mult)

    cn_each = re.search(
        r"([一二两兩三四五六七八九十百\d]+)\s*(?:个)?\s*(?:部分|篇|章|节|天|段)"
        r"[\s\S]{0,80}?(?:每(?:部分|篇|章|节|天|段)|各(?:写)?)\s*(?:约|大约|不少于|至少)?\s*"
        r"([一二两兩三四五六七八九十百千万萬\d,]+)\s*(?:余|多|左右)?\s*[字词]",
        prompt,
    )
    if cn_each:
        cnt = parse_chinese_number(cn_each.group(1))
        per = parse_chinese_number(cn_each.group(2).replace(",", ""))
        if cnt and per and 2 <= cnt <= 200 and 50 <= cnt * per <= 100_000:
            candidates.append(cnt * per)

    return max(candidates) if candidates else None


# ---------------------------------------------------------------------------
# Clean Markdown Renderer & Pure ContractFlow v2 Execution
# ---------------------------------------------------------------------------

_GENERIC_TITLE_RE = re.compile(
    r"^(?:section|chapter|part|unit|paragraph|第\s*\d+\s*[章节部分段])\s*\d*$",
    re.IGNORECASE,
)


def render_open_document(contract: DocumentContract, unit_texts: dict[int, str]) -> str:
    """Clean, natural Markdown assembly for open-ended bilingual writing (zero boilerplate headings)."""
    blocks: list[str] = []
    for unit in contract.units:
        body = unit_texts.get(unit.index, "").strip()
        if not body:
            continue
        title = re.sub(r"^#{1,6}\s*", "", (unit.title or "").strip()).strip()
        lines = body.splitlines()
        first_line = lines[0].strip() if lines else ""
        first_has_heading = bool(re.match(r"^#{1,6}\s+\S", first_line))
        if first_has_heading:
            blocks.append(body)
        elif title and not _GENERIC_TITLE_RE.match(title):
            # Strip accidental duplicate plain-text title line matching unit.title
            if first_line.strip("*#:： ").lower() == title.strip("*#:： ").lower():
                body = "\n".join(lines[1:]).strip()
            blocks.append(f"## {title}\n\n{body}")
        else:
            blocks.append(body)
    return "\n\n".join(blocks).strip()


def summarize_history_tokens(history: list[dict[str, Any]]) -> dict[str, int]:
    prompt_toks = 0
    comp_toks = 0
    total_toks = 0
    for item in history:
        usage = item.get("usage") if isinstance(item.get("usage"), dict) else {}
        p = int(item.get("prompt_tokens") or usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        c = int(item.get("completion_tokens") or usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        t = int(item.get("total_tokens") or usage.get("total_tokens") or (p + c))
        prompt_toks += p
        comp_toks += c
        total_toks += t
    return {
        "calls": len(history),
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "total_tokens": total_toks,
    }


def calibrate_open_contract(
    prompt: str,
    llm: ChatModel,
    *,
    target_length: int,
    cfg: FlowConfig,
    min_words_per_unit: int = 350,
    max_words_per_unit: int = 2_500,
) -> DocumentContract:
    """Compile a pure task-agnostic sparse contract and calibrate per-unit word budgets to target_length."""
    compiled = compile_sparse_contract(
        prompt,
        llm,
        total_units=None,
        unit_label=None,
        min_words=500,
        max_words=900,
        max_output_tokens=cfg.plan_max_output_tokens,
        retry_cap_tokens=cfg.plan_retry_cap_tokens,
    )
    actual_units = max(1, len(compiled.units))
    per_unit = target_length / actual_units
    if per_unit > max_words_per_unit:
        recommended_units = max(4, min(24, int(round(target_length / 1_000))))
        compiled = compile_sparse_contract(
            prompt,
            llm,
            total_units=recommended_units,
            unit_label=None,
            min_words=500,
            max_words=1_200,
            max_output_tokens=cfg.plan_max_output_tokens,
            retry_cap_tokens=cfg.plan_retry_cap_tokens,
        )
        actual_units = max(1, len(compiled.units))
    elif actual_units > 1 and per_unit < min_words_per_unit:
        recommended_units = max(2, min(12, int(round(target_length / 800))))
        if recommended_units < actual_units:
            compiled = compile_sparse_contract(
                prompt,
                llm,
                total_units=recommended_units,
                unit_label=None,
                min_words=500,
                max_words=1_000,
                max_output_tokens=cfg.plan_max_output_tokens,
                retry_cap_tokens=cfg.plan_retry_cap_tokens,
            )
            actual_units = max(1, len(compiled.units))

    avg_unit_len = max(150, min(max_words_per_unit, int(round(target_length / actual_units))))
    cal_min = max(120, int(round(avg_unit_len * 0.85)))
    cal_max = max(cal_min + 30, int(round(avg_unit_len * 1.05)))
    for unit in compiled.units:
        unit.min_words = cal_min
        unit.max_words = cal_max
    return compiled


def run_direct_lbw(
    item: dict[str, Any],
    llm: ChatModel,
    *,
    max_output_tokens: int,
    temperature: float,
    strip_prefix: bool = False,
) -> dict[str, Any]:
    from posttrain.sft_data import extract_contract_prefix_telemetry

    started = time.perf_counter()
    raw_text = llm.complete(
        item["prompt"],
        temperature=temperature,
        max_output_tokens=max_output_tokens,
    )
    elapsed = round(time.perf_counter() - started, 4)
    text, prefix_telemetry = extract_contract_prefix_telemetry(raw_text, strip_prefix=strip_prefix)
    hist = completion_history(llm)
    finish_reason = hist[-1].get("finish_reason") if hist else None
    resp_len = official_count_words(text)
    return {
        "id": item["id"],
        "index": item["index"],
        "prompt": item["prompt"],
        "type": item["type"],
        "length": item["length"],
        "system": "direct",
        "response": text,
        "response_length": resp_len,
        "length_score": round(official_length_score(item["length"], resp_len), 4),
        "repetition_rate": repetition_rate(text),
        "truncated": finish_reason == "length",
        "metadata": {
            "model": llm.model,
            "mode": "direct_single_pass",
            **prefix_telemetry,
            "elapsed_seconds": elapsed,
            "finish_reason": finish_reason,
            "token_summary": summarize_history_tokens(hist),
            "completion_history": hist,
        },
    }


def run_contractflow_lbw(
    item: dict[str, Any],
    llm: ChatModel,
    *,
    cfg: FlowConfig,
    cf_min_target_words: int = 2_000,
    direct_max_output_tokens: int = 32_768,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """Run ContractFlow on prompts requesting >= cf_min_target_words (exact LongWriter threshold)."""
    inferred_target = extract_prompt_target_length(item["prompt"])
    if inferred_target is None or inferred_target < cf_min_target_words:
        rec = run_direct_lbw(
            item,
            llm,
            max_output_tokens=direct_max_output_tokens,
            temperature=cfg.draft_temperature,
        )
        rec["system"] = "contractflow"
        rec["metadata"]["mode"] = "direct_below_threshold"
        rec["metadata"]["inferred_target_length"] = inferred_target
        return rec

    started = time.perf_counter()
    precompiled: DocumentContract | None = None
    ckpt_exists = checkpoint_path is not None and checkpoint_path.exists()
    if not ckpt_exists:
        precompiled = calibrate_open_contract(
            item["prompt"],
            llm,
            target_length=inferred_target,
            cfg=cfg,
        )

    res = run_contractflow(
        item["prompt"],
        llm,
        config=cfg,
        total_units=None,
        unit_label=None,
        precompiled_contract=precompiled,
        checkpoint_path=checkpoint_path,
        renderer=render_open_document,
    )
    elapsed = round(time.perf_counter() - started, 4)
    text = str(res["final_text"]).strip()
    resp_len = official_count_words(text)
    meta = dict(res["metadata"])
    meta["mode"] = "contractflow_open"
    meta["inferred_target_length"] = inferred_target
    meta["elapsed_seconds"] = elapsed
    meta["token_summary"] = summarize_history_tokens(meta.get("completion_history", []))
    return {
        "id": item["id"],
        "index": item["index"],
        "prompt": item["prompt"],
        "type": item["type"],
        "length": item["length"],
        "system": "contractflow",
        "response": text,
        "response_length": resp_len,
        "length_score": round(official_length_score(item["length"], resp_len), 4),
        "repetition_rate": repetition_rate(text),
        "truncated": False,
        "contract": res["contract"],
        "metadata": meta,
    }


# ---------------------------------------------------------------------------
# Official 6-Dimension Quality Evaluation (S_q) + Aggregated Report
# ---------------------------------------------------------------------------

def parse_quality_scores(raw_output: str) -> dict[str, Any] | None:
    try:
        parsed = extract_json_object(raw_output)
    except Exception:
        return None
    if not isinstance(parsed, dict):
        return None
    normalized: dict[str, Any] = {"Analysis": str(parsed.get("Analysis", "")).strip()}
    for dim in QUALITY_DIMS:
        val = parsed.get(dim)
        if val is None:
            return None
        try:
            score_val = float(val)
        except (TypeError, ValueError):
            return None
        if not (1.0 <= score_val <= 5.0):
            return None
        normalized[dim] = score_val
    return normalized


def judge_one_quality(
    rec: dict[str, Any],
    judge_llm: ChatModel,
    *,
    temperature: float = 0.0,
    max_output_tokens: int = 1_024,
    max_attempts: int = 4,
) -> dict[str, Any]:
    prompt = (
        OFFICIAL_JUDGE_PROMPT.replace("$INST$", str(rec["prompt"]))
        .replace("$RESPONSE$", str(rec.get("response", "")))
    )
    last_raw = ""
    for attempt in range(1, max_attempts + 1):
        req_temp = temperature if attempt == 1 else min(0.3, temperature + 0.1 * (attempt - 1))
        raw = judge_llm.complete(
            prompt,
            system="You are a strict, objective writing quality evaluator. Return valid JSON only.",
            temperature=req_temp,
            max_output_tokens=max_output_tokens,
        )
        last_raw = raw
        scores = parse_quality_scores(raw)
        if scores is not None:
            dim_100 = {dim: round((scores[dim] - 1.0) * 25.0, 4) for dim in QUALITY_DIMS}
            sq = round(sum(dim_100.values()) / len(QUALITY_DIMS), 4)
            return {
                "id": rec["id"],
                "index": rec["index"],
                "length": rec["length"],
                "response_length": rec["response_length"],
                "length_score": rec["length_score"],
                "quality_score": sq,
                "scores_raw": scores,
                "scores_100": dim_100,
                "attempts": attempt,
                "judge_model": judge_llm.model,
            }
    raise RuntimeError(
        f"Failed to parse quality scores for {rec['id']} after {max_attempts} attempts; last output: {last_raw[:300]}"
    )


def summarize_system(
    items: list[dict[str, Any]],
    run_dir: Path,
    system: str,
) -> dict[str, Any]:
    bins_order = ["[0,500)", "[500,2k)", "[2k,4k)", "[4k,20k)", "Overall"]
    buckets: dict[str, list[dict[str, Any]]] = {b: [] for b in bins_order}

    total_tokens = 0
    total_elapsed = 0.0
    truncated = 0
    failed = 0
    judged_count = 0

    for item in items:
        doc_id = item["id"]
        gpath = run_dir / "generations" / system / f"{doc_id}.json"
        if not gpath.exists():
            failed += 1
            continue
        gen = json.loads(gpath.read_text(encoding="utf-8"))
        jpath = run_dir / "judgements" / system / f"{doc_id}.json"
        jrec = json.loads(jpath.read_text(encoding="utf-8")) if jpath.exists() else None
        if jrec is not None:
            judged_count += 1

        meta = gen.get("metadata", {})
        ts = meta.get("token_summary") or summarize_history_tokens(meta.get("completion_history", []))
        total_tokens += int(ts.get("total_tokens") or 0)
        total_elapsed += float(meta.get("elapsed_seconds") or 0.0)
        truncated += int(bool(gen.get("truncated", False)))

        has_prefix = bool(
            meta.get("has_contract_prefix")
            if "has_contract_prefix" in meta
            else meta.get("stripped_contract_prefix", False)
        )
        row = {
            "id": doc_id,
            "length": int(item["length"]),
            "response_length": int(gen.get("response_length") or official_count_words(gen.get("response", ""))),
            "length_score": float(gen.get("length_score", 0.0)),
            "quality_score": float(jrec["quality_score"]) if jrec is not None else None,
            "scores_100": jrec.get("scores_100") if jrec is not None else None,
            "repetition_rate": float(gen.get("repetition_rate", 0.0)),
            "has_contract_prefix": has_prefix,
            "has_unclosed_contract_prefix": bool(meta.get("has_unclosed_contract_prefix", False)),
            "contract_prefix_valid_json": meta.get("contract_prefix_valid_json") is True,
        }
        bname = length_bin_name(item["length"])
        buckets[bname].append(row)
        buckets["Overall"].append(row)

    summary_bins: dict[str, dict[str, Any]] = {}
    for bname in bins_order:
        rows = buckets[bname]
        if not rows:
            continue
        sl = sum(r["length_score"] for r in rows) / len(rows)
        q_rows = [r for r in rows if r["quality_score"] is not None]
        sq = (sum(r["quality_score"] for r in q_rows) / len(q_rows)) if q_rows else None
        sbar = ((sl + sq) / 2.0) if sq is not None else None
        dim_avgs = (
            {
                dim: round(sum(r["scores_100"][dim] for r in q_rows) / len(q_rows), 2)
                for dim in QUALITY_DIMS
            }
            if q_rows
            else {}
        )
        prefix_emitted = sum(1 for r in rows if r["has_contract_prefix"])
        prefix_unclosed = sum(1 for r in rows if r["has_unclosed_contract_prefix"])
        prefix_valid_json = sum(1 for r in rows if r["contract_prefix_valid_json"])
        summary_bins[bname] = {
            "count": len(rows),
            "judged": len(q_rows),
            "S_l": round(sl, 2),
            "S_q": round(sq, 2) if sq is not None else None,
            "S_bar": round(sbar, 2) if sbar is not None else None,
            "mean_response_length": round(sum(r["response_length"] for r in rows) / len(rows), 1),
            "mean_repetition": round(sum(r["repetition_rate"] for r in rows) / len(rows), 4),
            "prefix_emitted_count": prefix_emitted,
            "prefix_emit_rate": round(100.0 * prefix_emitted / len(rows), 2),
            "prefix_unclosed_count": prefix_unclosed,
            "prefix_valid_json_count": prefix_valid_json,
            "dimensions": dim_avgs,
        }

    completed = len(buckets["Overall"])
    return {
        "system": system,
        "completed": completed,
        "failed": failed,
        "truncated": truncated,
        "judged": judged_count,
        "total_tokens": total_tokens,
        "avg_seconds_per_task": round(total_elapsed / completed, 2) if completed else 0.0,
        "bins": summary_bins,
    }


def export_official_predictions(items: list[dict[str, Any]], run_dir: Path, system: str) -> Path:
    pred_dir = run_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    out_path = pred_dir / f"{system}.jsonl"
    lines: list[str] = []
    for item in items:
        gpath = run_dir / "generations" / system / f"{item['id']}.json"
        if not gpath.exists():
            continue
        gen = json.loads(gpath.read_text(encoding="utf-8"))
        lines.append(
            json.dumps(
                {
                    "id": gen["id"],
                    "prompt": gen["prompt"],
                    "type": gen["type"],
                    "length": gen["length"],
                    "response": gen["response"],
                    "response_length": gen["response_length"],
                },
                ensure_ascii=False,
            )
        )
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out_path


def print_summary_table(summaries: list[dict[str, Any]]) -> None:
    print("\n## LongBench-Write Summary\n")
    print("| System | Bin | N | S_l ↑ | S_q ↑ | S_bar ↑ | Mean Words | Rep8 ↓ | Total Tokens | s/Task |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for s in summaries:
        for bname, b in s["bins"].items():
            sq_str = f"{b['S_q']:.2f}" if b["S_q"] is not None else "—"
            sb_str = f"{b['S_bar']:.2f}" if b["S_bar"] is not None else "—"
            tok_str = f"{s['total_tokens']:,}" if bname == "Overall" else ""
            sec_str = f"{s['avg_seconds_per_task']:.1f}" if bname == "Overall" else ""
            print(
                f"| `{s['system']}` | {bname} | {b['count']} | {b['S_l']:.2f} | {sq_str} | {sb_str} | "
                f"{b['mean_response_length']:.1f} | {b['mean_repetition']:.4f} | {tok_str} | {sec_str} |"
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ContractFlow & Direct runner + official LongBench-Write evaluator."
    )
    parser.add_argument("--dataset", required=True, help="Path to official longbench_write.jsonl (120 prompts).")
    parser.add_argument("--run-dir", required=True, help="Output directory for generations, judgements, and summary.")
    parser.add_argument(
        "--systems",
        nargs="+",
        choices=["direct", "contractflow"],
        default=["direct", "contractflow"],
    )
    parser.add_argument("--env-prefix", default="AUTHOR", help="Env prefix for generation model (default: AUTHOR).")
    parser.add_argument("--judge-env-prefix", default="JUDGE", help="Env prefix for quality judge model (default: JUDGE).")
    parser.add_argument("--workers", type=positive_int, default=4)
    parser.add_argument("--judge-workers", type=positive_int, default=8)
    parser.add_argument("--batch-size", type=positive_int, default=2)
    parser.add_argument("--draft-temperature", type=float, default=0.5, help="Official LongBench-Write default is 0.5.")
    parser.add_argument("--judge-temperature", type=float, default=0.0)
    parser.add_argument(
        "--cf-min-target-words",
        type=int,
        default=2_000,
        help="Apply ContractFlow when prompt asks for >= N words/chars (default: 2000, matching LongWriter).",
    )
    parser.add_argument("--direct-max-output-tokens", type=positive_int, default=32_768)
    parser.add_argument("--plan-max-output-tokens", type=positive_int, default=3_072)
    parser.add_argument("--generation-max-output-tokens", type=positive_int, default=6_144)
    parser.add_argument("--review-max-output-tokens", type=positive_int, default=4_096)
    parser.add_argument("--repair-max-output-tokens", type=positive_int, default=4_096)
    parser.add_argument("--length-retry-ratio", type=float, default=0.78)
    parser.add_argument("--strip-contract-prefix", action="store_true", help="Strip <contract>...</contract> prefix on direct SFT outputs.")
    parser.add_argument("--limit", type=positive_int, default=None)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=positive_int, default=1)
    parser.add_argument("--skip-generate", action="store_true", help="Skip generation stage.")
    parser.add_argument("--evaluate", action="store_true", help="Run official 6-dim quality evaluation via judge model.")
    parser.add_argument("--summary-only", action="store_true", help="Only compute and write summary JSON/table.")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--env-file", default=str(ROOT / ".env"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.env_file:
        load_env(Path(args.env_file))
    if not (0 <= args.shard_index < args.num_shards):
        raise ValueError("shard-index must satisfy 0 <= shard_index < num_shards")

    all_items = load_longbench_write(args.dataset)
    if args.limit is not None:
        all_items = all_items[: args.limit]
    selected = (
        [it for i, it in enumerate(all_items) if i % args.num_shards == args.shard_index]
        if args.num_shards > 1
        else all_items
    )
    run_dir = Path(args.run_dir)

    cfg = FlowConfig(
        batch_size=args.batch_size,
        plan_max_output_tokens=args.plan_max_output_tokens,
        plan_retry_cap_tokens=max(8_192, args.plan_max_output_tokens * 2),
        generation_max_output_tokens=args.generation_max_output_tokens,
        review_max_output_tokens=args.review_max_output_tokens,
        repair_max_output_tokens=args.repair_max_output_tokens,
        length_retry_ratio=args.length_retry_ratio,
        draft_temperature=args.draft_temperature,
        use_contracts=True,
        use_review_repair=True,
        use_state_memory=True,
    )

    if not args.skip_generate and not args.summary_only:
        jobs = [(system, item) for item in selected for system in args.systems]

        def _gen_one(system: str, item: dict[str, Any]) -> str:
            doc_id = item["id"]
            out_path = run_dir / "generations" / system / f"{doc_id}.json"
            if out_path.exists():
                return "skipped"
            err_path = run_dir / "errors" / system / f"{doc_id}.json"
            client = OpenAICompatibleClient.from_env(args.env_prefix)
            try:
                if system == "direct":
                    rec = run_direct_lbw(
                        item,
                        client,
                        max_output_tokens=args.direct_max_output_tokens,
                        temperature=args.draft_temperature,
                        strip_prefix=args.strip_contract_prefix,
                    )
                else:
                    rec = run_contractflow_lbw(
                        item,
                        client,
                        cfg=cfg,
                        cf_min_target_words=args.cf_min_target_words,
                        direct_max_output_tokens=args.direct_max_output_tokens,
                        checkpoint_path=run_dir / "checkpoints" / system / f"{doc_id}.json",
                    )
            except Exception as error:
                if not args.continue_on_error:
                    raise
                write_json(
                    err_path,
                    {
                        "id": doc_id,
                        "system": system,
                        "error_type": type(error).__name__,
                        "error_message": str(error),
                        "traceback": traceback.format_exc(),
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    },
                )
                return "failed"
            write_json(out_path, rec)
            if err_path.exists():
                err_path.unlink()
            return "completed"

        done = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(_gen_one, sys_name, it): (sys_name, it["id"]) for sys_name, it in jobs}
            for fut in as_completed(futs):
                sys_name, doc_id = futs[fut]
                done += 1
                print(f"[gen {done}/{len(jobs)}] {fut.result()}: {sys_name} {doc_id}", flush=True)

    if args.evaluate and not args.summary_only:
        eval_jobs = [
            (system, item)
            for item in selected
            for system in args.systems
            if (run_dir / "generations" / system / f"{item['id']}.json").exists()
        ]

        def _judge_one(system: str, item: dict[str, Any]) -> str:
            doc_id = item["id"]
            jpath = run_dir / "judgements" / system / f"{doc_id}.json"
            if jpath.exists():
                return "skipped"
            grec = json.loads((run_dir / "generations" / system / f"{doc_id}.json").read_text(encoding="utf-8"))
            judge_client = OpenAICompatibleClient.from_env(args.judge_env_prefix)
            try:
                jrec = judge_one_quality(grec, judge_client, temperature=args.judge_temperature)
            except Exception as error:
                if not args.continue_on_error:
                    raise
                write_json(
                    run_dir / "judge_errors" / system / f"{doc_id}.json",
                    {
                        "id": doc_id,
                        "system": system,
                        "error_type": type(error).__name__,
                        "error_message": str(error),
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    },
                )
                return "failed"
            write_json(jpath, jrec)
            return "judged"

        done = 0
        with ThreadPoolExecutor(max_workers=args.judge_workers) as pool:
            futs = {pool.submit(_judge_one, sys_name, it): (sys_name, it["id"]) for sys_name, it in eval_jobs}
            for fut in as_completed(futs):
                sys_name, doc_id = futs[fut]
                done += 1
                print(f"[eval {done}/{len(eval_jobs)}] {fut.result()}: {sys_name} {doc_id}", flush=True)

    if args.num_shards == 1 or args.summary_only:
        summaries: list[dict[str, Any]] = []
        for system in args.systems:
            export_official_predictions(all_items, run_dir, system)
            summaries.append(summarize_system(all_items, run_dir, system))
        write_json(run_dir / "summary.json", {"systems": summaries})
        print_summary_table(summaries)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
import time
import traceback
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contractflow.llm import OpenAICompatibleClient, completion_history
from posttrain.sft_data import split_leading_contract_prefix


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


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run single-pass IFEval (541 prompts) guardrail evaluation via OpenAI-compatible vLLM endpoint "
            "with non-thinking default, accurate <contract> prefix tracking/stripping, and official scoring."
        )
    )
    parser.add_argument(
        "--input-jsonl",
        required=True,
        help="Path to official Google IFEval input_data.jsonl (541 prompts).",
    )
    parser.add_argument("--out-dir", required=True, help="Output directory for generations, responses.jsonl, and summary.json.")
    parser.add_argument("--env-prefix", default="AUTHOR", help="Env prefix for target model client (default: AUTHOR).")
    parser.add_argument(
        "--model-path",
        default=None,
        help="Optional local checkpoint directory path to fingerprint weights (also read from <ENV_PREFIX>_MODEL_PATH).",
    )
    parser.add_argument("--workers", type=positive_int, default=16)
    parser.add_argument("--temperature", type=float, default=0.0, help="Decoding temperature (default: 0.0 greedy).")
    parser.add_argument("--max-output-tokens", type=positive_int, default=2048)
    parser.add_argument(
        "--strip-contract-prefix",
        action="store_true",
        help="Strip optional <contract>...</contract> prefix on Contract-Prefix-SFT outputs before exporting/scoring.",
    )
    parser.add_argument(
        "--allow-thinking",
        action="store_true",
        help="Allow thinking mode (by default, thinking is explicitly disabled via enable_thinking=False for Qwen3.5 parity).",
    )
    parser.add_argument(
        "--official-ifeval-dir",
        default=None,
        help="Optional local path to Google research instruction_following_eval directory (added to sys.path for official scoring).",
    )
    parser.add_argument(
        "--score-completed-only",
        action="store_true",
        help="When some items failed under --continue-on-error, score only completed prompts instead of skipping official scoring.",
    )
    parser.add_argument(
        "--allow-unverified-legacy-export",
        action="store_true",
        help="Explicit opt-in to --export-only legacy caches lacking canonical generation_config or endpoint_identity.",
    )
    parser.add_argument("--limit", type=positive_int, default=None)
    parser.add_argument("--export-only", action="store_true", help="Skip generation and re-export/re-score existing generations.")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--env-file", default=str(ROOT / ".env"))
    return parser


_OPEN_CONTRACT_TAG_RE = re.compile(r"^\s*<contract\b", flags=re.IGNORECASE)
_ENDPOINT_CANARY_PROMPT = (
    "Write one short paragraph outlining a structured multi-section technical handbook about "
    "distributed telemetry pipelines."
)


def make_ifeval_client(env_prefix: str, *, allow_thinking: bool = False) -> OpenAICompatibleClient:
    """Create OpenAICompatibleClient with thinking explicitly disabled across both Chat and Responses APIs."""
    client = OpenAICompatibleClient.from_env(env_prefix)
    if not allow_thinking:
        client.thinking = "disabled"
        kwargs = dict(client.chat_template_kwargs or {})
        kwargs["enable_thinking"] = False
        client.chat_template_kwargs = kwargs
        if client.wire_api == "responses":
            client.reasoning_effort = "none"
    return client


def _resolve_exported_response(rec: dict[str, Any], *, strip_prefix: bool) -> tuple[str, bool, bool, bool]:
    """Recompute (exported_text, has_any_prefix, has_unclosed_prefix, was_stripped) from raw_response."""
    raw_val = rec.get("raw_response")
    raw_text = str(raw_val) if isinstance(raw_val, str) else str(rec.get("response", ""))
    contract_block, remainder = split_leading_contract_prefix(raw_text)
    has_closed_prefix = contract_block is not None
    stripped_text = remainder.strip() if has_closed_prefix else raw_text.strip()
    has_open_tag = bool(_OPEN_CONTRACT_TAG_RE.match(raw_text))
    has_unclosed_prefix = has_open_tag and not has_closed_prefix
    has_any_prefix = has_closed_prefix or has_open_tag
    if not has_any_prefix and bool(rec.get("has_contract_prefix") or rec.get("stripped_contract_prefix")):
        # Legacy record created before raw_response was always preserved
        has_any_prefix = True
    if strip_prefix and has_closed_prefix:
        return stripped_text, has_any_prefix, has_unclosed_prefix, True
    if strip_prefix and not has_closed_prefix and bool(rec.get("stripped_contract_prefix")) and not isinstance(raw_val, str):
        return raw_text.strip(), has_any_prefix, has_unclosed_prefix, True
    return raw_text.strip(), has_any_prefix, has_unclosed_prefix, False


def _client_thinking_identity(client: OpenAICompatibleClient) -> tuple[dict[str, Any], bool | None]:
    """Return (canonical_thinking_config, effective_disable_thinking) from actual wire request parameters.

    Returns `None` for `effective_disable_thinking` when the client cannot prove the backend's actual mode:
    - Under Chat API, vLLM/OpenAI-compatible servers obey `chat_template_kwargs.enable_thinking` and may
      ignore top-level `thinking` alone; therefore `effective_disable_thinking` is only boolean when
      `enable_thinking` is explicitly set (and does not contradict top-level `thinking`).
    - Under Responses API, `reasoning_effort` must be explicitly set (`none` -> True, other -> False).
    """
    if client.wire_api == "responses":
        raw_effort = client.reasoning_effort
        effort = raw_effort.strip().lower() if isinstance(raw_effort, str) and raw_effort.strip() else None
        cfg: dict[str, Any] = {
            "wire_api": "responses",
            "reasoning_effort": effort,
        }
        if effort is None:
            return cfg, None
        return cfg, (effort == "none")

    ctk = dict(client.chat_template_kwargs) if isinstance(client.chat_template_kwargs, dict) else {}
    cfg = {
        "wire_api": "chat",
        "thinking": client.thinking,
        "chat_template_kwargs": ctk,
    }
    raw_et = ctk.get("enable_thinking")
    enable_thinking: bool | None = raw_et if isinstance(raw_et, bool) else None
    if enable_thinking is False and client.thinking in (None, "disabled"):
        effective_disabled: bool | None = True
    elif enable_thinking is True and client.thinking in (None, "enabled"):
        effective_disabled = False
    else:
        # Either enable_thinking was omitted (server default; top-level `thinking` alone may be ignored by vLLM)
        # or top-level `thinking` contradicts `enable_thinking`.
        effective_disabled = None
    return cfg, effective_disabled


def _client_generation_config(
    client: OpenAICompatibleClient,
    *,
    temperature: float,
    max_output_tokens: int,
) -> dict[str, Any]:
    """Capture exact effective decoding/sampling parameters sent on the wire (no rounding of temperature)."""
    raw_temp = float(client._temperature(temperature))
    if not math.isfinite(raw_temp) or raw_temp < 0.0:
        raise ValueError(f"Invalid effective temperature: {raw_temp!r}")
    effective_temp = 0.0 if raw_temp == 0.0 else raw_temp
    effective_max_tokens = int(max_output_tokens if max_output_tokens is not None else (client.max_output_tokens or 0))
    return {
        "temperature": effective_temp,
        "max_output_tokens": effective_max_tokens,
    }


def _fingerprint_local_checkpoint(path: Path) -> str | None:
    """Compute a fast (<5ms) deterministic SHA-256 fingerprint over local model config & actual weight tensor bytes.

    Requires at least one actual weight file (`.safetensors`, `.bin`, `.pt`, `.pth`, `.gguf`) — config-only
    directories return `None` so an unbacked config folder is never treated as verified model weights.
    For `.safetensors`, parses the JSON tensor index header and hashes head + midpoint slices of EVERY tensor.
    """
    if not path.exists():
        return None
    hasher = hashlib.sha256()
    weight_suffixes = {".safetensors", ".bin", ".pt", ".pth", ".gguf"}
    if path.is_file():
        if path.suffix.lower() not in weight_suffixes:
            return None
        files = [path]
        base = path.parent
    else:
        interesting_names = {
            "config.json",
            "adapter_config.json",
            "generation_config.json",
            "model.safetensors.index.json",
            "pytorch_model.bin.index.json",
        }
        weight_files = sorted(
            child for child in path.iterdir() if child.is_file() and child.suffix.lower() in weight_suffixes
        )
        if not weight_files:
            return None
        config_files = sorted(
            child for child in path.iterdir() if child.is_file() and child.name in interesting_names
        )
        files = sorted(set(config_files + weight_files))
        base = path
    if not files:
        return None

    chunk_size = 65_536
    tensor_slice = 2_048
    for fpath in files:
        rel = str(fpath.relative_to(base))
        size = fpath.stat().st_size
        hasher.update(f"{rel}:{size}\n".encode("utf-8"))
        if size <= 4 * chunk_size:
            hasher.update(fpath.read_bytes())
            continue
        with fpath.open("rb") as fh:
            if fpath.suffix.lower() == ".safetensors" and size >= 8:
                len_bytes = fh.read(8)
                header_len = struct.unpack("<Q", len_bytes)[0]
                if 0 < header_len <= 64 * 1024 * 1024 and 8 + header_len <= size:
                    header_bytes = fh.read(header_len)
                    hasher.update(len_bytes)
                    hasher.update(header_bytes)
                    data_start = 8 + header_len
                    parsed_header: Any = None
                    try:
                        parsed_header = json.loads(header_bytes.decode("utf-8"))
                    except Exception:
                        parsed_header = None
                    if isinstance(parsed_header, dict):
                        hashed_any_tensor = False
                        for tname in sorted(parsed_header.keys()):
                            if tname == "__metadata__":
                                continue
                            tmeta = parsed_header.get(tname)
                            if not isinstance(tmeta, dict):
                                continue
                            offsets = tmeta.get("data_offsets")
                            if (
                                not isinstance(offsets, list)
                                or len(offsets) != 2
                                or not all(isinstance(v, int) and not isinstance(v, bool) for v in offsets)
                            ):
                                continue
                            s_off, e_off = offsets[0], offsets[1]
                            if s_off < 0 or e_off <= s_off or data_start + e_off > size:
                                continue
                            hashed_any_tensor = True
                            span = e_off - s_off
                            if span <= 2 * tensor_slice:
                                fh.seek(data_start + s_off)
                                hasher.update(fh.read(span))
                            else:
                                fh.seek(data_start + s_off)
                                hasher.update(fh.read(tensor_slice))
                                mid_off = s_off + (span // 2)
                                fh.seek(data_start + mid_off)
                                hasher.update(fh.read(min(tensor_slice, e_off - mid_off)))
                        if hashed_any_tensor:
                            continue
            # Generic binary weight files (.bin/.pt/.pth/.gguf) or unreadable safetensors header:
            # sample 16 evenly-spaced 16KB windows across the full file.
            window = 16_384
            for step in range(16):
                pos = int((size - window) * step / 15) if size > window else 0
                fh.seek(max(0, pos))
                hasher.update(fh.read(window))
    return hasher.hexdigest()


def _probe_endpoint_identity(
    client: OpenAICompatibleClient,
    *,
    model_path: str | None = None,
) -> tuple[dict[str, Any], bool, int | None]:
    """Identify the actual model weights behind an endpoint, catching reused --served-model-name aliases.

    Returns `(identity_dict, server_attested_weights, raw_model_created)` where `server_attested_weights` is True
    ONLY when `/v1/models` returned a matching entry with a local checkpoint `root` containing real weight files
    whose tensor bytes were hashed directly on disk.
    """
    identity: dict[str, Any] = {
        "base_url": client.base_url.rstrip("/"),
        "model": client.model,
        "model_root": None,
        "model_parent": None,
        "model_created": None,
        "owned_by": None,
        "local_model_path": None,
        "weight_fingerprint": None,
        "endpoint_canary_sha256": None,
        "weight_provenance": "unverified_canary_only",
    }
    raw_model_created: int | None = None

    # Probe GET {base_url}/models (standard vLLM/OpenAI endpoint exposing checkpoint `root`, `parent`, `created`)
    try:
        req = urllib.request.Request(
            f"{identity['base_url']}/models",
            headers={
                "Authorization": f"Bearer {client.api_key}",
                "Accept": "application/json",
                "User-Agent": "contractflow-research/0.1",
            },
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=3.0, context=client.ssl_context()) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        data = payload.get("data") if isinstance(payload, dict) else None
        if isinstance(data, list) and data:
            matched: dict[str, Any] | None = None
            for entry in data:
                if isinstance(entry, dict) and str(entry.get("id", "")) == client.model:
                    matched = entry
                    break
            if matched is not None:
                root_val = matched.get("root")
                if isinstance(root_val, str) and root_val.strip():
                    identity["model_root"] = root_val.strip()
                parent_val = matched.get("parent")
                if isinstance(parent_val, str) and parent_val.strip():
                    identity["model_parent"] = parent_val.strip()
                created_val = matched.get("created")
                if isinstance(created_val, (int, float)) and not isinstance(created_val, bool):
                    raw_model_created = int(created_val)
                    identity["model_created"] = raw_model_created
                owned_val = matched.get("owned_by")
                if isinstance(owned_val, str) and owned_val.strip():
                    identity["owned_by"] = owned_val.strip()
    except Exception:
        pass

    server_attested_weights = False
    server_root_path: Path | None = None
    if identity["model_root"]:
        candidate_root = Path(str(identity["model_root"]))
        if candidate_root.exists():
            server_root_path = candidate_root.resolve()
            server_fp = _fingerprint_local_checkpoint(server_root_path)
            if server_fp is not None:
                identity["weight_fingerprint"] = server_fp
                identity["weight_provenance"] = "verified_local_weights"
                server_attested_weights = True

    if model_path:
        p = Path(model_path)
        if not p.exists():
            raise FileNotFoundError(f"--model-path does not exist: {p}")
        resolved_p = p.resolve()
        if server_root_path is not None and resolved_p != server_root_path:
            raise RuntimeError(
                f"--model-path ({resolved_p}) does not match the served checkpoint root reported by "
                f"{identity['base_url']}/models ({server_root_path})."
            )
        fp = _fingerprint_local_checkpoint(resolved_p)
        if fp is None:
            raise ValueError(
                f"--model-path contains no actual model weight files (.safetensors/.bin/.pt/.pth/.gguf): {resolved_p}"
            )
        identity["local_model_path"] = str(resolved_p)
        identity["weight_fingerprint"] = fp
        if not server_attested_weights:
            identity["weight_provenance"] = "unverified_self_reported_path"

    # When local weights are directly attested by /v1/models root, clear volatile `model_created` in persisted
    # identity so restarting the EXACT same checkpoint resumes cleanly (while raw_model_created still guards mid-run swaps).
    if server_attested_weights:
        identity["model_created"] = None
    return identity, server_attested_weights, raw_model_created


def _probe_canary_fingerprint(client: OpenAICompatibleClient) -> str | None:
    """Run a 1-call deterministic greedy probe when server-attested weights are unavailable; skip if temperature cannot be 0.0."""
    prev_temp_override = client.temperature_override
    try:
        client.temperature_override = 0.0
        if float(client._temperature(0.0)) != 0.0:
            return None
        out = client.complete(
            _ENDPOINT_CANARY_PROMPT,
            temperature=0.0,
            max_output_tokens=32,
        )
    finally:
        client.temperature_override = prev_temp_override
    return hashlib.sha256(str(out).encode("utf-8")).hexdigest()


def _canonical_json_signature(cfg: dict[str, Any]) -> str:
    return json.dumps(cfg, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _validate_consistent_run_identity(
    records: list[dict[str, Any]],
    *,
    expected_model: str | None = None,
    expected_disable_thinking: bool | None = None,
    expected_thinking_config: dict[str, Any] | None = None,
    expected_generation_config: dict[str, Any] | None = None,
    expected_endpoint_identity: dict[str, Any] | None = None,
    require_verified_export: bool = True,
    gen_dir: Path,
) -> dict[str, Any]:
    """Refuse to mix generations from different models, weights/endpoints, thinking configs, or sampling parameters."""
    models_seen: set[str] = set()
    missing_model_count = 0
    wire_apis_seen: set[str] = set()
    missing_wire_api_count = 0
    thinking_flags_seen: set[bool] = set()
    missing_thinking_flag_count = 0
    thinking_sigs_seen: dict[str, dict[str, Any]] = {}
    missing_thinking_config_count = 0
    legacy_unverified_allow_thinking_count = 0
    gen_sigs_seen: dict[str, dict[str, Any]] = {}
    missing_gen_config_count = 0
    endpoint_sigs_seen: dict[str, dict[str, Any]] = {}
    missing_endpoint_id_count = 0

    for rec in records:
        meta = rec.get("metadata") if isinstance(rec.get("metadata"), dict) else {}
        model_name = meta.get("model")
        if isinstance(model_name, str) and model_name.strip():
            models_seen.add(model_name.strip())
        else:
            missing_model_count += 1

        wire_api = meta.get("wire_api")
        if isinstance(wire_api, str) and wire_api.strip():
            wire_apis_seen.add(wire_api.strip().lower())
        else:
            missing_wire_api_count += 1

        dt = meta.get("disable_thinking")
        if isinstance(dt, bool):
            thinking_flags_seen.add(dt)
        else:
            missing_thinking_flag_count += 1

        tc = meta.get("thinking_config")
        if isinstance(tc, dict) and tc:
            sig = _canonical_json_signature(tc)
            thinking_sigs_seen[sig] = tc
        else:
            missing_thinking_config_count += 1
            if dt is False:
                legacy_unverified_allow_thinking_count += 1

        gc_cfg = meta.get("generation_config")
        if isinstance(gc_cfg, dict) and "temperature" in gc_cfg and "max_output_tokens" in gc_cfg:
            gsig = _canonical_json_signature(gc_cfg)
            gen_sigs_seen[gsig] = gc_cfg
        else:
            missing_gen_config_count += 1

        ep_cfg = meta.get("endpoint_identity")
        has_ep_provenance = isinstance(ep_cfg, dict) and bool(
            ep_cfg.get("weight_fingerprint")
            or ep_cfg.get("endpoint_canary_sha256")
            or ep_cfg.get("weight_provenance") == "unverified_non_deterministic_endpoint"
        )
        if isinstance(ep_cfg, dict) and ep_cfg.get("base_url") and ep_cfg.get("model") and has_ep_provenance:
            esig = _canonical_json_signature(ep_cfg)
            endpoint_sigs_seen[esig] = ep_cfg
        else:
            missing_endpoint_id_count += 1

    if len(models_seen) > 1 or (models_seen and missing_model_count > 0):
        found = sorted(models_seen) + (["<missing>"] if missing_model_count > 0 else [])
        raise RuntimeError(
            f"Mixed models detected in {gen_dir}: {found}. "
            "Use a separate --out-dir per model so official IFEval scores are never contaminated."
        )
    if len(wire_apis_seen) > 1 or (wire_apis_seen and missing_wire_api_count > 0):
        found_wa = sorted(wire_apis_seen) + (["<missing>"] if missing_wire_api_count > 0 else [])
        raise RuntimeError(
            f"Mixed wire_api values detected in {gen_dir}: {found_wa}. "
            "Use a separate --out-dir when changing wire_api."
        )
    if len(thinking_sigs_seen) > 1 or (thinking_sigs_seen and missing_thinking_config_count > 0):
        found_cfgs = sorted(thinking_sigs_seen.keys()) + (
            ["<legacy_missing_thinking_config>"] if missing_thinking_config_count > 0 else []
        )
        raise RuntimeError(
            f"Mixed wire thinking configurations detected in {gen_dir}: {found_cfgs}. "
            "Use a separate --out-dir when changing thinking/reasoning settings."
        )
    if len(thinking_flags_seen) > 1 or (thinking_flags_seen and missing_thinking_flag_count > 0):
        found_flags: list[Any] = sorted(thinking_flags_seen) + (
            ["<missing>"] if missing_thinking_flag_count > 0 else []
        )
        raise RuntimeError(
            f"Mixed disable_thinking settings detected in {gen_dir}: {found_flags}. "
            "Use a separate --out-dir when changing --allow-thinking."
        )
    if require_verified_export and legacy_unverified_allow_thinking_count > 0:
        raise RuntimeError(
            f"Legacy generation record(s) in {gen_dir} ({legacy_unverified_allow_thinking_count}) have "
            "disable_thinking=False without canonical metadata.thinking_config, so actual thinking mode "
            "consistency cannot be verified (earlier versions could mix thinking-enabled and thinking-disabled "
            "requests under --allow-thinking). Re-run into a fresh --out-dir "
            "(or pass --allow-unverified-legacy-export only for offline inspection)."
        )
    if len(gen_sigs_seen) > 1 or (gen_sigs_seen and missing_gen_config_count > 0):
        found_gen = sorted(gen_sigs_seen.keys()) + (
            ["<legacy_missing_generation_config>"] if missing_gen_config_count > 0 else []
        )
        raise RuntimeError(
            f"Mixed generation sampling configurations detected in {gen_dir}: {found_gen}. "
            "Use a separate --out-dir when changing --temperature or --max-output-tokens."
        )
    if len(endpoint_sigs_seen) > 1 or (endpoint_sigs_seen and missing_endpoint_id_count > 0):
        found_ep = sorted(endpoint_sigs_seen.keys()) + (
            ["<legacy_missing_endpoint_identity>"] if missing_endpoint_id_count > 0 else []
        )
        raise RuntimeError(
            f"Mixed endpoint/weight identities detected in {gen_dir}: {found_ep}. "
            "Use a separate --out-dir per model checkpoint even when reusing a served model alias."
        )

    if expected_model is not None and records:
        if missing_model_count > 0:
            raise RuntimeError(
                f"Cannot resume {gen_dir} with model={expected_model!r}: "
                f"{missing_model_count} existing record(s) are missing metadata.model."
            )
        if models_seen and expected_model not in models_seen:
            raise RuntimeError(
                f"Cannot resume {gen_dir} with model={expected_model!r}: existing generations belong to {sorted(models_seen)}."
            )

    if expected_thinking_config is not None and records:
        expected_sig = _canonical_json_signature(expected_thinking_config)
        if missing_thinking_config_count > 0:
            raise RuntimeError(
                f"Cannot resume {gen_dir} with thinking_config={expected_sig}: "
                f"{missing_thinking_config_count} existing legacy record(s) lack canonical metadata.thinking_config. "
                "Use a separate --out-dir to avoid mixing unverified thinking modes."
            )
        if thinking_sigs_seen and expected_sig not in thinking_sigs_seen:
            raise RuntimeError(
                f"Cannot resume {gen_dir} with thinking_config={expected_sig}: "
                f"existing generations used {sorted(thinking_sigs_seen.keys())}."
            )

    if expected_generation_config is not None and records:
        expected_gsig = _canonical_json_signature(expected_generation_config)
        if missing_gen_config_count > 0:
            raise RuntimeError(
                f"Cannot resume {gen_dir} with generation_config={expected_gsig}: "
                f"{missing_gen_config_count} existing legacy record(s) lack canonical metadata.generation_config. "
                "Use a separate --out-dir to avoid mixing unverified sampling parameters."
            )
        if gen_sigs_seen and expected_gsig not in gen_sigs_seen:
            raise RuntimeError(
                f"Cannot resume {gen_dir} with generation_config={expected_gsig}: "
                f"existing generations used {sorted(gen_sigs_seen.keys())}."
            )

    if expected_endpoint_identity is not None and records:
        if missing_endpoint_id_count > 0:
            raise RuntimeError(
                f"Cannot resume {gen_dir}: {missing_endpoint_id_count} existing legacy record(s) lack "
                "canonical metadata.endpoint_identity. Use a separate --out-dir to avoid mixing checkpoints."
            )
        expected_ep_sig = _canonical_json_signature(expected_endpoint_identity)
        if endpoint_sigs_seen and expected_ep_sig not in endpoint_sigs_seen:
            raise RuntimeError(
                f"Cannot resume {gen_dir} with endpoint_identity={expected_ep_sig}: "
                f"existing generations belong to {sorted(endpoint_sigs_seen.keys())}. "
                "Different weights/endpoints cannot be merged even if they reuse the same model alias."
            )

    if expected_disable_thinking is not None and thinking_flags_seen and expected_disable_thinking not in thinking_flags_seen:
        raise RuntimeError(
            f"Cannot resume {gen_dir} with disable_thinking={expected_disable_thinking}: "
            f"existing generations used {sorted(thinking_flags_seen)}."
        )

    # Refuse exporting/scoring unverified legacy caches lacking full canonical provenance
    # (e.g. caches created before sampling/endpoint provenance tracking could already have mixed conditions).
    if require_verified_export and records and (
        missing_model_count > 0
        or missing_wire_api_count > 0
        or missing_thinking_config_count > 0
        or missing_gen_config_count > 0
        or missing_endpoint_id_count > 0
    ):
        raise RuntimeError(
            f"Refusing to produce an official IFEval score from unverified legacy cache in {gen_dir}: "
            f"missing_model={missing_model_count}, missing_wire_api={missing_wire_api_count}, "
            f"missing_thinking_config={missing_thinking_config_count}, "
            f"missing_generation_config={missing_gen_config_count}, "
            f"missing_endpoint_identity={missing_endpoint_id_count}. "
            "Earlier versions could mix sampling parameters or aliased checkpoints in one directory. "
            "Re-run into a fresh --out-dir (or pass --allow-unverified-legacy-export only for offline inspection)."
        )

    resolved_model = next(iter(models_seen), None) if records else expected_model
    resolved_dt = next(iter(thinking_flags_seen), None) if records else expected_disable_thinking
    resolved_tc = next(iter(thinking_sigs_seen.values()), None) if records else expected_thinking_config
    resolved_gc = next(iter(gen_sigs_seen.values()), None) if records else expected_generation_config
    resolved_ep = next(iter(endpoint_sigs_seen.values()), None) if records else expected_endpoint_identity
    has_verified_local_weights = bool(
        isinstance(resolved_ep, dict)
        and resolved_ep.get("weight_provenance") == "verified_local_weights"
        and resolved_ep.get("weight_fingerprint")
    )
    provenance_verified = bool(
        records
        and missing_model_count == 0
        and missing_wire_api_count == 0
        and missing_thinking_config_count == 0
        and missing_gen_config_count == 0
        and missing_endpoint_id_count == 0
        and has_verified_local_weights
    )
    return {
        "model": resolved_model,
        "disable_thinking": resolved_dt,
        "thinking_config": resolved_tc,
        "generation_config": resolved_gc,
        "endpoint_identity": resolved_ep,
        "provenance_verified": provenance_verified,
    }


def score_with_official_ifeval(
    *,
    input_jsonl: Path,
    responses_jsonl: Path,
    out_dir: Path,
    official_ifeval_dir: str | None = None,
    backend_label: str = "official_instruction_following_eval",
) -> dict[str, Any]:
    """Run official Google instruction_following_eval verifier when installed or provided via --official-ifeval-dir."""
    if official_ifeval_dir:
        candidate = Path(official_ifeval_dir).resolve()
        for p in (candidate, candidate.parent):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))

    evaluation_lib = None
    for mod_name in ("instruction_following_eval.evaluation_lib", "evaluation_lib"):
        try:
            evaluation_lib = __import__(mod_name, fromlist=["read_prompt_list"])
            if hasattr(evaluation_lib, "read_prompt_list") and hasattr(evaluation_lib, "test_instruction_following_strict"):
                break
            evaluation_lib = None
        except Exception:
            continue

    if evaluation_lib is None:
        return {
            "scorer_backend": "export_only",
            "note": (
                "Official instruction_following_eval not found on sys.path. "
                "Install it or pass --official-ifeval-dir <path> with --export-only to score responses.jsonl."
            ),
        }

    inputs = evaluation_lib.read_prompt_list(str(input_jsonl))
    if not inputs:
        return {
            "scorer_backend": "skipped_empty",
            "note": "No completed prompts available to score.",
        }
    prompt_to_response = evaluation_lib.read_prompt_to_response_dict(str(responses_jsonl))
    missing_prompts = [inp.prompt for inp in inputs if inp.prompt not in prompt_to_response]
    if missing_prompts:
        return {
            "scorer_backend": "skipped_incomplete",
            "missing_prompts_for_scoring": len(missing_prompts),
            "note": (
                f"Skipped official scoring because {len(missing_prompts)}/{len(inputs)} prompts are missing from responses.jsonl. "
                "Re-run to finish missing generations or pass --score-completed-only for partial diagnostics."
            ),
        }

    metrics: dict[str, Any] = {"scorer_backend": backend_label}
    for mode, fn in (
        ("strict", evaluation_lib.test_instruction_following_strict),
        ("loose", evaluation_lib.test_instruction_following_loose),
    ):
        outputs = [fn(inp, prompt_to_response) for inp in inputs]
        evaluation_lib.write_outputs(str(out_dir / f"eval_results_{mode}.jsonl"), outputs)
        prompt_follow = [bool(o.follow_all_instructions) for o in outputs]
        inst_follow = [bool(x) for o in outputs for x in o.follow_instruction_list]
        metrics[f"prompt_level_{mode}_acc"] = round(
            100.0 * sum(prompt_follow) / max(1, len(prompt_follow)), 2
        )
        metrics[f"inst_level_{mode}_acc"] = round(
            100.0 * sum(inst_follow) / max(1, len(inst_follow)), 2
        )
        metrics[f"prompt_level_{mode}_passed"] = sum(prompt_follow)
        metrics[f"prompt_level_{mode}_total"] = len(prompt_follow)
        metrics[f"inst_level_{mode}_passed"] = sum(inst_follow)
        metrics[f"inst_level_{mode}_total"] = len(inst_follow)
    return metrics


def run(args: argparse.Namespace) -> None:
    if getattr(args, "allow_unverified_legacy_export", False) and not args.export_only:
        raise ValueError("--allow-unverified-legacy-export can only be used together with --export-only.")
    input_path = Path(args.input_jsonl)
    out_dir = Path(args.out_dir)
    gen_dir = out_dir / "generations"
    err_dir = out_dir / "errors"
    gen_dir.mkdir(parents=True, exist_ok=True)

    items = [
        json.loads(line)
        for line in input_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit is not None:
        items = items[: args.limit]

    expected_model: str | None = None
    expected_disable_thinking: bool | None = None
    expected_thinking_config: dict[str, Any] | None = None
    expected_generation_config: dict[str, Any] | None = None
    expected_endpoint_identity: dict[str, Any] | None = None
    probe_client: OpenAICompatibleClient | None = None
    model_path_arg: str | None = None
    server_attested_weights = False
    start_raw_model_created: int | None = None
    if not args.export_only:
        probe_client = make_ifeval_client(args.env_prefix, allow_thinking=bool(args.allow_thinking))
        expected_model = probe_client.model
        expected_thinking_config, expected_disable_thinking = _client_thinking_identity(probe_client)
        expected_generation_config = _client_generation_config(
            probe_client,
            temperature=args.temperature,
            max_output_tokens=args.max_output_tokens,
        )
        model_path_arg = (args.model_path or os.environ.get(f"{args.env_prefix}_MODEL_PATH") or "").strip() or None
        expected_endpoint_identity, server_attested_weights, start_raw_model_created = _probe_endpoint_identity(
            probe_client,
            model_path=model_path_arg,
        )
        existing_records = [
            json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(gen_dir.glob("*.json"))
        ]
        if existing_records:
            # Step 1: Validate model, thinking, sampling, and static endpoint fields BEFORE calling live completion
            _validate_consistent_run_identity(
                existing_records,
                expected_model=expected_model,
                expected_disable_thinking=expected_disable_thinking,
                expected_thinking_config=expected_thinking_config,
                expected_generation_config=expected_generation_config,
                expected_endpoint_identity=(
                    expected_endpoint_identity if server_attested_weights else None
                ),
                require_verified_export=True,
                gen_dir=gen_dir,
            )
            # Also verify static endpoint fields before making any live canary call
            if not server_attested_weights:
                for rec in existing_records:
                    ep = (rec.get("metadata") or {}).get("endpoint_identity") or {}
                    for k in (
                        "base_url",
                        "model",
                        "model_root",
                        "model_parent",
                        "model_created",
                        "local_model_path",
                        "weight_fingerprint",
                    ):
                        if ep.get(k) != expected_endpoint_identity.get(k):
                            raise RuntimeError(
                                f"Cannot resume {gen_dir}: endpoint_identity.{k} mismatch "
                                f"({expected_endpoint_identity.get(k)!r} vs {ep.get(k)!r})."
                            )

        # Step 2: When local weights are NOT directly attested by /v1/models root, fingerprint the live weights via
        # a single deterministic greedy canary probe (skipped if the client cannot run at temperature=0.0, e.g. kimi-*).
        if not server_attested_weights:
            canary_hash = _probe_canary_fingerprint(probe_client)
            expected_endpoint_identity["endpoint_canary_sha256"] = canary_hash
            if canary_hash is None and expected_endpoint_identity["weight_fingerprint"] is None:
                expected_endpoint_identity["weight_provenance"] = "unverified_non_deterministic_endpoint"
            if existing_records:
                _validate_consistent_run_identity(
                    existing_records,
                    expected_model=expected_model,
                    expected_disable_thinking=expected_disable_thinking,
                    expected_thinking_config=expected_thinking_config,
                    expected_generation_config=expected_generation_config,
                    expected_endpoint_identity=expected_endpoint_identity,
                    require_verified_export=True,
                    gen_dir=gen_dir,
                )

    def _run_one(item: dict[str, Any], idx: int) -> str:
        key = str(item.get("key", idx))
        out_path = gen_dir / f"{key}.json"
        if out_path.exists():
            return "skipped"
        client = make_ifeval_client(args.env_prefix, allow_thinking=bool(args.allow_thinking))
        client_thinking_cfg, client_disable_thinking = _client_thinking_identity(client)
        client_gen_cfg = _client_generation_config(
            client,
            temperature=args.temperature,
            max_output_tokens=args.max_output_tokens,
        )
        try:
            started = time.perf_counter()
            raw_text = client.complete(
                str(item["prompt"]),
                temperature=args.temperature,
                max_output_tokens=args.max_output_tokens,
            )
            elapsed = round(time.perf_counter() - started, 4)
            contract_block, remainder = split_leading_contract_prefix(raw_text)
            has_closed_prefix = contract_block is not None
            stripped_text = remainder.strip() if has_closed_prefix else raw_text.strip()
            has_open_tag = bool(_OPEN_CONTRACT_TAG_RE.match(raw_text))
            has_prefix = has_closed_prefix or has_open_tag
            has_unclosed_prefix = has_open_tag and not has_closed_prefix
            exported_text = stripped_text if (args.strip_contract_prefix and has_closed_prefix) else raw_text.strip()
            hist = completion_history(client)
            finish_reason = hist[-1].get("finish_reason") if hist else None
            record = {
                "key": item.get("key", idx),
                "prompt": str(item["prompt"]),
                "response": exported_text,
                "raw_response": raw_text,
                "has_contract_prefix": has_prefix,
                "has_unclosed_contract_prefix": has_unclosed_prefix,
                "stripped_contract_prefix": bool(args.strip_contract_prefix and has_closed_prefix),
                "truncated": finish_reason == "length",
                "metadata": {
                    "model": client.model,
                    "wire_api": client.wire_api,
                    "disable_thinking": client_disable_thinking,
                    "thinking_config": client_thinking_cfg,
                    "generation_config": client_gen_cfg,
                    "endpoint_identity": dict(expected_endpoint_identity or {}),
                    "elapsed_seconds": elapsed,
                    "finish_reason": finish_reason,
                    "token_summary": summarize_history_tokens(hist),
                },
            }
            write_json_atomic(out_path, record)
            return "ok"
        except Exception as err:
            if not args.continue_on_error:
                raise
            write_json_atomic(
                err_dir / f"{key}.json",
                {
                    "key": key,
                    "error_type": type(err).__name__,
                    "error_message": str(err),
                    "traceback": traceback.format_exc(),
                },
            )
            return "failed"

    wall_started = time.perf_counter()
    if not args.export_only:
        completed = 0
        generated_new_count = 0
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futs = {
                executor.submit(_run_one, item, idx): str(item.get("key", idx))
                for idx, item in enumerate(items)
            }
            for fut in as_completed(futs):
                key = futs[fut]
                completed += 1
                status = fut.result()
                if status == "ok":
                    generated_new_count += 1
                if completed % 50 == 0 or completed == len(items) or status == "failed":
                    print(f"[{completed}/{len(items)}] {status}: key={key}", flush=True)

        # Post-run endpoint consistency check: catch mid-run server restarts or weight swaps BEFORE exporting/scoring.
        if generated_new_count > 0 and probe_client is not None and expected_endpoint_identity is not None:
            post_identity, post_attested, post_raw_created = _probe_endpoint_identity(
                probe_client,
                model_path=model_path_arg,
            )
            if not post_attested:
                post_canary = _probe_canary_fingerprint(probe_client)
                post_identity["endpoint_canary_sha256"] = post_canary
                if post_canary is None and post_identity["weight_fingerprint"] is None:
                    post_identity["weight_provenance"] = "unverified_non_deterministic_endpoint"
            if (
                post_identity != expected_endpoint_identity
                or post_attested != server_attested_weights
                or (not server_attested_weights and post_raw_created != start_raw_model_created)
            ):
                raise RuntimeError(
                    f"Endpoint/model weights changed mid-run in {gen_dir}! "
                    f"start_identity={_canonical_json_signature(expected_endpoint_identity)} "
                    f"(created={start_raw_model_created}) vs "
                    f"end_identity={_canonical_json_signature(post_identity)} "
                    f"(created={post_raw_created}). Refusing to export or score contaminated generations."
                )

    records: list[dict[str, Any]] = []
    completed_items: list[dict[str, Any]] = []
    missing_keys: list[str] = []
    exported_rows: list[dict[str, str]] = []
    prefix_emitted_count = 0
    prefix_unclosed_count = 0
    prefix_stripped_count = 0

    for idx, item in enumerate(items):
        key = str(item.get("key", idx))
        p = gen_dir / f"{key}.json"
        if not p.exists():
            missing_keys.append(key)
            continue
        rec = json.loads(p.read_text(encoding="utf-8"))
        # Always recompute exported response and actual prefix emission from raw_response so --export-only
        # accurately reflects the current --strip-contract-prefix setting instead of reusing stale outputs.
        exported_text, has_prefix, has_unclosed, was_stripped = _resolve_exported_response(
            rec,
            strip_prefix=bool(args.strip_contract_prefix),
        )
        if has_prefix:
            prefix_emitted_count += 1
        if has_unclosed:
            prefix_unclosed_count += 1
        if was_stripped:
            prefix_stripped_count += 1
        records.append(rec)
        completed_items.append(item)
        exported_rows.append({"prompt": rec["prompt"], "response": exported_text})

    identity = _validate_consistent_run_identity(
        records,
        expected_model=expected_model,
        expected_disable_thinking=expected_disable_thinking,
        expected_thinking_config=expected_thinking_config,
        expected_generation_config=expected_generation_config,
        expected_endpoint_identity=expected_endpoint_identity,
        require_verified_export=not bool(args.allow_unverified_legacy_export),
        gen_dir=gen_dir,
    )

    responses_path = out_dir / "responses.jsonl"
    with responses_path.open("w", encoding="utf-8") as fh:
        for row in exported_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Clear stale official eval artifacts before scoring so failed/partial exports never leave old files behind
    for stale_name in ("eval_results_strict.jsonl", "eval_results_loose.jsonl"):
        stale_path = out_dir / stale_name
        if stale_path.exists():
            stale_path.unlink()

    missing_count = len(missing_keys)
    if not records:
        score_metrics: dict[str, Any] = {
            "scorer_backend": "skipped_empty",
            "missing_keys": missing_keys[:50],
            "note": "Skipped official scoring because 0 items completed successfully.",
        }
    elif missing_count > 0 and not args.score_completed_only:
        score_metrics = {
            "scorer_backend": "skipped_incomplete",
            "missing_keys": missing_keys[:50],
            "note": (
                f"Skipped official scoring because {missing_count}/{len(items)} items are missing "
                "(re-run to complete failed items or pass --score-completed-only)."
            ),
        }
    else:
        score_items = completed_items if missing_count > 0 else items
        backend_label = (
            "official_instruction_following_eval_partial"
            if missing_count > 0
            else "official_instruction_following_eval"
        )
        score_input_path = input_path
        if args.limit is not None or missing_count > 0:
            score_input_path = out_dir / "input_scored.jsonl"
            with score_input_path.open("w", encoding="utf-8") as fh:
                for item in score_items:
                    fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        score_metrics = score_with_official_ifeval(
            input_jsonl=score_input_path,
            responses_jsonl=responses_path,
            out_dir=out_dir,
            official_ifeval_dir=args.official_ifeval_dir,
            backend_label=backend_label,
        )

    truncated_count = sum(1 for r in records if r.get("truncated"))
    total_prompt_tokens = sum(int(r.get("metadata", {}).get("token_summary", {}).get("prompt_tokens", 0)) for r in records)
    total_completion_tokens = sum(int(r.get("metadata", {}).get("token_summary", {}).get("completion_tokens", 0)) for r in records)

    summary = {
        "input_jsonl": str(input_path),
        "responses_jsonl": str(responses_path),
        "model": identity["model"],
        "requested": len(items),
        "completed": len(records),
        "missing": missing_count,
        "disable_thinking": identity["disable_thinking"],
        "thinking_config": identity["thinking_config"],
        "generation_config": identity["generation_config"],
        "endpoint_identity": identity["endpoint_identity"],
        "provenance_verified": identity["provenance_verified"],
        "strip_contract_prefix": bool(args.strip_contract_prefix),
        "prefix_emitted_count": prefix_emitted_count,
        "prefix_unclosed_count": prefix_unclosed_count,
        "prefix_emit_rate": round(100.0 * prefix_emitted_count / max(1, len(records)), 2),
        "prefix_stripped_count": prefix_stripped_count,
        "truncated_count": truncated_count,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "total_tokens": total_prompt_tokens + total_completion_tokens,
        "wall_seconds": round(time.perf_counter() - wall_started, 2),
        **score_metrics,
    }
    write_json_atomic(out_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    args = build_parser().parse_args()
    if args.env_file:
        load_env(Path(args.env_file))
    run(args)


if __name__ == "__main__":
    main()

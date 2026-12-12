from __future__ import annotations

import argparse
import functools
import gc
import inspect
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from posttrain.sft_data import (
    _OPEN_CONTRACT_EXACT_RE,
    _strip_leading_think_blocks,
    build_assistant_masked_example,
    load_jsonl_or_json,
    normalize_chat_record,
    split_leading_contract_prefix,
)


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train BF16 LoRA (r=64, alpha=128) SFT on Direct-SFT or Contract-Prefix-SFT JSONL "
            "with exact assistant-only loss masking, Transformers 4.x/5.x & ZeRO-3 support, and BF16 adapter merging."
        )
    )
    parser.add_argument("--model-name-or-path", required=True, help="Local path or HF ID of base model (e.g., Qwen3.5-9B).")
    parser.add_argument("--train-jsonl", default=None, help="Training messages JSONL (required unless --merge-only).")
    parser.add_argument("--val-jsonl", default=None, help="Optional held-out validation messages JSONL.")
    parser.add_argument(
        "--paired-jsonl",
        default=None,
        help="Optional companion arm train JSONL (e.g., contract_prefix_train.jsonl) to jointly filter overlong pairs symmetrically.",
    )
    parser.add_argument(
        "--paired-val-jsonl",
        default=None,
        help="Optional companion arm val JSONL to jointly filter overlong val pairs symmetrically.",
    )
    parser.add_argument("--output-dir", required=True, help="Directory for checkpoints, final LoRA adapter, and train_summary.json.")
    parser.add_argument(
        "--merge-output-dir",
        default=None,
        help="Optional directory to save merged BF16 full weights + tokenizer (ready for vLLM serving).",
    )
    parser.add_argument(
        "--merge-only",
        action="store_true",
        help="Skip training and only merge --adapter-dir (or --output-dir/adapter) into --merge-output-dir (rank-0 safe).",
    )
    parser.add_argument("--adapter-dir", default=None, help="Adapter directory for --merge-only (default: <output-dir>/adapter).")

    # LoRA hyperparameters (pure BF16, no QLoRA)
    parser.add_argument("--lora-r", type=positive_int, default=64)
    parser.add_argument("--lora-alpha", type=positive_int, default=128)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--target-modules",
        default="all-linear",
        help="PEFT target_modules: 'all-linear' (recommended for hybrid Qwen3.5 DeltaNet+Attn) or comma-separated module names.",
    )

    # Sequence & masking settings
    parser.add_argument("--max-seq-length", type=positive_int, default=36_864)
    parser.add_argument(
        "--drop-overlong",
        action="store_true",
        help="Drop examples exceeding --max-seq-length (requires --paired-jsonl or --allow-unpaired-drop when any row exceeds limit).",
    )
    parser.add_argument(
        "--allow-truncation",
        action="store_true",
        help="Explicitly allow single-arm truncation past --max-seq-length (disabled by default to protect paired alignment).",
    )
    parser.add_argument(
        "--allow-unpaired-drop",
        action="store_true",
        help="Explicitly allow --drop-overlong without --paired-jsonl (disabled by default to protect paired alignment).",
    )
    parser.add_argument(
        "--allow-thinking",
        action="store_true",
        help="Keep thinking mode enabled in chat template (disabled by default for Qwen3.5 non-thinking SFT).",
    )

    # Training hyperparameters (keep identical between Direct-SFT and Contract-Prefix-SFT)
    parser.add_argument("--num-train-epochs", type=float, default=2.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--lr-scheduler-type", default="cosine")
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--per-device-train-batch-size", type=positive_int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=positive_int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=positive_int, default=4)
    parser.add_argument("--logging-steps", type=positive_int, default=5)
    parser.add_argument("--save-strategy", choices=["no", "epoch", "steps"], default="epoch")
    parser.add_argument("--save-steps", type=positive_int, default=100)
    parser.add_argument("--eval-steps", type=positive_int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--attn-implementation", choices=["auto", "flash_attention_2", "sdpa", "eager"], default="auto")
    parser.add_argument(
        "--ce-chunk-size",
        type=non_negative_int,
        default=2048,
        help=(
            "Token chunk size for mathematically exact chunked lm_head + FP32 cross-entropy loss "
            "(default: 2048; avoids ~85 GiB full-logits peak VRAM on 36K sequences with 248K vocab; 0 disables)."
        ),
    )
    parser.add_argument(
        "--loss-weighting",
        choices=["token", "sample"],
        default="token",
        help=(
            "Cross-entropy loss weighting across mixed-length examples: "
            "'token' averages per supervised token (HF default; long 32K docs get ~60x weight of 500-tok replay); "
            "'sample' averages per-example mean CE equally across every sequence in the batch (LongWriter-style balance)."
        ),
    )
    parser.add_argument("--deepspeed", default=None, help="Optional DeepSpeed config JSON path.")
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Optional HF Trainer checkpoint directory to resume training from (e.g., <output-dir>/checkpoints/checkpoint-88).",
    )
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true", default=True)
    return parser


_NON_TEXT_PREFIXES = (
    "visual",
    "vision_tower",
    "vision_model",
    "vision_encoder",
    "audio_tower",
    "audio_encoder",
    "mm_projector",
    "multi_modal_projector",
    "embed_vision",
)


def _is_non_text_module(name: str) -> bool:
    parts = [p for p in name.split(".") if p]
    return any(part in _NON_TEXT_PREFIXES for part in parts)


def _select_language_linear_modules(model: Any, requested: str) -> str | list[str]:
    """Resolve PEFT target_modules while excluding unused vision/audio towers on multimodal models."""
    cleaned = requested.strip()
    if cleaned.lower() != "all-linear":
        mods = [m.strip() for m in cleaned.split(",") if m.strip()]
        if not mods:
            raise ValueError("--target-modules must not be empty")
        return mods

    has_non_text = any(_is_non_text_module(name) for name, _ in model.named_modules())
    if not has_non_text:
        return "all-linear"

    import torch.nn as nn

    selected: list[str] = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf == "lm_head" or _is_non_text_module(name):
            continue
        selected.append(name)
    if not selected:
        raise RuntimeError("No language-model nn.Linear modules found while resolving target_modules='all-linear'.")
    return selected


def _validate_deepspeed_config(ds_path: str | None) -> bool:
    """Validate DeepSpeed JSON (ensuring ZeRO-3 gathers 16-bit weights on save) and return whether ZeRO-3 is enabled."""
    if not ds_path:
        return False
    path = Path(ds_path)
    if not path.exists():
        raise FileNotFoundError(f"DeepSpeed config does not exist: {path}")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    zero_cfg = cfg.get("zero_optimization")
    if isinstance(zero_cfg, dict) and int(zero_cfg.get("stage", 0)) == 3:
        if zero_cfg.get("stage3_gather_16bit_weights_on_model_save") is not True:
            raise ValueError(
                "DeepSpeed ZeRO-3 config must set "
                "'zero_optimization.stage3_gather_16bit_weights_on_model_save': true "
                "so trainer.save_model() gathers full adapter weights cleanly across ranks."
            )
        return True
    return False


_RESUME_WEIGHT_MARKERS = (
    "adapter_model.safetensors",
    "adapter_model.bin",
    "model.safetensors",
    "pytorch_model.bin",
    "model.safetensors.index.json",
    "zero_to_fp32.py",
)


def _validate_resume_checkpoint(checkpoint_path: str | None) -> str | None:
    """Validate an explicit HF Trainer checkpoint directory before loading the base model."""
    if checkpoint_path is None:
        return None
    raw = str(checkpoint_path).strip()
    if not raw:
        return None
    path = Path(raw)
    if not path.is_dir():
        raise FileNotFoundError(f"Resume checkpoint directory does not exist: {path}")
    state_file = path / "trainer_state.json"
    if not state_file.is_file():
        raise FileNotFoundError(
            f"Resume checkpoint directory is missing trainer_state.json: {state_file}"
        )
    try:
        state_obj = json.loads(state_file.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Resume checkpoint has invalid trainer_state.json ({state_file}): {exc}") from exc
    if not isinstance(state_obj, dict):
        raise ValueError(f"Resume checkpoint trainer_state.json must be a JSON object: {state_file}")
    has_weights = any((path / marker).is_file() for marker in _RESUME_WEIGHT_MARKERS) or any(
        child.is_dir() and child.name.startswith("global_step") for child in path.iterdir()
    )
    if not has_weights:
        raise FileNotFoundError(
            f"Resume checkpoint directory contains no adapter/model weights: {path}"
        )
    return str(path)



def _unset_hf_deepspeed_config() -> None:
    """Clear Transformers' global HfDeepSpeedConfig singleton so post-ZeRO-3 CPU model loading succeeds."""
    for mod_name in (
        "transformers.integrations.deepspeed",
        "transformers.integrations",
        "transformers.deepspeed",
    ):
        try:
            mod = __import__(mod_name, fromlist=["unset_hf_deepspeed_config"])
        except Exception:
            continue
        unset_fn = getattr(mod, "unset_hf_deepspeed_config", None)
        if callable(unset_fn):
            try:
                unset_fn()
            except Exception:
                pass
        if hasattr(mod, "_hf_deepspeed_config_weak_ref"):
            try:
                setattr(mod, "_hf_deepspeed_config_weak_ref", None)
            except Exception:
                pass


def _load_model_bf16(
    model_name_or_path: str,
    *,
    attn_implementation: str | None = None,
    device_map: str | None = None,
    low_cpu_mem_usage: bool | None = True,
    trust_remote_code: bool = True,
) -> Any:
    """Load a BF16 CausalLM or multimodal text-generation wrapper (compatible with Transformers 4.x and 5.x)."""
    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    major_ver = 4
    try:
        major_ver = int(str(getattr(transformers, "__version__", "4")).split(".", 1)[0])
    except ValueError:
        major_ver = 4

    dtype_key = "dtype" if major_ver >= 5 else "torch_dtype"
    kwargs: dict[str, Any] = {
        dtype_key: torch.bfloat16,
        "trust_remote_code": trust_remote_code,
    }
    if low_cpu_mem_usage is not None:
        kwargs["low_cpu_mem_usage"] = low_cpu_mem_usage
    if attn_implementation is not None:
        kwargs["attn_implementation"] = attn_implementation
    if device_map is not None:
        kwargs["device_map"] = device_map

    def _from_pretrained(cls: Any) -> Any:
        try:
            return cls.from_pretrained(model_name_or_path, **kwargs)
        except TypeError:
            alt = dict(kwargs)
            val = alt.pop(dtype_key)
            alt["torch_dtype" if dtype_key == "dtype" else "dtype"] = val
            return cls.from_pretrained(model_name_or_path, **alt)

    try:
        return _from_pretrained(AutoModelForCausalLM)
    except ValueError as err:
        for cls_name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq"):
            fallback_cls = getattr(transformers, cls_name, None)
            if fallback_cls is not None:
                try:
                    return _from_pretrained(fallback_cls)
                except ValueError:
                    continue
        raise err


def _resolve_output_lm_head(model: Any) -> Any | None:
    """Locate the output projection module (`lm_head`) across DDP / DeepSpeed / PEFT / multimodal wrappers."""
    cur = model
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        get_out = getattr(cur, "get_output_embeddings", None)
        if callable(get_out):
            head = get_out()
            if head is not None:
                return head
        if hasattr(cur, "lm_head") and getattr(cur, "lm_head") is not None:
            return getattr(cur, "lm_head")
        if hasattr(cur, "module"):
            cur = cur.module
            continue
        if hasattr(cur, "get_base_model") and callable(cur.get_base_model):
            cur = cur.get_base_model()
            continue
        if hasattr(cur, "base_model"):
            cur = cur.base_model
            continue
        break
    return None


def chunked_causal_lm_loss(
    hidden_states: Any,
    labels: Any,
    lm_head: Any,
    *,
    chunk_size: int = 2048,
    num_items_in_batch: Any = None,
    loss_weighting: str = "token",
) -> Any:
    """Compute exact FP32 next-token cross-entropy in token chunks without materializing full [B, T, V] logits.

    - `loss_weighting="token"` (default): mathematically identical to HuggingFace `ForCausalLMLoss`
      (including `num_items_in_batch` token-sum normalization across gradient accumulation and DDP).
    - `loss_weighting="sample"`: computes per-example mean FP32 CE over valid tokens and averages equally
      across valid examples in the micro-batch (LongWriter-style balance preventing 32K documents from
      drowning out short general replay 60:1).
    """
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if loss_weighting not in {"token", "sample"}:
        raise ValueError(f"Unsupported loss_weighting: {loss_weighting!r} (expected 'token' or 'sample')")

    lm_weight = getattr(lm_head, "weight", None)
    target_dtype = lm_weight.dtype if lm_weight is not None else hidden_states.dtype

    def _chunk_ce_sum(h_chunk: Any, y_chunk: Any) -> Any:
        if h_chunk.dtype != target_dtype:
            h_chunk = h_chunk.to(dtype=target_dtype)
        logits_chunk = lm_head(h_chunk).float()
        return F.cross_entropy(logits_chunk, y_chunk, ignore_index=-100, reduction="sum")

    def _sum_valid_tokens(valid_hidden: Any, valid_labels: Any) -> Any:
        valid_count = int(valid_labels.numel())
        use_ckpt = bool(
            torch.is_grad_enabled()
            and (valid_hidden.requires_grad or (lm_weight is not None and getattr(lm_weight, "requires_grad", False)))
        )
        total_loss_sum = torch.zeros((), device=valid_hidden.device, dtype=torch.float32)
        for start in range(0, valid_count, chunk_size):
            end = min(valid_count, start + chunk_size)
            h_chunk = valid_hidden[start:end]
            y_chunk = valid_labels[start:end]
            if use_ckpt:
                chunk_loss = checkpoint(_chunk_ce_sum, h_chunk, y_chunk, use_reentrant=False, preserve_rng_state=False)
            else:
                chunk_loss = _chunk_ce_sum(h_chunk, y_chunk)
            total_loss_sum = total_loss_sum + chunk_loss
        return total_loss_sum

    if loss_weighting == "sample":
        shift_hidden_3d = hidden_states[..., :-1, :]
        shift_labels_2d = labels[..., 1:]
        if shift_labels_2d.device != shift_hidden_3d.device:
            shift_labels_2d = shift_labels_2d.to(shift_hidden_3d.device)
        if shift_hidden_3d.ndim == 2:
            shift_hidden_3d = shift_hidden_3d.unsqueeze(0)
            shift_labels_2d = shift_labels_2d.unsqueeze(0)
        per_example_losses: list[Any] = []
        for batch_idx in range(shift_labels_2d.size(0)):
            b_mask = shift_labels_2d[batch_idx].ne(-100)
            b_labels = shift_labels_2d[batch_idx][b_mask]
            b_count = int(b_labels.numel())
            if b_count == 0:
                continue
            b_hidden = shift_hidden_3d[batch_idx][b_mask]
            per_example_losses.append(_sum_valid_tokens(b_hidden, b_labels) / float(b_count))
        if not per_example_losses:
            return hidden_states.sum().float() * 0.0
        return torch.stack(per_example_losses).mean()

    shift_hidden = hidden_states[..., :-1, :].reshape(-1, hidden_states.size(-1))
    shift_labels = labels[..., 1:].reshape(-1)
    if shift_labels.device != shift_hidden.device:
        shift_labels = shift_labels.to(shift_hidden.device)

    valid_mask = shift_labels.ne(-100)
    valid_hidden = shift_hidden[valid_mask]
    valid_labels = shift_labels[valid_mask]
    valid_count = int(valid_labels.numel())
    if valid_count == 0:
        return hidden_states.sum().float() * 0.0

    total_loss_sum = _sum_valid_tokens(valid_hidden, valid_labels)

    if num_items_in_batch is not None:
        if isinstance(num_items_in_batch, torch.Tensor):
            denom = num_items_in_batch.to(device=total_loss_sum.device, dtype=torch.float32)
        else:
            denom = torch.tensor(float(num_items_in_batch), device=total_loss_sum.device, dtype=torch.float32)
        return total_loss_sum / torch.clamp(denom, min=1.0)
    return total_loss_sum / float(valid_count)


def enable_chunked_ce_loss(
    model: Any,
    *,
    chunk_size: int = 2048,
    loss_weighting: str = "token",
) -> Any:
    """Wrap the base model's `forward` so training/eval calls with `labels` use chunked `lm_head` cross-entropy.

    Preserves native HF `Trainer.compute_loss` (`average_tokens_across_devices`, `num_items_in_batch`,
    DDP gradient buckets, PEFT wrappers, and unmodified saved adapter weights) while avoiding full-sequence
    `[B, T, V]` logit materialization.
    """
    if loss_weighting not in {"token", "sample"}:
        raise ValueError(f"Unsupported loss_weighting: {loss_weighting!r} (expected 'token' or 'sample')")
    if chunk_size <= 0:
        return model

    target = model
    if hasattr(target, "get_base_model") and callable(target.get_base_model):
        target = target.get_base_model()
    lm_head = _resolve_output_lm_head(target)
    if lm_head is None:
        raise RuntimeError("Cannot enable chunked CE loss: failed to locate lm_head on model.")

    orig_forward = getattr(target, "_orig_forward_before_chunked_ce", target.forward)
    target._orig_forward_before_chunked_ce = orig_forward

    @functools.wraps(orig_forward)
    def _chunked_forward(*args: Any, **kwargs: Any) -> Any:
        labels = kwargs.get("labels")
        if labels is None:
            return orig_forward(*args, **kwargs)

        num_items_in_batch = kwargs.get("num_items_in_batch")
        no_label_kwargs = {
            k: v for k, v in kwargs.items() if k not in {"labels", "num_items_in_batch", "logits_to_keep"}
        }
        captured: dict[str, Any] = {}

        def _capture_and_stub_lm_head(_mod: Any, lm_args: tuple[Any, ...]) -> tuple[Any, ...]:
            if not lm_args:
                return lm_args
            h = lm_args[0]
            captured["hidden_states"] = h
            if hasattr(h, "ndim") and h.ndim >= 2:
                stub = h[:, :1, ...] if h.ndim >= 3 else h[:1, ...]
                if hasattr(stub, "detach"):
                    stub = stub.detach()
                return (stub,) + lm_args[1:]
            return lm_args

        hook = lm_head.register_forward_pre_hook(_capture_and_stub_lm_head)
        try:
            outputs = orig_forward(*args, **no_label_kwargs)
        finally:
            hook.remove()

        hidden_states = captured.get("hidden_states")
        if hidden_states is None:
            raise RuntimeError("Chunked CE hook did not observe hidden_states entering lm_head during forward.")
        if tuple(hidden_states.shape[:2]) != tuple(labels.shape[:2]):
            raise RuntimeError(
                f"Chunked CE hidden_states shape {tuple(hidden_states.shape[:2])} does not match "
                f"labels shape {tuple(labels.shape[:2])}."
            )

        loss = chunked_causal_lm_loss(
            hidden_states,
            labels,
            lm_head,
            chunk_size=chunk_size,
            num_items_in_batch=None if loss_weighting == "sample" else num_items_in_batch,
            loss_weighting=loss_weighting,
        )
        if hasattr(outputs, "loss"):
            outputs.loss = loss
            return outputs
        if isinstance(outputs, dict):
            outputs["loss"] = loss
            return outputs
        if isinstance(outputs, tuple):
            return (loss,) + outputs
        raise RuntimeError(f"Unsupported model output type for chunked CE loss: {type(outputs).__name__}")

    target.forward = _chunked_forward
    target._chunked_ce_size = int(chunk_size)
    target._chunked_ce_loss_weighting = loss_weighting
    return model


def _is_rank0() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def _resolve_attn_implementation(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import flash_attn  # type: ignore[import-not-found]  # noqa: F401

        return "flash_attention_2"
    except Exception:
        return "sdpa"


def _compute_warmup_steps(
    *,
    num_train_examples: int,
    effective_batch_size: int,
    num_train_epochs: float,
    warmup_ratio: float,
) -> tuple[int, int]:
    """Estimate (total_steps, warmup_steps) for logging; actual schedule uses exact native float ratio."""
    if warmup_ratio < 0.0 or warmup_ratio >= 1.0:
        raise ValueError("warmup_ratio must satisfy 0.0 <= warmup_ratio < 1.0")
    steps_per_epoch = max(1, math.ceil(num_train_examples / max(1, effective_batch_size)))
    total_steps = max(1, math.ceil(steps_per_epoch * num_train_epochs))
    warmup_steps = int(math.ceil(total_steps * warmup_ratio)) if warmup_ratio > 0.0 else 0
    return total_steps, warmup_steps


def build_training_arguments_kwargs(
    args: argparse.Namespace,
    *,
    ta_params: Any,
    out_dir: Path,
    num_train_examples: int,
    has_val: bool,
    world_size: int,
    cuda_available: bool,
) -> tuple[dict[str, Any], int, int]:
    """Build TrainingArguments kwargs preserving exact float warmup ratio on both Transformers 4.x and 5.26+."""
    use_gc = not args.no_gradient_checkpointing
    eff_batch = max(1, world_size * args.per_device_train_batch_size * args.gradient_accumulation_steps)
    total_steps, est_warmup_steps = _compute_warmup_steps(
        num_train_examples=num_train_examples,
        effective_batch_size=eff_batch,
        num_train_epochs=args.num_train_epochs,
        warmup_ratio=args.warmup_ratio,
    )
    eval_key = "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"
    ta_kwargs: dict[str, Any] = {
        "output_dir": str(out_dir / "checkpoints"),
        "num_train_epochs": args.num_train_epochs,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "lr_scheduler_type": args.lr_scheduler_type,
        "max_grad_norm": args.max_grad_norm,
        "bf16": True,
        "gradient_checkpointing": use_gc,
        "logging_steps": args.logging_steps,
        "save_strategy": args.save_strategy,
        "save_steps": args.save_steps,
        "save_total_limit": 2,
        eval_key: "steps" if has_val else "no",
        "seed": args.seed,
        "data_seed": args.seed,
        "report_to": "none",
        "remove_unused_columns": False,
        "ddp_find_unused_parameters": False,
        "dataloader_num_workers": 2,
    }
    # Preserve exact native float ratio without premature rounding:
    # Transformers 4.x uses warmup_ratio; Transformers 5.x accepts float ratio directly in warmup_steps.
    if "warmup_ratio" in ta_params:
        ta_kwargs["warmup_ratio"] = float(args.warmup_ratio)
    else:
        ta_kwargs["warmup_steps"] = float(args.warmup_ratio)

    if has_val:
        ta_kwargs["eval_steps"] = args.eval_steps
    if "prediction_loss_only" in ta_params:
        ta_kwargs["prediction_loss_only"] = True
    if getattr(args, "loss_weighting", "token") == "sample" and "average_tokens_across_devices" in ta_params:
        ta_kwargs["average_tokens_across_devices"] = False
    if cuda_available and "tf32" in ta_params:
        ta_kwargs["tf32"] = True
    if use_gc and "gradient_checkpointing_kwargs" in ta_params:
        ta_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    if args.deepspeed:
        ta_kwargs["deepspeed"] = args.deepspeed
    return ta_kwargs, total_steps, est_warmup_steps


def _token_stats(examples: list[dict[str, Any]]) -> dict[str, Any]:
    if not examples:
        return {
            "count": 0,
            "truncated": 0,
            "total_tokens": 0,
            "total_supervised_tokens": 0,
            "p50_tokens": 0,
            "p95_tokens": 0,
            "max_tokens": 0,
        }
    lens = sorted(len(ex["input_ids"]) for ex in examples)
    n = len(lens)
    return {
        "count": n,
        "truncated": sum(1 for ex in examples if ex.get("truncated")),
        "total_tokens": sum(lens),
        "total_supervised_tokens": sum(int(ex.get("supervised_tokens", 0)) for ex in examples),
        "p50_tokens": lens[n // 2],
        "p95_tokens": lens[min(n - 1, int(round(0.95 * (n - 1))))],
        "max_tokens": lens[-1],
    }


def _assert_paired_row_alignment(
    idx: int,
    row: dict[str, Any],
    msgs: list[dict[str, str]],
    pair_row: dict[str, Any],
    pair_msgs: list[dict[str, str]],
) -> tuple[bool, bool] | None:
    """Ensure row `idx` in train_jsonl and paired_jsonl refer to opposite arms of the exact same sample.

    Returns `(primary_has_prefix, pair_has_prefix)` for non-replay paired rows so the caller can enforce
    consistent arm polarity across the entire split, or `None` for shared identical general-replay rows.
    """
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    pair_meta = pair_row.get("meta") if isinstance(pair_row.get("meta"), dict) else {}
    for key in ("spec_id", "replay_id", "source"):
        v1 = meta.get(key)
        v2 = pair_meta.get(key)
        if (v1 is not None or v2 is not None) and v1 != v2:
            raise ValueError(
                f"Paired JSONL alignment mismatch at index {idx} on meta.{key}: {v1!r} vs {v2!r}"
            )
    user_turns = [m["content"] for m in msgs if m["role"] == "user"]
    pair_user_turns = [m["content"] for m in pair_msgs if m["role"] == "user"]
    if user_turns != pair_user_turns:
        raise ValueError(
            f"Paired JSONL user-prompt mismatch at index {idx} (misordered or unrelated companion file)."
        )

    source = meta.get("source")
    if source == "general_replay":
        if msgs != pair_msgs:
            raise ValueError(
                f"Paired JSONL general_replay mismatch at index {idx}: replay turns must be identical across arms."
            )
        return None

    v1_var = meta.get("variant")
    v2_var = pair_meta.get("variant")
    if v1_var is not None or v2_var is not None:
        if {v1_var, v2_var} != {"direct", "contract_prefix"}:
            raise ValueError(
                f"Paired JSONL must pair opposite variants ('direct' vs 'contract_prefix') at index {idx}, "
                f"got {v1_var!r} vs {v2_var!r}."
            )

    if len(msgs) != len(pair_msgs) or [m["role"] for m in msgs] != [m["role"] for m in pair_msgs]:
        raise ValueError(
            f"Paired JSONL conversation structure mismatch at index {idx}: "
            f"roles={[m['role'] for m in msgs]} vs {[m['role'] for m in pair_msgs]}."
        )
    if msgs[:-1] != pair_msgs[:-1]:
        raise ValueError(
            f"Paired JSONL conversation history mismatch at index {idx}: "
            "all preceding system/user/assistant turns must be identical across paired arms."
        )
    if msgs[-1]["role"] != "assistant":
        raise ValueError(f"Paired JSONL final turn must be assistant at index {idx}.")
    if msgs[-1].get("reasoning_content") != pair_msgs[-1].get("reasoning_content"):
        raise ValueError(f"Paired JSONL final-turn reasoning_content mismatch at index {idx}.")

    c1, rem1 = split_leading_contract_prefix(msgs[-1]["content"])
    c2, rem2 = split_leading_contract_prefix(pair_msgs[-1]["content"])
    has_prefix_1 = c1 is not None
    has_prefix_2 = c2 is not None
    if has_prefix_1 == has_prefix_2:
        arm_desc = "both have <contract> prefix" if has_prefix_1 else "neither has <contract> prefix (e.g. Direct paired with Direct)"
        raise ValueError(
            f"Paired JSONL invalid arm pairing at index {idx}: {arm_desc}. "
            "Pass the companion arm file (Direct paired with Contract-Prefix)."
        )
    direct_body = rem2.strip() if has_prefix_1 else rem1.strip()
    stripped_prefix_body = rem1.strip() if has_prefix_1 else rem2.strip()
    direct_post_think, _, _ = _strip_leading_think_blocks(direct_body)
    direct_hidden_contract, _ = split_leading_contract_prefix(direct_post_think)
    direct_open_contract = bool(
        _OPEN_CONTRACT_EXACT_RE.match(direct_body) or _OPEN_CONTRACT_EXACT_RE.match(direct_post_think)
    )
    if direct_hidden_contract is not None or direct_open_contract:
        raise ValueError(
            f"Paired JSONL invalid Direct arm at index {idx}: Direct output contains a leading/unclosed <contract> prefix (raw or after <think>)."
        )
    if stripped_prefix_body != direct_body:
        raise ValueError(
            f"Paired JSONL post-prefix assistant body mismatch at index {idx}."
        )
    return (has_prefix_1, has_prefix_2)


def _tokenize_split(
    jsonl_path: str | Path,
    tokenizer: Any,
    *,
    max_seq_length: int,
    drop_overlong: bool,
    disable_thinking: bool,
    paired_jsonl: str | Path | None = None,
    allow_truncation: bool = False,
    allow_unpaired_drop: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    primary_path = Path(jsonl_path)
    raw_rows = load_jsonl_or_json(primary_path)
    paired_rows: list[dict[str, Any]] | None = None
    if paired_jsonl is not None:
        companion_path = Path(paired_jsonl)
        if primary_path.resolve() == companion_path.resolve():
            raise ValueError(
                f"--paired-jsonl cannot be the same file as primary input ({primary_path}); "
                "pass the companion arm JSONL (Direct vs Contract-Prefix)."
            )
        paired_rows = load_jsonl_or_json(companion_path)
        if len(paired_rows) != len(raw_rows):
            raise ValueError(
                f"Paired JSONL row count mismatch: {jsonl_path} ({len(raw_rows)}) vs {paired_jsonl} ({len(paired_rows)})"
            )

    examples: list[dict[str, Any]] = []
    dropped_invalid = 0
    dropped_overlong = 0
    dropped_overlong_by_pair = 0
    dropped_unsupervised = 0
    dropped_unsupervised_by_pair = 0
    expected_arm_polarity: tuple[bool, bool] | None = None

    for idx, row in enumerate(raw_rows):
        msgs = normalize_chat_record(row, min_assistant_chars=1)
        pair_msgs: list[dict[str, str]] | None = None
        if paired_rows is not None:
            pair_row = paired_rows[idx]
            pair_msgs = normalize_chat_record(pair_row, min_assistant_chars=1)
            if msgs is None or pair_msgs is None:
                raise ValueError(
                    f"Invalid chat record at index {idx} in paired split "
                    f"(primary_valid={msgs is not None}, paired_valid={pair_msgs is not None})."
                )
            polarity = _assert_paired_row_alignment(idx, row, msgs, pair_row, pair_msgs)
            if polarity is not None:
                if expected_arm_polarity is None:
                    expected_arm_polarity = polarity
                elif polarity != expected_arm_polarity:
                    raise ValueError(
                        f"Paired JSONL arm polarity flipped at index {idx}: "
                        f"expected {expected_arm_polarity}, got {polarity}."
                    )
        elif msgs is None:
            dropped_invalid += 1
            continue

        assert msgs is not None
        ex = build_assistant_masked_example(
            tokenizer,
            msgs,
            max_seq_length=max_seq_length,
            disable_thinking=disable_thinking,
        )
        pair_overlong = False
        pair_unsupervised = False
        if paired_rows is not None:
            assert pair_msgs is not None
            pair_ex = build_assistant_masked_example(
                tokenizer,
                pair_msgs,
                max_seq_length=max_seq_length,
                disable_thinking=disable_thinking,
            )
            pair_overlong = bool(pair_ex["truncated"])
            pair_unsupervised = pair_ex["supervised_tokens"] <= 0

        if ex["truncated"] or pair_overlong:
            if drop_overlong:
                dropped_overlong += 1
                if pair_overlong and not ex["truncated"]:
                    dropped_overlong_by_pair += 1
                continue
            if not allow_truncation:
                raise RuntimeError(
                    f"Example index {idx} in {jsonl_path} (or its companion pair) exceeds max_seq_length={max_seq_length}. "
                    "Independent truncation breaks strict 1:1 Direct vs Contract-Prefix pairing! "
                    "Pre-filter jointly via prepare_sft_mix.py --tokenizer-path ... --max-seq-length ..., "
                    "or pass --paired-jsonl <other_arm.jsonl> --drop-overlong, or increase --max-seq-length "
                    "(pass --allow-truncation only if you deliberately want asymmetric truncation)."
                )
        if ex["supervised_tokens"] <= 0 or pair_unsupervised:
            dropped_unsupervised += 1
            if pair_unsupervised and ex["supervised_tokens"] > 0:
                dropped_unsupervised_by_pair += 1
            continue
        examples.append(ex)

    if drop_overlong and dropped_overlong > 0 and paired_rows is None and not allow_unpaired_drop:
        raise RuntimeError(
            f"--drop-overlong dropped {dropped_overlong} row(s) from {jsonl_path} without --paired-jsonl, "
            "which breaks strict 1:1 pairing between Direct-SFT and Contract-Prefix-SFT! "
            "Pass --paired-jsonl <companion_arm.jsonl> (or pre-filter via prepare_sft_mix.py --tokenizer-path), "
            "or pass --allow-unpaired-drop to override."
        )

    stats = {
        **_token_stats(examples),
        "raw_rows": len(raw_rows),
        "dropped_invalid": dropped_invalid,
        "dropped_overlong": dropped_overlong,
        "dropped_overlong_by_pair": dropped_overlong_by_pair,
        "dropped_unsupervised": dropped_unsupervised,
        "dropped_unsupervised_by_pair": dropped_unsupervised_by_pair,
        "paired_length_checked": paired_rows is not None,
    }
    return examples, stats


def merge_lora_adapter(
    *,
    base_model_path: str,
    adapter_dir: str | Path,
    merge_output_dir: str | Path,
    trust_remote_code: bool = True,
) -> dict[str, Any]:
    """Merge BF16 LoRA adapter into base model on CPU (OOM-proof) and save safetensors + tokenizer."""
    from peft import PeftModel
    from transformers import AutoTokenizer

    # Always clear any active HfDeepSpeedConfig singleton before loading CPU weights
    _unset_hf_deepspeed_config()

    started = time.perf_counter()
    adapter_path = Path(adapter_dir)
    out_path = Path(merge_output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        str(adapter_path) if (adapter_path / "tokenizer_config.json").exists() else base_model_path,
        trust_remote_code=trust_remote_code,
    )
    base_model = _load_model_bf16(
        base_model_path,
        device_map="cpu",
        low_cpu_mem_usage=True,
        trust_remote_code=trust_remote_code,
    )
    peft_model = PeftModel.from_pretrained(
        base_model,
        str(adapter_path),
        device_map="cpu",
    )
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(str(out_path), safe_serialization=True, max_shard_size="5GB")
    tokenizer.save_pretrained(str(out_path))
    elapsed = round(time.perf_counter() - started, 2)
    return {
        "base_model": base_model_path,
        "adapter_dir": str(adapter_path),
        "merge_output_dir": str(out_path),
        "merge_elapsed_seconds": elapsed,
    }


def _merge_in_clean_subprocess(
    *,
    base_model_path: str,
    output_dir: Path,
    adapter_dir: Path,
    merge_output_dir: str | Path,
) -> dict[str, Any]:
    """Run --merge-only in a fresh non-distributed Python subprocess so ZeRO-3 state cannot affect CPU merge."""
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"RANK", "LOCAL_RANK", "WORLD_SIZE", "GROUP_RANK", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"}
        and not k.startswith("DEEPSPEED_")
    }
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--merge-only",
        "--model-name-or-path",
        base_model_path,
        "--output-dir",
        str(output_dir),
        "--adapter-dir",
        str(adapter_dir),
        "--merge-output-dir",
        str(merge_output_dir),
    ]
    proc = subprocess.run(cmd, env=clean_env, capture_output=True, text=True, check=True)
    stdout = proc.stdout.strip()
    if stdout:
        try:
            start_idx = stdout.rfind("{")
            if start_idx >= 0:
                return json.loads(stdout[start_idx:])
        except json.JSONDecodeError:
            pass
    return {
        "base_model": base_model_path,
        "adapter_dir": str(adapter_dir),
        "merge_output_dir": str(merge_output_dir),
        "merge_isolated_subprocess": True,
    }


def run_train(args: argparse.Namespace) -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import Dataset
    from transformers import AutoTokenizer, Trainer, TrainingArguments, set_seed

    if not args.train_jsonl:
        raise ValueError("--train-jsonl is required unless --merge-only is specified.")
    if args.loss_weighting == "sample" and args.ce_chunk_size == 0 and (
        args.per_device_train_batch_size > 1 or args.per_device_eval_batch_size > 1
    ):
        raise ValueError(
            "--loss-weighting sample with per_device batch size > 1 requires --ce-chunk-size > 0 "
            "so per-example mean CE is computed individually for each sequence."
        )
    zero3_enabled = _validate_deepspeed_config(args.deepspeed)
    resume_ckpt = _validate_resume_checkpoint(args.resume_from_checkpoint)

    # Seed RNGs BEFORE model/LoRA initialization so both SFT arms start from identical LoRA weights!
    set_seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    started = time.perf_counter()
    out_dir = Path(args.output_dir)
    adapter_dir = out_dir / "adapter"
    out_dir.mkdir(parents=True, exist_ok=True)

    disable_thinking = not args.allow_thinking
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_examples, train_stats = _tokenize_split(
        args.train_jsonl,
        tokenizer,
        max_seq_length=args.max_seq_length,
        drop_overlong=args.drop_overlong,
        disable_thinking=disable_thinking,
        paired_jsonl=args.paired_jsonl,
        allow_truncation=args.allow_truncation,
        allow_unpaired_drop=args.allow_unpaired_drop,
    )
    if not train_examples:
        raise RuntimeError(f"Zero valid training examples loaded from {args.train_jsonl}")

    val_examples: list[dict[str, Any]] = []
    val_stats: dict[str, Any] | None = None
    if args.val_jsonl and Path(args.val_jsonl).exists():
        val_examples, val_stats = _tokenize_split(
            args.val_jsonl,
            tokenizer,
            max_seq_length=args.max_seq_length,
            drop_overlong=args.drop_overlong,
            disable_thinking=disable_thinking,
            paired_jsonl=args.paired_val_jsonl,
            allow_truncation=args.allow_truncation,
            allow_unpaired_drop=args.allow_unpaired_drop,
        )

    if _is_rank0():
        print(
            f"[tokenize] train={train_stats} | val={val_stats}",
            flush=True,
        )

    class _ListDataset(Dataset):
        def __init__(self, items: list[dict[str, Any]]) -> None:
            self._items = items

        def __len__(self) -> int:
            return len(self._items)

        def __getitem__(self, idx: int) -> dict[str, list[int]]:
            it = self._items[idx]
            return {
                "input_ids": it["input_ids"],
                "attention_mask": it["attention_mask"],
                "labels": it["labels"],
            }

    pad_id = int(tokenizer.pad_token_id)

    def _collate(features: list[dict[str, list[int]]]) -> dict[str, Any]:
        max_len = max(len(f["input_ids"]) for f in features)
        if len(features) > 1 and max_len % 8 != 0:
            max_len = ((max_len + 7) // 8) * 8
        batch_ids: list[list[int]] = []
        batch_mask: list[list[int]] = []
        batch_labels: list[list[int]] = []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            batch_ids.append(f["input_ids"] + [pad_id] * pad_n)
            batch_mask.append(f["attention_mask"] + [0] * pad_n)
            batch_labels.append(f["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }

    # Build TrainingArguments BEFORE loading base model so DeepSpeed ZeRO-3 HfDeepSpeedConfig
    # takes effect during from_pretrained() (per HF Transformers DeepSpeed documentation).
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    ta_kwargs, total_steps, warmup_steps = build_training_arguments_kwargs(
        args,
        ta_params=ta_params,
        out_dir=out_dir,
        num_train_examples=len(train_examples),
        has_val=bool(val_examples),
        world_size=world_size,
        cuda_available=torch.cuda.is_available(),
    )
    training_args = TrainingArguments(**ta_kwargs)

    attn_impl = _resolve_attn_implementation(args.attn_implementation)
    if _is_rank0():
        print(
            f"[model] loading BF16 base model from {args.model_name_or_path} "
            f"(attn={attn_impl}, zero3={zero3_enabled}, ce_chunk_size={args.ce_chunk_size}, "
            f"loss_weighting={args.loss_weighting})",
            flush=True,
        )

    model = _load_model_bf16(
        args.model_name_or_path,
        attn_implementation=attn_impl,
        low_cpu_mem_usage=None if zero3_enabled else True,
        trust_remote_code=args.trust_remote_code,
    )
    use_gc = not args.no_gradient_checkpointing
    if use_gc:
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        text_cfg = getattr(model.config, "text_config", None)
        if text_cfg is not None and hasattr(text_cfg, "use_cache"):
            text_cfg.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    if args.ce_chunk_size > 0:
        enable_chunked_ce_loss(model, chunk_size=args.ce_chunk_size, loss_weighting=args.loss_weighting)

    resolved_targets = _select_language_linear_modules(model, args.target_modules)
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=resolved_targets,
    )
    # Re-seed right before get_peft_model so LoRA A/B initialization is strictly deterministic across runs
    set_seed(args.seed)
    model = get_peft_model(model, lora_cfg)
    trainable_params, total_params = model.get_nb_trainable_parameters()
    if total_params == 0:
        trainable_params = sum(
            getattr(p, "ds_numel", p.numel()) for p in model.parameters() if p.requires_grad
        )
        total_params = sum(getattr(p, "ds_numel", p.numel()) for p in model.parameters())
    if _is_rank0():
        print(
            f"[lora] r={args.lora_r}, alpha={args.lora_alpha}, target={args.target_modules} | "
            f"trainable={trainable_params:,} / {total_params:,} ({100.0 * trainable_params / max(1, total_params):.2f}%)",
            flush=True,
        )

    trainer_params = inspect.signature(Trainer.__init__).parameters
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": _ListDataset(train_examples),
        "eval_dataset": _ListDataset(val_examples) if val_examples else None,
        "data_collator": _collate,
    }
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)
    del trainer_kwargs
    if args.loss_weighting == "sample":
        # Ensure HF Trainer uses standard per-step gradient-accumulation division instead of token-sum scaling.
        trainer.model_accepts_loss_kwargs = False
        if _is_rank0():
            print(
                f"[loss] loss_weighting=sample enabled (model_accepts_loss_kwargs={trainer.model_accepts_loss_kwargs})",
                flush=True,
            )
    if resume_ckpt and _is_rank0():
        print(f"[resume] resuming training from {resume_ckpt}", flush=True)
    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
    eval_metrics = trainer.evaluate() if val_examples else None

    # Call trainer.save_model() on ALL ranks so DeepSpeed ZeRO-3 / FSDP gathers full 16-bit adapter weights safely.
    adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(adapter_dir))
    if _is_rank0():
        tokenizer.save_pretrained(str(adapter_dir))

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()

    # Tear down ALL training references & global HfDeepSpeedConfig cleanly before optional CPU merge
    del trainer
    del model
    del training_args
    del train_examples
    del val_examples
    del tokenizer
    gc.collect()
    _unset_hf_deepspeed_config()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    merge_info: dict[str, Any] | None = None
    if _is_rank0() and args.merge_output_dir:
        print(f"[merge] merging BF16 LoRA adapter into {args.merge_output_dir} on CPU...", flush=True)
        if zero3_enabled:
            merge_info = _merge_in_clean_subprocess(
                base_model_path=args.model_name_or_path,
                output_dir=out_dir,
                adapter_dir=adapter_dir,
                merge_output_dir=args.merge_output_dir,
            )
        else:
            merge_info = merge_lora_adapter(
                base_model_path=args.model_name_or_path,
                adapter_dir=adapter_dir,
                merge_output_dir=args.merge_output_dir,
                trust_remote_code=args.trust_remote_code,
            )

    if _is_rank0():
        summary = {
            "model_name_or_path": args.model_name_or_path,
            "train_jsonl": str(args.train_jsonl),
            "val_jsonl": str(args.val_jsonl) if args.val_jsonl else None,
            "paired_jsonl": str(args.paired_jsonl) if args.paired_jsonl else None,
            "adapter_dir": str(adapter_dir),
            "merge_info": merge_info,
            "world_size": world_size,
            "effective_batch_size": world_size * args.per_device_train_batch_size * args.gradient_accumulation_steps,
            "attn_implementation": attn_impl,
            "disable_thinking": disable_thinking,
            "lora": {
                "r": args.lora_r,
                "alpha": args.lora_alpha,
                "dropout": args.lora_dropout,
                "target_modules": args.target_modules,
                "resolved_target_module_count": len(resolved_targets) if isinstance(resolved_targets, list) else "all-linear",
                "trainable_params": trainable_params,
                "total_params": total_params,
                "trainable_pct": round(100.0 * trainable_params / max(1, total_params), 4),
            },
            "hyperparams": {
                "max_seq_length": args.max_seq_length,
                "ce_chunk_size": args.ce_chunk_size,
                "loss_weighting": args.loss_weighting,
                "num_train_epochs": args.num_train_epochs,
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
                "warmup_ratio": args.warmup_ratio,
                "warmup_steps": warmup_steps,
                "estimated_total_steps": total_steps,
                "lr_scheduler_type": args.lr_scheduler_type,
                "seed": args.seed,
                "resume_from_checkpoint": resume_ckpt,
            },
            "train_token_stats": train_stats,
            "val_token_stats": val_stats,
            "train_metrics": dict(train_result.metrics),
            "eval_metrics": dict(eval_metrics) if eval_metrics else None,
            "total_elapsed_seconds": round(time.perf_counter() - started, 2),
        }
        (out_dir / "train_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


def main() -> None:
    args = build_parser().parse_args()
    if args.merge_only:
        if not args.merge_output_dir:
            raise ValueError("--merge-output-dir is required when using --merge-only.")
        if args.resume_from_checkpoint:
            raise ValueError("--resume-from-checkpoint cannot be combined with --merge-only.")
        # Guard against concurrent duplicate merges when launched under torchrun/multi-rank
        if not _is_rank0():
            return
        adapter_dir = args.adapter_dir or str(Path(args.output_dir) / "adapter")
        info = merge_lora_adapter(
            base_model_path=args.model_name_or_path,
            adapter_dir=adapter_dir,
            merge_output_dir=args.merge_output_dir,
            trust_remote_code=args.trust_remote_code,
        )
        print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)
        return
    run_train(args)


if __name__ == "__main__":
    main()

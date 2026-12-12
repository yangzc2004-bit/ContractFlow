from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from posttrain.synthesis import strip_contract_prefix
from posttrain.sft_data import (
    build_assistant_masked_example,
    build_paired_sft_mixes,
    normalize_chat_record,
    split_leading_contract_prefix,
    verify_paired_sft_rows,
)


_SCRIPT_PATHS: dict[str, tuple[str, ...]] = {
    "prepare_sft_mix.py": ("posttrain", "prepare_mix.py"),
    "train_sft_lora.py": ("posttrain", "train_lora.py"),
    "run_ifeval.py": ("benchmarks", "ifeval", "run.py"),
    "run_statelong.py": ("benchmarks", "statelong", "run.py"),
    "run_longbench_write.py": ("benchmarks", "longbench_write", "run.py"),
    "run_longgenbench.py": ("benchmarks", "longgenbench", "run.py"),
}


def _load_script_module(name: str, filename: str) -> Any:
    root = Path(__file__).resolve().parents[1]
    rel = _SCRIPT_PATHS.get(filename, ("scripts", filename))
    spec = importlib.util.spec_from_file_location(name, root.joinpath(*rel))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_normalize_chat_record_supports_openai_sharegpt_alpaca_and_filters_bad() -> None:
    openai_rec = {
        "messages": [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Explain quorum consensus."},
            {"role": "assistant", "content": "Quorum consensus requires a majority of replicas to agree."},
        ]
    }
    norm_o = normalize_chat_record(openai_rec)
    assert norm_o is not None and len(norm_o) == 3 and norm_o[-1]["role"] == "assistant"

    sharegpt_rec = {
        "conversations": [
            {"from": "human", "value": "List three prime numbers."},
            {"from": "gpt", "value": "Three prime numbers are 2, 3, and 5."},
        ]
    }
    norm_s = normalize_chat_record(sharegpt_rec)
    assert norm_s is not None and norm_s[0]["role"] == "user" and norm_s[1]["role"] == "assistant"

    alpaca_rec = {
        "instruction": "Summarize the paragraph.",
        "input": "Distributed logs preserve total order.",
        "output": "Distributed logs maintain a globally ordered sequence of events.",
    }
    norm_a = normalize_chat_record(alpaca_rec)
    assert norm_a is not None and "Distributed logs preserve" in norm_a[0]["content"]

    # Bad turns / overlong / too short are rejected cleanly
    assert normalize_chat_record({"messages": [{"role": "user", "content": "No reply"}]}) is None
    assert normalize_chat_record(
        {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "ok"}]},
        min_assistant_chars=10,
    ) is None
    assert normalize_chat_record(openai_rec, max_total_chars=20) is None


def test_verify_paired_sft_rows_and_build_paired_mixes(tmp_path: Path) -> None:
    direct_rows = []
    prefix_rows = []
    for i in range(1, 21):
        prompt = f"Write a structured multi-chapter engineering report #{i} on fault-tolerant telemetry."
        body = f"## Chapter 1\n\nDetailed engineering prose for report {i} covering redundancy and failover."
        contract_json = json.dumps(
            {
                "total_units": 4,
                "unit_label": "Chapter",
                "global_invariants": ["Maintain formal tone."],
                "rules": [{"scope": "single", "index": 1, "obligation": "Cover redundancy."}],
            },
            separators=(",", ":"),
        )
        meta = {
            "spec_id": f"pt_{i:05d}_A1_en_8k",
            "bucket": "open_a2",
            "domain_id": "A1_tech_handbook",
            "language": "en",
            "length_tier": "8K",
        }
        direct_rows.append(
            {
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": body},
                ],
                "meta": meta,
            }
        )
        prefix_rows.append(
            {
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": f"<contract>\n{contract_json}\n</contract>\n\n{body}"},
                ],
                "meta": meta,
            }
        )

    audit = verify_paired_sft_rows(direct_rows, prefix_rows)
    assert audit["paired_count"] == 20
    assert audit["avg_prefix_overhead_chars"] > 100

    # Mutating one body or stripping <contract> must raise ValueError
    broken_prefix = list(prefix_rows)
    broken_prefix[0] = {
        "messages": [
            {"role": "user", "content": direct_rows[0]["messages"][0]["content"]},
            {"role": "assistant", "content": direct_rows[0]["messages"][1]["content"]},
        ],
        "meta": direct_rows[0]["meta"],
    }
    with pytest.raises(ValueError, match="Missing <contract>"):
        verify_paired_sft_rows(direct_rows, broken_prefix)

    direct_path = tmp_path / "direct_sft.jsonl"
    prefix_path = tmp_path / "contract_prefix_sft.jsonl"
    direct_path.write_text("\n".join(json.dumps(r) for r in direct_rows) + "\n", encoding="utf-8")
    prefix_path.write_text("\n".join(json.dumps(r) for r in prefix_rows) + "\n", encoding="utf-8")

    # Prepare replay file containing valid entries, a duplicate, and a benchmark leak
    replay_path = tmp_path / "replay.jsonl"
    leaked_prompt = "Design a 50-floor luxury skyscraper with a rooftop garden and gym."
    replay_items = [
        {"instruction": f"Explain short concept {k}.", "input": "", "output": f"Concept {k} is an essential building block in software engineering."}
        for k in range(1, 15)
    ] + [
        # Duplicate of k=1
        {"instruction": "Explain short concept 1.", "input": "", "output": "Duplicate entry."},
        # Benchmark leakage that must be dropped
        {"messages": [{"role": "user", "content": leaked_prompt}, {"role": "assistant", "content": "Here is the skyscraper design."}]},
    ]
    replay_path.write_text("\n".join(json.dumps(r) for r in replay_items) + "\n", encoding="utf-8")

    ref_path = tmp_path / "bench_ref.json"
    ref_path.write_text(json.dumps([{"prompt": leaked_prompt}]), encoding="utf-8")

    mix_dir = tmp_path / "sft_mix"
    manifest = build_paired_sft_mixes(
        direct_jsonl=direct_path,
        prefix_jsonl=prefix_path,
        out_dir=mix_dir,
        replay_paths=[replay_path],
        replay_count=10,
        val_ratio=0.10,
        seed=42,
        leakage_refs=[ref_path],
    )

    assert manifest["long_leak_hits"] == 0
    assert manifest["replay_stats"]["dropped_leakage"] == 1
    assert manifest["replay_stats"]["dropped_duplicate"] == 1
    assert manifest["replay_stats"]["selected_count"] == 10
    assert manifest["splits"]["train_total"] == 27  # 18 long + 9 replay
    assert manifest["splits"]["val_total"] == 3     # 2 long + 1 replay
    assert (mix_dir / "dataset_info.json").exists()
    assert (mix_dir / "mix_manifest.json").exists()

    d_train = [json.loads(l) for l in (mix_dir / "direct_train.jsonl").read_text(encoding="utf-8").splitlines()]
    p_train = [json.loads(l) for l in (mix_dir / "contract_prefix_train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(d_train) == len(p_train) == 27

    # Exact row-by-row order alignment: replay stays unprefixed in both; long rows differ ONLY by <contract> prefix
    for d_row, p_row in zip(d_train, p_train):
        assert d_row["messages"][0]["content"] == p_row["messages"][0]["content"]
        if d_row["meta"]["source"] == "general_replay":
            assert d_row["messages"][1]["content"] == p_row["messages"][1]["content"]
            assert strip_contract_prefix(p_row["messages"][1]["content"])[1] is False
        else:
            body, had_prefix = strip_contract_prefix(p_row["messages"][1]["content"])
            assert had_prefix is True
            assert body == d_row["messages"][1]["content"].strip()


def test_build_assistant_masked_example_qwen35_non_thinking_single_and_multiturn() -> None:
    """Verify exact assistant-only masking with Qwen3.5-style empty <think> stripping on earlier turns."""

    class MockQwen35Tokenizer:
        def __init__(self) -> None:
            self.vocab: dict[str, int] = {}

        def _enc(self, tokens: list[str]) -> list[int]:
            ids = []
            for tok in tokens:
                if tok not in self.vocab:
                    self.vocab[tok] = len(self.vocab) + 1
                ids.append(self.vocab[tok])
            return ids

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = True,
            add_generation_prompt: bool = False,
            enable_thinking: bool = True,
        ) -> list[int]:
            toks: list[str] = []
            last_asst_idx = max((i for i, m in enumerate(messages) if m["role"] == "assistant"), default=-1)
            for i, msg in enumerate(messages):
                toks.extend(["<|im_start|>", msg["role"], "\n"])
                if msg["role"] == "assistant" and not enable_thinking and i == last_asst_idx:
                    toks.extend(["<think>", "\n\n", "</think>", "\n\n"])
                toks.extend(msg["content"].split())
                toks.extend(["<|im_end|>", "\n"])
            if add_generation_prompt:
                toks.extend(["<|im_start|>", "assistant", "\n"])
                if not enable_thinking:
                    toks.extend(["<think>", "\n\n", "</think>", "\n\n"])
            return self._enc(toks)

    tok = MockQwen35Tokenizer()
    inv_vocab = lambda ids: [next(k for k, v in tok.vocab.items() if v == i) for i in ids]

    # Single-turn: prompt & <think>\n\n</think>\n\n must be masked (-100); assistant response + <|im_end|> supervised
    ex1 = build_assistant_masked_example(
        tok,
        [
            {"role": "user", "content": "Write contract prose"},
            {"role": "assistant", "content": "<contract> {} </contract> Final body text"},
        ],
        max_seq_length=128,
        disable_thinking=True,
    )
    supervised_1 = inv_vocab([y for y in ex1["labels"] if y != -100])
    assert supervised_1 == ["<contract>", "{}", "</contract>", "Final", "body", "text", "<|im_end|>", "\n"]
    assert "<think>" not in supervised_1
    assert ex1["truncated"] is False

    # Multi-turn where Qwen3.5 strips empty <think> from turn 1 when turn 2 is appended
    ex2 = build_assistant_masked_example(
        tok,
        [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer ok"},
            {"role": "user", "content": "Second question"},
            {"role": "assistant", "content": "Second answer done"},
        ],
        max_seq_length=128,
        disable_thinking=True,
    )
    supervised_2 = inv_vocab([y for y in ex2["labels"] if y != -100])
    assert supervised_2 == [
        "First", "answer", "ok", "<|im_end|>", "\n",
        "Second", "answer", "done", "<|im_end|>", "\n",
    ]

    # Truncation respected cleanly
    ex_trunc = build_assistant_masked_example(
        tok,
        [
            {"role": "user", "content": "Short prompt"},
            {"role": "assistant", "content": "one two three four five six seven eight"},
        ],
        max_seq_length=12,
        disable_thinking=True,
    )
    assert ex_trunc["truncated"] is True
    assert len(ex_trunc["input_ids"]) == 12
    assert len(ex_trunc["labels"]) == 12


def test_stage23_cli_scripts_and_ifeval_official_scoring_hook(tmp_path: Path) -> None:
    prep_mod = _load_script_module("prep_sft_mix", "prepare_sft_mix.py")
    p_args = prep_mod.build_parser().parse_args(
        [
            "--direct-jsonl", "d.jsonl",
            "--prefix-jsonl", "p.jsonl",
            "--out-dir", "mix",
            "--replay-path", "r1.jsonl", "r2.json",
            "--replay-count", "1000",
            "--val-ratio", "0.05",
            "--leakage-ref", "lgb.json", "sl/", "lbw.jsonl",
        ]
    )
    assert p_args.replay_count == 1000 and len(p_args.leakage_ref) == 3

    train_mod = _load_script_module("train_sft_lora", "train_sft_lora.py")
    t_args = train_mod.build_parser().parse_args(
        [
            "--model-name-or-path", "/models/Qwen3.5-9B",
            "--train-jsonl", "mix/contract_prefix_train.jsonl",
            "--val-jsonl", "mix/contract_prefix_val.jsonl",
            "--output-dir", "runs/prefix_lora",
            "--merge-output-dir", "runs/prefix_merged",
        ]
    )
    assert t_args.lora_r == 64 and t_args.lora_alpha == 128
    assert t_args.target_modules == "all-linear"
    assert t_args.max_seq_length == 36_864
    assert t_args.allow_thinking is False
    assert train_mod._is_non_text_module("model.visual.blocks.0.attn.qkv") is True
    assert train_mod._is_non_text_module("model.language_model.layers.0.linear_attn.in_proj_qkv") is False

    # Test run_ifeval.py --export-only with a synthetic official evaluation_lib directory
    ifeval_mod = _load_script_module("run_ifeval", "run_ifeval.py")
    fake_eval_dir = tmp_path / "fake_ifeval"
    fake_eval_dir.mkdir()
    (fake_eval_dir / "evaluation_lib.py").write_text(
        "\n".join(
            [
                "import json",
                "from types import SimpleNamespace",
                "def read_prompt_list(path):",
                "    return [SimpleNamespace(**json.loads(l)) for l in open(path, encoding='utf-8') if l.strip()]",
                "def read_prompt_to_response_dict(path):",
                "    return {json.loads(l)['prompt']: json.loads(l)['response'] for l in open(path, encoding='utf-8') if l.strip()}",
                "def test_instruction_following_strict(inp, p2r):",
                "    resp = p2r[inp.prompt]",
                "    ok = resp.lower().startswith('hello')",
                "    return SimpleNamespace(prompt=inp.prompt, follow_all_instructions=ok, follow_instruction_list=[ok])",
                "def test_instruction_following_loose(inp, p2r):",
                "    resp = p2r[inp.prompt]",
                "    ok = 'hello' in resp.lower()",
                "    return SimpleNamespace(prompt=inp.prompt, follow_all_instructions=ok, follow_instruction_list=[ok])",
                "def write_outputs(path, outputs):",
                "    with open(path, 'w', encoding='utf-8') as f:",
                "        for o in outputs: f.write(json.dumps({'prompt': o.prompt, 'ok': o.follow_all_instructions}) + '\\n')",
            ]
        ),
        encoding="utf-8",
    )

    in_jsonl = tmp_path / "input_data.jsonl"
    in_jsonl.write_text(
        json.dumps({"key": 1001, "prompt": "Say hello cleanly.", "instruction_id_list": ["x"], "kwargs": [{}]}) + "\n"
        + json.dumps({"key": 1002, "prompt": "Say hello again.", "instruction_id_list": ["x"], "kwargs": [{}]}) + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "ifeval_out"
    (out_dir / "generations").mkdir(parents=True)
    canonical_meta = {
        "model": "Qwen3.5-9B",
        "wire_api": "chat",
        "disable_thinking": True,
        "thinking_config": {
            "wire_api": "chat",
            "thinking": "disabled",
            "chat_template_kwargs": {"enable_thinking": False},
        },
        "generation_config": {"temperature": 0.0, "max_output_tokens": 2048},
        "endpoint_identity": {
            "base_url": "http://127.0.0.1:8000/v1",
            "model": "Qwen3.5-9B",
            "model_root": "/models/Qwen3.5-9B",
            "model_parent": None,
            "model_created": None,
            "owned_by": "vllm",
            "local_model_path": None,
            "weight_fingerprint": "sha256_fixture_qwen35_9b",
            "endpoint_canary_sha256": None,
            "weight_provenance": "verified_local_weights",
        },
        "token_summary": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    (out_dir / "generations" / "1001.json").write_text(
        json.dumps({
            "key": 1001,
            "prompt": "Say hello cleanly.",
            "response": "Hello there!",
            "raw_response": "Hello there!",
            "has_contract_prefix": False,
            "stripped_contract_prefix": False,
            "truncated": False,
            "metadata": canonical_meta,
        }),
        encoding="utf-8",
    )
    (out_dir / "generations" / "1002.json").write_text(
        json.dumps({
            "key": 1002,
            "prompt": "Say hello again.",
            "response": "<contract>\n{}\n</contract>\n\nHello again!",
            "raw_response": "<contract>\n{}\n</contract>\n\nHello again!",
            "has_contract_prefix": True,
            "stripped_contract_prefix": False,
            "truncated": False,
            "metadata": canonical_meta,
        }),
        encoding="utf-8",
    )

    # P1-5a: Without --strip-contract-prefix, prefix_emit_rate MUST STILL report 50.0% (NOT 0%) and strict score reflects unstripped output (50%)
    raw_args = ifeval_mod.build_parser().parse_args(
        [
            "--input-jsonl", str(in_jsonl),
            "--out-dir", str(out_dir),
            "--official-ifeval-dir", str(fake_eval_dir),
            "--export-only",
        ]
    )
    ifeval_mod.run(raw_args)
    raw_summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert raw_summary["scorer_backend"] == "official_instruction_following_eval"
    assert raw_summary["prefix_emit_rate"] == 50.0
    assert raw_summary["prefix_stripped_count"] == 0
    assert raw_summary["prompt_level_strict_acc"] == 50.0

    # P1-5b: Re-running --export-only WITH --strip-contract-prefix recomputes from raw_response and updates official score to 100%
    strip_args = ifeval_mod.build_parser().parse_args(
        [
            "--input-jsonl", str(in_jsonl),
            "--out-dir", str(out_dir),
            "--strip-contract-prefix",
            "--official-ifeval-dir", str(fake_eval_dir),
            "--export-only",
        ]
    )
    ifeval_mod.run(strip_args)
    strip_summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert strip_summary["prefix_emit_rate"] == 50.0
    assert strip_summary["prefix_stripped_count"] == 1
    assert strip_summary["prompt_level_strict_acc"] == 100.0

    # P2-6: Partial run with missing key must NOT crash official scoring under --continue-on-error
    (out_dir / "generations" / "1002.json").unlink()
    ifeval_mod.run(strip_args)
    inc_summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert inc_summary["scorer_backend"] == "skipped_incomplete"
    assert inc_summary["missing"] == 1
    assert not (out_dir / "eval_results_strict.jsonl").exists()

    # With --score-completed-only, partial run scores cleanly on the completed subset
    partial_args = ifeval_mod.build_parser().parse_args(
        [
            "--input-jsonl", str(in_jsonl),
            "--out-dir", str(out_dir),
            "--strip-contract-prefix",
            "--score-completed-only",
            "--official-ifeval-dir", str(fake_eval_dir),
            "--export-only",
        ]
    )
    ifeval_mod.run(partial_args)
    partial_summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert partial_summary["scorer_backend"] == "official_instruction_following_eval_partial"
    assert partial_summary["prompt_level_strict_acc"] == 100.0


def test_review_p1_and_p2_regression_suite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect

    train_mod = _load_script_module("train_sft_lora_reg", "train_sft_lora.py")
    ifeval_mod = _load_script_module("run_ifeval_reg", "run_ifeval.py")

    # P1-1: Transformers 5.26.0 TrainingArguments (no warmup_ratio kwarg) builds cleanly with exact integer warmup_steps
    def _fake_tf5_ta_init(
        self,
        output_dir,
        num_train_epochs=3.0,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=1,
        learning_rate=5e-5,
        weight_decay=0.0,
        warmup_steps=0,
        lr_scheduler_type="linear",
        max_grad_norm=1.0,
        bf16=False,
        tf32=None,
        gradient_checkpointing=False,
        gradient_checkpointing_kwargs=None,
        logging_steps=500,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=None,
        eval_strategy="no",
        eval_steps=None,
        seed=42,
        data_seed=None,
        report_to=None,
        remove_unused_columns=True,
        ddp_find_unused_parameters=None,
        dataloader_num_workers=0,
        deepspeed=None,
    ):
        pass

    ta_params = inspect.signature(_fake_tf5_ta_init).parameters
    assert "warmup_ratio" not in ta_params
    t_args = train_mod.build_parser().parse_args(
        ["--model-name-or-path", "/m", "--train-jsonl", "t.jsonl", "--output-dir", str(tmp_path)]
    )
    ta_kwargs, total_steps, warmup_steps = train_mod.build_training_arguments_kwargs(
        t_args,
        ta_params=ta_params,
        out_dir=tmp_path,
        num_train_examples=1600,
        has_val=False,
        world_size=4,
        cuda_available=False,
    )
    assert "warmup_ratio" not in ta_kwargs
    assert ta_kwargs["warmup_steps"] == 0.05
    assert warmup_steps == 10
    assert total_steps == 200
    assert "tf32" not in ta_kwargs
    assert "eval_steps" not in ta_kwargs
    # Verify every kwarg is accepted by Transformers 5.26.0 signature
    for k in ta_kwargs:
        assert k in ta_params

    # P1-2 & P2-2: Multi-turn turn-2 user leakage (including short <8-word IFEval prompt) is caught; missing leakage ref raises
    ifeval_ref = tmp_path / "ifeval_ref.jsonl"
    ifeval_ref.write_text(
        json.dumps({"key": 1, "prompt": "Write a haiku without using the letter e."}) + "\n"
        + json.dumps({"key": 2, "prompt": "List five capitals in uppercase only."}) + "\n",
        encoding="utf-8",
    )
    d_path = tmp_path / "d.jsonl"
    p_path = tmp_path / "p.jsonl"
    d_rec = {
        "messages": [
            {"role": "user", "content": "Write a 4-chapter technical manual on distributed queues."},
            {"role": "assistant", "content": "## Chapter 1\n\nBody prose for distributed queue systems."},
        ],
        "meta": {"spec_id": "s1", "bucket": "open_a2", "language": "en", "length_tier": "4K"},
    }
    p_rec = {
        "messages": [
            {"role": "user", "content": "Write a 4-chapter technical manual on distributed queues."},
            {"role": "assistant", "content": "<contract>\n{\"total_units\":4}\n</contract>\n\n## Chapter 1\n\nBody prose for distributed queue systems."},
        ],
        "meta": {"spec_id": "s1", "bucket": "open_a2", "language": "en", "length_tier": "4K"},
    }
    d_path.write_text(json.dumps(d_rec) + "\n", encoding="utf-8")
    p_path.write_text(json.dumps(p_rec) + "\n", encoding="utf-8")

    # P2-2: non-existent leakage path MUST raise FileNotFoundError
    with pytest.raises(FileNotFoundError):
        build_paired_sft_mixes(
            direct_jsonl=d_path,
            prefix_jsonl=p_path,
            out_dir=tmp_path / "mix_missing",
            leakage_refs=[tmp_path / "does_not_exist.jsonl"],
        )

    # P1-2: Turn-2 user message leaking short IFEval prompt MUST be dropped
    replay_mt = tmp_path / "replay_mt.jsonl"
    replay_mt.write_text(
        json.dumps({
            "messages": [
                {"role": "user", "content": "Hello, let us start a quick writing session."},
                {"role": "assistant", "content": "Sure, I am ready to help you write today."},
                {"role": "user", "content": "List five capitals in uppercase only."},
                {"role": "assistant", "content": "PARIS, TOKYO, CAIRO, LIMA, OTTAWA."},
            ]
        }) + "\n"
        + json.dumps({
            "messages": [
                {"role": "user", "content": "Explain binary search trees concisely."},
                {"role": "assistant", "content": "A binary search tree keeps left descendants smaller and right descendants larger."},
            ]
        }) + "\n",
        encoding="utf-8",
    )
    mix_res = build_paired_sft_mixes(
        direct_jsonl=d_path,
        prefix_jsonl=p_path,
        out_dir=tmp_path / "mix_ok",
        replay_paths=[replay_mt],
        val_ratio=0.0,
        leakage_refs=[ifeval_ref],
    )
    assert mix_res["replay_stats"]["dropped_leakage"] == 1
    assert mix_res["replay_stats"]["selected_count"] == 1

    # P2-3: Both sides missing spec_id MUST fail strict pairing verification
    no_sid_d = {"messages": d_rec["messages"], "meta": {}}
    no_sid_p = {"messages": p_rec["messages"], "meta": {}}
    with pytest.raises(ValueError, match="spec_id"):
        verify_paired_sft_rows([no_sid_d], [no_sid_p])

    # P2-4 & Round2-P2-6 & Round3-P2-4: Valid OpenAI pure-text multipart concatenated verbatim (no synthetic '\n'); None/image_url/dict rejected
    valid_mp = normalize_chat_record({
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Part one. "}, {"type": "text", "text": "Part two."}]},
            {"role": "assistant", "content": [{"type": "text", "text": "Valid multipart assistant reply."}]},
        ]
    })
    assert valid_mp is not None and valid_mp[0]["content"] == "Part one. Part two."
    assert normalize_chat_record({"messages": [{"role": "user", "content": None}, {"role": "assistant", "content": "valid reply text"}]}) is None
    assert normalize_chat_record({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}, {"role": "assistant", "content": "valid reply text"}]}) is None
    assert normalize_chat_record({"conversations": [{"from": "human", "value": "hi"}, {"from": "gpt", "value": None}]}) is None
    assert normalize_chat_record({"instruction": "Summarize", "input": {"nested": 1}, "output": "Summary output text"}) is None

    # P1-3: Multi-turn masking MUST NEVER assign loss to user tokens even when user text == assistant text!
    class MockEchoQwen35Tokenizer:
        def __init__(self) -> None:
            self.vocab: dict[str, int] = {}

        def _enc(self, tokens: list[str]) -> list[int]:
            ids = []
            for tok in tokens:
                if tok not in self.vocab:
                    self.vocab[tok] = len(self.vocab) + 1
                ids.append(self.vocab[tok])
            return ids

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = True,
            add_generation_prompt: bool = False,
            enable_thinking: bool = True,
        ) -> list[int]:
            toks: list[str] = []
            last_asst_idx = max((i for i, m in enumerate(messages) if m["role"] == "assistant"), default=-1)
            for i, msg in enumerate(messages):
                toks.extend(["<|im_start|>", msg["role"], "\n"])
                if msg["role"] == "assistant" and not enable_thinking and i == last_asst_idx:
                    toks.extend(["<think>", "\n\n", "</think>", "\n\n"])
                toks.extend(msg["content"].split())
                toks.extend(["<|im_end|>", "\n"])
            return self._enc(toks)

    echo_tok = MockEchoQwen35Tokenizer()
    inv = lambda ids: [next(k for k, v in echo_tok.vocab.items() if v == i) for i in ids]
    echo_msgs = [
        {"role": "user", "content": "repeat exact reply"},
        {"role": "assistant", "content": "repeat exact reply"},
        {"role": "user", "content": "second identical turn"},
        {"role": "assistant", "content": "second identical turn"},
    ]
    ex_echo = build_assistant_masked_example(echo_tok, echo_msgs, max_seq_length=256, disable_thinking=True)
    # Verify exact positions: turn 0 user tokens are ALL -100, turn 1 assistant is supervised, turn 2 user is ALL -100, turn 3 assistant is supervised!
    full_toks = inv(ex_echo["input_ids"])
    labeled_toks = [t if y != -100 else None for t, y in zip(full_toks, ex_echo["labels"])]
    assert labeled_toks.count("repeat") == 1
    assert labeled_toks.count("second") == 1
    # Check user turns at the start of turn 0 and turn 2 have -100
    first_repeat_pos = full_toks.index("repeat")
    assert ex_echo["labels"][first_repeat_pos] == -100
    second_repeat_pos = full_toks.index("repeat", first_repeat_pos + 1)
    assert ex_echo["labels"][second_repeat_pos] != -100
    first_second_pos = full_toks.index("second")
    assert ex_echo["labels"][first_second_pos] == -100
    second_second_pos = full_toks.index("second", first_second_pos + 1)
    assert ex_echo["labels"][second_second_pos] != -100
    assert [t for t in labeled_toks if t is not None] == [
        "repeat", "exact", "reply", "<|im_end|>", "\n",
        "second", "identical", "turn", "<|im_end|>", "\n",
    ]

    # P1-4: Joint token-length filtering in prepare_sft_mix AND paired guard in train_sft_lora
    d2_path = tmp_path / "d2.jsonl"
    p2_path = tmp_path / "p2.jsonl"
    short_d = {
        "messages": [
            {"role": "user", "content": "short prompt one"},
            {"role": "assistant", "content": "short body one"},
        ],
        "meta": {"spec_id": "pair_short", "bucket": "open_a2", "language": "en", "length_tier": "4K"},
    }
    short_p = {
        "messages": [
            {"role": "user", "content": "short prompt one"},
            {"role": "assistant", "content": "<contract> {} </contract> short body one"},
        ],
        "meta": {"spec_id": "pair_short", "bucket": "open_a2", "language": "en", "length_tier": "4K"},
    }
    long_d = {
        "messages": [
            {"role": "user", "content": "long prompt two"},
            {"role": "assistant", "content": "w1 w2 w3 w4 w5 w6 w7 w8"},
        ],
        "meta": {"spec_id": "pair_long", "bucket": "open_a2", "language": "en", "length_tier": "32K"},
    }
    long_p = {
        "messages": [
            {"role": "user", "content": "long prompt two"},
            {"role": "assistant", "content": "<contract> c1 c2 c3 c4 c5 c6 c7 c8 </contract> w1 w2 w3 w4 w5 w6 w7 w8"},
        ],
        "meta": {"spec_id": "pair_long", "bucket": "open_a2", "language": "en", "length_tier": "32K"},
    }
    d2_path.write_text(json.dumps(short_d) + "\n" + json.dumps(long_d) + "\n", encoding="utf-8")
    p2_path.write_text(json.dumps(short_p) + "\n" + json.dumps(long_p) + "\n", encoding="utf-8")
    # Limit=30: long_d fits (~25 tok), long_p exceeds (~35 tok) -> BOTH arms must drop pair_long jointly!
    mix_tok = build_paired_sft_mixes(
        direct_jsonl=d2_path,
        prefix_jsonl=p2_path,
        out_dir=tmp_path / "mix_tok",
        val_ratio=0.0,
        tokenizer=echo_tok,
        max_seq_length=30,
    )
    assert mix_tok["token_filter"]["dropped_overlong_long_pairs"] == 1
    assert mix_tok["splits"]["train_total"] == 1

    # In train_sft_lora._tokenize_split: independent truncation raises; unpaired drop raises; paired drop succeeds symmetrically!
    with pytest.raises(RuntimeError, match="Independent truncation breaks"):
        train_mod._tokenize_split(p2_path, echo_tok, max_seq_length=30, drop_overlong=False, disable_thinking=True)
    with pytest.raises(RuntimeError, match="without --paired-jsonl"):
        train_mod._tokenize_split(p2_path, echo_tok, max_seq_length=30, drop_overlong=True, disable_thinking=True)
    d_exs, d_st = train_mod._tokenize_split(
        d2_path, echo_tok, max_seq_length=30, drop_overlong=True, disable_thinking=True, paired_jsonl=p2_path
    )
    p_exs, p_st = train_mod._tokenize_split(
        p2_path, echo_tok, max_seq_length=30, drop_overlong=True, disable_thinking=True, paired_jsonl=d2_path
    )
    assert len(d_exs) == len(p_exs) == 1
    assert d_st["dropped_overlong_by_pair"] == 1 and p_st["dropped_overlong"] == 1

    # P2-5: make_ifeval_client explicitly disables Qwen thinking by default
    monkeypatch.setenv("TESTIF_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("TESTIF_API_KEY", "local")
    monkeypatch.setenv("TESTIF_MODEL", "Qwen3.5-9B")
    monkeypatch.delenv("TESTIF_THINKING", raising=False)
    monkeypatch.delenv("TESTIF_CHAT_TEMPLATE_KWARGS", raising=False)
    if_client = ifeval_mod.make_ifeval_client("TESTIF", allow_thinking=False)
    assert if_client.thinking == "disabled"
    assert if_client.chat_template_kwargs == {"enable_thinking": False}

    # P2-7: torchrun multi-rank --merge-only skips non-rank0 cleanly
    called = {"merge": 0}
    monkeypatch.setattr(train_mod, "merge_lora_adapter", lambda **kw: called.__setitem__("merge", called["merge"] + 1) or {})
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setattr(
        "sys.argv",
        ["train_sft_lora.py", "--model-name-or-path", "/m", "--output-dir", str(tmp_path), "--merge-only", "--merge-output-dir", str(tmp_path / "merged")],
    )
    train_mod.main()
    assert called["merge"] == 0

    # P2-8: ZeRO-3 DeepSpeed config without stage3_gather_16bit_weights_on_model_save=true is rejected upfront
    bad_ds = tmp_path / "ds_z3_bad.json"
    bad_ds.write_text(json.dumps({"zero_optimization": {"stage": 3}}), encoding="utf-8")
    with pytest.raises(ValueError, match="stage3_gather_16bit_weights_on_model_save"):
        train_mod._validate_deepspeed_config(str(bad_ds))
    good_ds = tmp_path / "ds_z3_good.json"
    good_ds.write_text(
        json.dumps({"zero_optimization": {"stage": 3, "stage3_gather_16bit_weights_on_model_save": True}}),
        encoding="utf-8",
    )
    train_mod._validate_deepspeed_config(str(good_ds))

    # P2-1 & P2-8 source invariants: set_seed runs before get_peft_model, and trainer.save_model runs across all ranks
    train_src = (Path(__file__).resolve().parents[1] / "posttrain" / "train_lora.py").read_text(encoding="utf-8")
    assert train_src.index("set_seed(args.seed)") < train_src.index("get_peft_model(model, lora_cfg)")
    assert "trainer.save_model(str(adapter_dir))" in train_src


def test_review_round2_all_3_p1_and_10_p2_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect
    import re

    from posttrain.sft_data import (
        check_messages_leakage,
        load_strict_leakage_index,
    )

    train_mod = _load_script_module("train_sft_lora_r2", "train_sft_lora.py")
    ifeval_mod = _load_script_module("run_ifeval_r2", "run_ifeval.py")

    # Char-pair BPE-like tokenizer that splits words into 2-char prefixes (exposing shared 'CF' prefix bugs!)
    class MockBPEQwen35Tokenizer:
        def __init__(self) -> None:
            self.vocab: dict[str, int] = {}

        def _enc(self, tokens: list[str]) -> list[int]:
            ids = []
            for tok in tokens:
                if tok not in self.vocab:
                    self.vocab[tok] = len(self.vocab) + 1
                ids.append(self.vocab[tok])
            return ids

        def _bpe_words(self, text: str) -> list[str]:
            out: list[str] = []
            for w in re.findall(r"<[^>]+>|\S+", text):
                if w.startswith("<") and w.endswith(">"):
                    out.append(w)
                elif len(w) > 2:
                    out.append(w[:2])
                    out.append(w[2:])
                else:
                    out.append(w)
            return out

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = True,
            add_generation_prompt: bool = False,
            enable_thinking: bool = True,
        ) -> list[int]:
            toks: list[str] = []
            last_asst_idx = max((i for i, m in enumerate(messages) if m["role"] == "assistant"), default=-1)
            for i, msg in enumerate(messages):
                toks.extend(["<|im_start|>", msg["role"], "\n"])
                content = msg["content"]
                if msg["role"] == "assistant" and not enable_thinking:
                    if i == last_asst_idx and not content.lstrip().startswith("<think>"):
                        toks.extend(["<think>", "\n\n", "</think>", "\n\n"])
                    elif i < last_asst_idx:
                        content = re.sub(r"^\s*<think>[\s\S]*?</think>\s*", "", content)
                toks.extend(self._bpe_words(content))
                toks.extend(["<|im_end|>", "\n"])
            return self._enc(toks)

    bpe_tok = MockBPEQwen35Tokenizer()
    inv = lambda ids: [next(k for k, v in bpe_tok.vocab.items() if v == i) for i in ids]

    # Round2 P1-1: Misordered paired JSONL MUST raise ValueError in _tokenize_split
    a1 = {"messages": [{"role": "user", "content": "Prompt A"}, {"role": "assistant", "content": "Reply A body"}], "meta": {"spec_id": "id_A"}}
    a2 = {"messages": [{"role": "user", "content": "Prompt B"}, {"role": "assistant", "content": "Reply B body"}], "meta": {"spec_id": "id_B"}}
    f_direct = tmp_path / "ord_direct.jsonl"
    f_swapped = tmp_path / "ord_swapped.jsonl"
    f_direct.write_text(json.dumps(a1) + "\n" + json.dumps(a2) + "\n", encoding="utf-8")
    f_swapped.write_text(json.dumps(a2) + "\n" + json.dumps(a1) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="alignment mismatch"):
        train_mod._tokenize_split(
            f_direct, bpe_tok, max_seq_length=256, drop_overlong=True, disable_thinking=True, paired_jsonl=f_swapped
        )

    # Round2 P1-2 & P2-8 & P2-9: IFEval model mixing guard, unclosed <contract detection, and 0-record guard
    in_if = tmp_path / "if_in.jsonl"
    in_if.write_text(
        json.dumps({"key": 1, "prompt": "Say hi.", "instruction_id_list": ["x"], "kwargs": [{}]}) + "\n"
        + json.dumps({"key": 2, "prompt": "Say bye.", "instruction_id_list": ["x"], "kwargs": [{}]}) + "\n",
        encoding="utf-8",
    )
    mixed_dir = tmp_path / "if_mixed"
    (mixed_dir / "generations").mkdir(parents=True)
    (mixed_dir / "generations" / "1.json").write_text(
        json.dumps({"key": 1, "prompt": "Say hi.", "response": "Hi!", "raw_response": "Hi!", "metadata": {"model": "Base-9B", "disable_thinking": True}}),
        encoding="utf-8",
    )
    (mixed_dir / "generations" / "2.json").write_text(
        json.dumps({"key": 2, "prompt": "Say bye.", "response": "Bye!", "raw_response": "Bye!", "metadata": {"model": "Direct-SFT-9B", "disable_thinking": True}}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Mixed models detected"):
        ifeval_mod.run(
            ifeval_mod.build_parser().parse_args(["--input-jsonl", str(in_if), "--out-dir", str(mixed_dir), "--export-only"])
        )

    # Resuming a Base-9B directory with Direct-SFT-9B must ALSO raise before generating
    (mixed_dir / "generations" / "2.json").unlink()
    monkeypatch.setenv("IFMIX_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("IFMIX_API_KEY", "local")
    monkeypatch.setenv("IFMIX_MODEL", "Direct-SFT-9B")
    with pytest.raises(RuntimeError, match="Cannot resume"):
        ifeval_mod.run(
            ifeval_mod.build_parser().parse_args(["--input-jsonl", str(in_if), "--out-dir", str(mixed_dir), "--env-prefix", "IFMIX"])
        )

    # P2-8: Unclosed truncated <contract prefix MUST be counted as emitted!
    unclosed_rec = {"response": "<contract>\n{\"total_units\": 5", "raw_response": "<contract>\n{\"total_units\": 5"}
    exp_txt, has_any, has_unclosed, was_stripped = ifeval_mod._resolve_exported_response(unclosed_rec, strip_prefix=True)
    assert has_any is True and has_unclosed is True and was_stripped is False

    # P2-9: 0 completed records with --score-completed-only MUST return skipped_empty without crashing
    empty_dir = tmp_path / "if_empty"
    ifeval_mod.run(
        ifeval_mod.build_parser().parse_args(
            ["--input-jsonl", str(in_if), "--out-dir", str(empty_dir), "--export-only", "--score-completed-only"]
        )
    )
    empty_sum = json.loads((empty_dir / "summary.json").read_text(encoding="utf-8"))
    assert empty_sum["scorer_backend"] == "skipped_empty" and empty_sum["completed"] == 0

    # P2-10: Responses API wire_api sets reasoning_effort='none' when allow_thinking=False
    monkeypatch.setenv("IFRESP_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("IFRESP_API_KEY", "local")
    monkeypatch.setenv("IFRESP_MODEL", "Qwen3.5-9B")
    monkeypatch.setenv("IFRESP_WIRE_API", "responses")
    resp_client = ifeval_mod.make_ifeval_client("IFRESP", allow_thinking=False)
    assert resp_client.wire_api == "responses" and resp_client.reasoning_effort == "none"

    # Round2 P1-3 & P2-1: TrainingArguments instantiated BEFORE _load_model_bf16 inside run_train, and ZeRO-3 teardown + clean subprocess merge exist
    train_src = (Path(__file__).resolve().parents[1] / "posttrain" / "train_lora.py").read_text(encoding="utf-8")
    run_train_src = train_src.split("def run_train(", 1)[1]
    assert run_train_src.index("training_args = TrainingArguments(**ta_kwargs)") < run_train_src.index("model = _load_model_bf16(")
    assert "_unset_hf_deepspeed_config()" in train_src
    assert "_merge_in_clean_subprocess(" in train_src

    # Round2 P2-2: One valid benchmark MUST NOT hide another empty benchmark!
    valid_ref = tmp_path / "valid_ref.jsonl"
    empty_ref = tmp_path / "empty_ref.jsonl"
    valid_ref.write_text(json.dumps({"prompt": "Valid long benchmark reference prompt here."}) + "\n", encoding="utf-8")
    empty_ref.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Loaded 0 reference prompts"):
        load_strict_leakage_index([valid_ref, empty_ref])

    # Round2 P2-3: Short Chinese reference prompt (6-11 CJK chars) embedded inside user message MUST be caught!
    short_zh_ref = tmp_path / "short_zh.jsonl"
    short_zh_ref.write_text(json.dumps({"prompt": "写一篇春天的散文"}) + "\n", encoding="utf-8")
    zh_idx = load_strict_leakage_index([short_zh_ref])
    ok_zh, reason_zh = check_messages_leakage(
        [{"role": "user", "content": "你好，请帮我写一篇春天的散文，字数不限。"}, {"role": "assistant", "content": "好的。"}],
        zh_idx,
    )
    assert ok_zh is False and "short" in reason_zh

    # Round2 P2-4: Replies starting with 'CF' (or sentinel prefix chars) MUST NOT lose their first token!
    ex_cf = build_assistant_masked_example(
        bpe_tok,
        [
            {"role": "user", "content": "What framework?"},
            {"role": "assistant", "content": "CFv2 uses sparse contracts"},
        ],
        max_seq_length=128,
        disable_thinking=True,
    )
    sup_cf = inv([y for y in ex_cf["labels"] if y != -100])
    assert sup_cf[:2] == ["CF", "v2"]

    # Round2 P2-5: Explicit <think>...</think> reasoning trace inside replay MUST be masked (-100) in non-thinking mode!
    ex_think = build_assistant_masked_example(
        bpe_tok,
        [
            {"role": "user", "content": "Solve 2 + 2"},
            {"role": "assistant", "content": "<think>\nsecret reasoning trace\n</think>\n\nFinal answer is 4"},
        ],
        max_seq_length=128,
        disable_thinking=True,
    )
    sup_think = inv([y for y in ex_think["labels"] if y != -100])
    assert "<think>" not in sup_think and "</think>" not in sup_think
    assert "se" not in sup_think and "cret" not in sup_think
    assert sup_think == ["Fi", "nal", "an", "swer", "is", "4", "<|im_end|>", "\n"]

    # Round2 P2-7: Transformers 4.x signature preserves exact float warmup_ratio=0.05 without rounding
    def _fake_tf4_ta_init(self, output_dir, warmup_ratio=0.0, evaluation_strategy="no", **kw):
        pass

    ta4_params = inspect.signature(_fake_tf4_ta_init).parameters
    t_args = train_mod.build_parser().parse_args(
        ["--model-name-or-path", "/m", "--train-jsonl", "t.jsonl", "--output-dir", str(tmp_path)]
    )
    ta4_kwargs, _, _ = train_mod.build_training_arguments_kwargs(
        t_args,
        ta_params=ta4_params,
        out_dir=tmp_path,
        num_train_examples=33,
        has_val=False,
        world_size=1,
        cuda_available=False,
    )
    assert ta4_kwargs["warmup_ratio"] == 0.05
    assert "warmup_steps" not in ta4_kwargs


def test_review_round3_all_3_p1_and_5_p2_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import re

    train_mod = _load_script_module("train_sft_lora_r3", "train_sft_lora.py")
    ifeval_mod = _load_script_module("run_ifeval_r3", "run_ifeval.py")

    # Exact simulation of official Qwen/Qwen3.5-9B chat_template.jinja assistant rendering logic:
    # - Uses message.reasoning_content when it is a string
    # - Otherwise splits on '</think>' and '<think>' (swallowing prefix text like <contract> if reasoning_content is absent!)
    # - Emits '<think>\n{reasoning_content}\n</think>\n\n{content}' when loop.index0 > last_query_index, else '{content}'
    class RealSpecQwen35Tokenizer:
        def __init__(self) -> None:
            self.vocab: dict[str, int] = {}

        def _enc(self, tokens: list[str]) -> list[int]:
            ids: list[int] = []
            for tok in tokens:
                if tok not in self.vocab:
                    self.vocab[tok] = len(self.vocab) + 1
                ids.append(self.vocab[tok])
            return ids

        def _tok_text(self, text: str) -> list[str]:
            return re.findall(r"<[^>]+>|\n\n|\n|[^\s<]+", text)

        def render_text(
            self,
            messages: list[dict[str, Any]],
            *,
            add_generation_prompt: bool = False,
            enable_thinking: bool = True,
        ) -> str:
            last_query_index = len(messages) - 1
            for i in range(len(messages) - 1, -1, -1):
                if messages[i]["role"] == "user":
                    last_query_index = i
                    break
            parts: list[str] = []
            for idx, message in enumerate(messages):
                role = message["role"]
                content = str(message.get("content", "")).strip()
                if role == "system":
                    parts.append(f"<|im_start|>system\n{content}<|im_end|>\n")
                elif role == "user":
                    parts.append(f"<|im_start|>user\n{content}<|im_end|>\n")
                elif role == "assistant":
                    rc = message.get("reasoning_content")
                    if isinstance(rc, str):
                        reasoning_content = rc
                    else:
                        reasoning_content = ""
                        if "</think>" in content:
                            reasoning_content = (
                                content.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
                            )
                            content = content.split("</think>")[-1].lstrip("\n")
                    reasoning_content = reasoning_content.strip()
                    if idx > last_query_index:
                        parts.append(
                            f"<|im_start|>assistant\n<think>\n{reasoning_content}\n</think>\n\n{content}<|im_end|>\n"
                        )
                    else:
                        parts.append(f"<|im_start|>assistant\n{content}<|im_end|>\n")
            if add_generation_prompt:
                parts.append("<|im_start|>assistant\n")
                parts.append("<think>\n\n</think>\n\n" if not enable_thinking else "<think>\n")
            return "".join(parts)

        def apply_chat_template(
            self,
            messages: list[dict[str, Any]],
            *,
            tokenize: bool = True,
            add_generation_prompt: bool = False,
            enable_thinking: bool = True,
        ) -> list[int]:
            rendered = self.render_text(
                messages,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
            )
            return self._enc(self._tok_text(rendered))

    qwen_tok = RealSpecQwen35Tokenizer()
    inv = lambda ids: [next(k for k, v in qwen_tok.vocab.items() if v == i) for i in ids]

    # Round3 P1-1A: Contract-Prefix mentioning literal '</think>' in body MUST NOT swallow <contract> or put reasoning into loss!
    ex_contract_close = build_assistant_masked_example(
        qwen_tok,
        [
            {"role": "user", "content": "Write guide on Qwen tags."},
            {
                "role": "assistant",
                "content": "<contract>\n{\"total_units\": 2}\n</contract>\n\nQwen closes reasoning with </think> tags.\nDone.",
            },
        ],
        max_seq_length=256,
        disable_thinking=True,
    )
    all_toks_a = inv(ex_contract_close["input_ids"])
    sup_toks_a = inv([y for y in ex_contract_close["labels"] if y != -100])
    assert "<contract>" in all_toks_a and "</contract>" in all_toks_a
    assert sup_toks_a[0] == "<contract>"
    assert "</contract>" in sup_toks_a
    assert sup_toks_a[-2:] == ["<|im_end|>", "\n"]
    # The template-injected empty <think>\n\n</think>\n\n header must stay masked (-100)
    think_header_pos = all_toks_a.index("<think>")
    assert ex_contract_close["labels"][think_header_pos] == -100
    assert ex_contract_close["labels"][all_toks_a.index("</think>")] == -100

    # Round3 P1-1B: Contract-Prefix with embedded '<think>demo</think>' in body MUST NOT delete <contract> via split('<think>')[-1]!
    ex_contract_embed = build_assistant_masked_example(
        qwen_tok,
        [
            {"role": "user", "content": "Show an example."},
            {
                "role": "assistant",
                "content": "<contract>\n{\"u\": 1}\n</contract>\n\nExample: <think>demo</think>\nFinished.",
            },
        ],
        max_seq_length=256,
        disable_thinking=True,
    )
    sup_toks_b = inv([y for y in ex_contract_embed["labels"] if y != -100])
    assert sup_toks_b[0] == "<contract>"
    assert "</contract>" in sup_toks_b
    assert "Finished." in sup_toks_b

    # Round3 P1-1C: Replay with leading <think>...</think> in non-thinking mode strips reasoning from BOTH input_ids and labels!
    ex_replay_think = build_assistant_masked_example(
        qwen_tok,
        [
            {"role": "user", "content": "Compute 6 * 7."},
            {"role": "assistant", "content": "<think>\nsecret_chain_of_thought\n</think>\n\n42"},
        ],
        max_seq_length=256,
        disable_thinking=True,
    )
    all_toks_c = inv(ex_replay_think["input_ids"])
    sup_toks_c = inv([y for y in ex_replay_think["labels"] if y != -100])
    assert "secret_chain_of_thought" not in all_toks_c
    assert "secret_chain_of_thought" not in sup_toks_c
    assert sup_toks_c == ["42", "<|im_end|>", "\n"]

    # Round3 P1-1D: Multi-turn with turn-1 <think> and turn-3 <contract> + </think> preserves contract and masks all user/think headers
    ex_mt = build_assistant_masked_example(
        qwen_tok,
        [
            {"role": "user", "content": "Turn one user"},
            {"role": "assistant", "content": "<think>hidden_r1</think>\nAnswer_one"},
            {"role": "user", "content": "Turn two user"},
            {"role": "assistant", "content": "<contract>plan</contract>\nMentions </think> safely\nAnswer_two"},
        ],
        max_seq_length=256,
        disable_thinking=True,
    )
    all_toks_d = inv(ex_mt["input_ids"])
    sup_toks_d = inv([y for y in ex_mt["labels"] if y != -100])
    assert "hidden_r1" not in all_toks_d
    assert "Turn" not in sup_toks_d
    assert "Answer_one" in sup_toks_d
    assert "<contract>" in sup_toks_d and "Answer_two" in sup_toks_d

    # Round3 P1-1E: Explicit reasoning_content dict field passed to disable_thinking=True is never leaked into input_ids/labels
    ex_rc = build_assistant_masked_example(
        qwen_tok,
        [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!", "reasoning_content": "private_thought"},  # type: ignore[dict-item]
        ],
        max_seq_length=256,
        disable_thinking=True,
    )
    assert "private_thought" not in inv(ex_rc["input_ids"])
    assert inv([y for y in ex_rc["labels"] if y != -100]) == ["Hello!", "<|im_end|>", "\n"]

    # Round3 P1-2: Correctly paired Direct vs Prefix where Direct has 0 supervised tokens (<think>only</think>)
    # while Prefix has >0 supervised tokens (<contract>...</contract>\n<think>only</think>) MUST drop BOTH symmetrically!
    pair_d_file = tmp_path / "sym_direct.jsonl"
    pair_p_file = tmp_path / "sym_prefix.jsonl"
    good_d = {
        "messages": [{"role": "user", "content": "Write brief summary"}, {"role": "assistant", "content": "Normal body text."}],
        "meta": {"spec_id": "sp_good", "source": "contractflow_self_bootstrap", "variant": "direct"},
    }
    good_p = {
        "messages": [{"role": "user", "content": "Write brief summary"}, {"role": "assistant", "content": "<contract>{\"u\":1}</contract>\n\nNormal body text."}],
        "meta": {"spec_id": "sp_good", "source": "contractflow_self_bootstrap", "variant": "contract_prefix"},
    }
    think_only_d = {
        "messages": [{"role": "user", "content": "Solve riddle"}, {"role": "assistant", "content": "<think>only reasoning no answer</think>"}],
        "meta": {"spec_id": "sp_think", "source": "contractflow_self_bootstrap", "variant": "direct"},
    }
    think_only_p = {
        "messages": [{"role": "user", "content": "Solve riddle"}, {"role": "assistant", "content": "<contract>{\"u\":1}</contract>\n\n<think>only reasoning no answer</think>"}],
        "meta": {"spec_id": "sp_think", "source": "contractflow_self_bootstrap", "variant": "contract_prefix"},
    }
    pair_d_file.write_text(json.dumps(good_d) + "\n" + json.dumps(think_only_d) + "\n", encoding="utf-8")
    pair_p_file.write_text(json.dumps(good_p) + "\n" + json.dumps(think_only_p) + "\n", encoding="utf-8")
    d_sym_exs, d_sym_st = train_mod._tokenize_split(
        pair_d_file, qwen_tok, max_seq_length=256, drop_overlong=True, disable_thinking=True, paired_jsonl=pair_p_file
    )
    p_sym_exs, p_sym_st = train_mod._tokenize_split(
        pair_p_file, qwen_tok, max_seq_length=256, drop_overlong=True, disable_thinking=True, paired_jsonl=pair_d_file
    )
    assert len(d_sym_exs) == len(p_sym_exs) == 1
    assert d_sym_st["dropped_unsupervised"] == 1
    assert p_sym_st["dropped_unsupervised"] == 1

    # Round3 P2-1: Pairing Direct with ITSELF (same path OR copied file at another path) MUST fail validation!
    with pytest.raises(ValueError, match="cannot be the same file"):
        train_mod._tokenize_split(
            pair_d_file, qwen_tok, max_seq_length=256, drop_overlong=True, disable_thinking=True, paired_jsonl=pair_d_file
        )
    pair_d_copy = tmp_path / "sym_direct_copy.jsonl"
    # Even if variant is stripped, Direct vs Direct lacks opposite <contract> prefix and MUST raise!
    good_d_no_var = {"messages": good_d["messages"], "meta": {"spec_id": "sp_good"}}
    pair_d_copy.write_text(json.dumps(good_d_no_var) + "\n", encoding="utf-8")
    pair_d_only = tmp_path / "sym_direct_only.jsonl"
    pair_d_only.write_text(json.dumps(good_d_no_var) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid arm pairing"):
        train_mod._tokenize_split(
            pair_d_only, qwen_tok, max_seq_length=256, drop_overlong=True, disable_thinking=True, paired_jsonl=pair_d_copy
        )

    # Round3 P1-3 & P2-2: IFEval actual wire thinking_config validation under --allow-thinking + legacy export immutability
    in_if3 = tmp_path / "if3.jsonl"
    in_if3.write_text(
        json.dumps({"key": 1, "prompt": "Say hello.", "instruction_id_list": ["x"], "kwargs": [{}]}) + "\n"
        + json.dumps({"key": 2, "prompt": "Say world.", "instruction_id_list": ["x"], "kwargs": [{}]}) + "\n",
        encoding="utf-8",
    )
    # Run 1: --allow-thinking with env actually disabling thinking -> persists thinking_config & disable_thinking=True
    run_dir3 = tmp_path / "if3_run"
    monkeypatch.setenv("IF3_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("IF3_API_KEY", "local")
    monkeypatch.setenv("IF3_MODEL", "Qwen3.5-9B")
    monkeypatch.setenv("IF3_WIRE_API", "chat")
    monkeypatch.setenv("IF3_THINKING", "disabled")
    monkeypatch.setenv("IF3_CHAT_TEMPLATE_KWARGS", '{"enable_thinking": false}')

    def _fake_complete(self, prompt, **kw):
        return "Hello!"

    monkeypatch.setattr(ifeval_mod.OpenAICompatibleClient, "complete", _fake_complete)
    ifeval_mod.run(
        ifeval_mod.build_parser().parse_args(
            ["--input-jsonl", str(in_if3), "--out-dir", str(run_dir3), "--env-prefix", "IF3", "--allow-thinking", "--limit", "1"]
        )
    )
    gen1 = json.loads((run_dir3 / "generations" / "1.json").read_text(encoding="utf-8"))
    assert gen1["metadata"]["disable_thinking"] is True
    assert gen1["metadata"]["thinking_config"] == {
        "wire_api": "chat",
        "thinking": "disabled",
        "chat_template_kwargs": {"enable_thinking": False},
    }

    # Run 2: Resume SAME dir with --allow-thinking, but env now ENABLES thinking -> MUST raise before generating key 2!
    monkeypatch.setenv("IF3_THINKING", "enabled")
    monkeypatch.delenv("IF3_CHAT_TEMPLATE_KWARGS", raising=False)
    with pytest.raises(RuntimeError, match="Cannot resume"):
        ifeval_mod.run(
            ifeval_mod.build_parser().parse_args(
                ["--input-jsonl", str(in_if3), "--out-dir", str(run_dir3), "--env-prefix", "IF3", "--allow-thinking"]
            )
        )
    assert not (run_dir3 / "generations" / "2.json").exists()

    # Round3 P2-2 (and Round5 P1-2): Legacy IFEval record lacking provenance MUST be rejected by default,
    # and under explicit --allow-unverified-legacy-export MUST report identical disable_thinking=None regardless of --allow-thinking
    legacy_dir = tmp_path / "if3_legacy"
    (legacy_dir / "generations").mkdir(parents=True)
    (legacy_dir / "generations" / "1.json").write_text(
        json.dumps({"key": 1, "prompt": "Say hello.", "response": "Hi", "metadata": {"model": "Base-9B"}}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="unverified legacy cache"):
        ifeval_mod.run(
            ifeval_mod.build_parser().parse_args(
                ["--input-jsonl", str(in_if3), "--out-dir", str(legacy_dir), "--limit", "1", "--export-only"]
            )
        )
    ifeval_mod.run(
        ifeval_mod.build_parser().parse_args(
            [
                "--input-jsonl", str(in_if3), "--out-dir", str(legacy_dir), "--limit", "1",
                "--export-only", "--allow-unverified-legacy-export",
            ]
        )
    )
    leg_sum_1 = json.loads((legacy_dir / "summary.json").read_text(encoding="utf-8"))
    ifeval_mod.run(
        ifeval_mod.build_parser().parse_args(
            [
                "--input-jsonl", str(in_if3), "--out-dir", str(legacy_dir), "--limit", "1",
                "--export-only", "--allow-thinking", "--allow-unverified-legacy-export",
            ]
        )
    )
    leg_sum_2 = json.loads((legacy_dir / "summary.json").read_text(encoding="utf-8"))
    assert leg_sum_1["disable_thinking"] is None
    assert leg_sum_2["disable_thinking"] is None
    assert leg_sum_1["provenance_verified"] is False
    assert leg_sum_2["provenance_verified"] is False

    # Round3 P2-3: trainer_kwargs MUST be deleted before gc.collect() / CPU merge in run_train
    train_src = (Path(__file__).resolve().parents[1] / "posttrain" / "train_lora.py").read_text(encoding="utf-8")
    run_train_src = train_src.split("def run_train(", 1)[1]
    assert "del trainer_kwargs" in run_train_src
    assert run_train_src.index("del trainer_kwargs") < run_train_src.index("gc.collect()")

    # Round3 P2-4: Multipart text preserves exact text without inserting synthetic newlines
    mp_inline = normalize_chat_record({
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Hello "}, {"type": "text", "text": "world"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "Line 1\n"}, {"type": "text", "text": "Line 2 in reply"}]},
        ]
    })
    assert mp_inline is not None
    assert mp_inline[0]["content"] == "Hello world"
    assert mp_inline[1]["content"] == "Line 1\nLine 2 in reply"

    # Round3 P2-5: Mixer rejects multipart spec_id AND canonicalizes padded spec_id so trainer accepts exported files cleanly
    mp_sid_d = {"messages": good_d["messages"], "meta": {"spec_id": [{"type": "text", "text": "s1"}]}}
    mp_sid_p = {"messages": good_p["messages"], "meta": {"spec_id": "s1"}}
    with pytest.raises(ValueError, match="spec_id"):
        verify_paired_sft_rows([mp_sid_d], [mp_sid_p])

    pad_d_path = tmp_path / "pad_d.jsonl"
    pad_p_path = tmp_path / "pad_p.jsonl"
    pad_d_path.write_text(
        json.dumps({"messages": good_d["messages"], "meta": {"spec_id": "  sp_pad  ", "bucket": "open_a2", "language": "en", "length_tier": "4K"}}) + "\n",
        encoding="utf-8",
    )
    pad_p_path.write_text(
        json.dumps({"messages": good_p["messages"], "meta": {"spec_id": "sp_pad", "bucket": "open_a2", "language": "en", "length_tier": "4K"}}) + "\n",
        encoding="utf-8",
    )
    pad_mix_dir = tmp_path / "pad_mix"
    build_paired_sft_mixes(
        direct_jsonl=pad_d_path,
        prefix_jsonl=pad_p_path,
        out_dir=pad_mix_dir,
        val_ratio=0.0,
    )
    out_d_row = json.loads((pad_mix_dir / "direct_train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    out_p_row = json.loads((pad_mix_dir / "contract_prefix_train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert out_d_row["meta"]["spec_id"] == out_p_row["meta"]["spec_id"] == "sp_pad"
    # Trainer MUST accept the mixer's exported files with --paired-jsonl cleanly!
    tr_exs, _ = train_mod._tokenize_split(
        pad_mix_dir / "direct_train.jsonl",
        qwen_tok,
        max_seq_length=256,
        drop_overlong=True,
        disable_thinking=True,
        paired_jsonl=pad_mix_dir / "contract_prefix_train.jsonl",
    )
    assert len(tr_exs) == 1


def test_review_round4_all_2_p1_and_5_p2_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import re

    train_mod = _load_script_module("train_sft_lora_r4", "train_sft_lora.py")
    ifeval_mod = _load_script_module("run_ifeval_r4", "run_ifeval.py")

    class RealSpecQwen35TokenizerR4:
        def __init__(self) -> None:
            self.vocab: dict[str, int] = {}

        def _enc(self, tokens: list[str]) -> list[int]:
            ids: list[int] = []
            for tok in tokens:
                if tok not in self.vocab:
                    self.vocab[tok] = len(self.vocab) + 1
                ids.append(self.vocab[tok])
            return ids

        def apply_chat_template(
            self,
            messages: list[dict[str, Any]],
            *,
            tokenize: bool = True,
            add_generation_prompt: bool = False,
            enable_thinking: bool = True,
        ) -> list[int]:
            last_query_index = len(messages) - 1
            for i in range(len(messages) - 1, -1, -1):
                if messages[i]["role"] == "user":
                    last_query_index = i
                    break
            parts: list[str] = []
            for idx, message in enumerate(messages):
                role = message["role"]
                content = str(message.get("content", "")).strip()
                if role in {"system", "user"}:
                    parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
                elif role == "assistant":
                    rc = message.get("reasoning_content")
                    if isinstance(rc, str):
                        reasoning_content = rc
                    else:
                        reasoning_content = ""
                        if "</think>" in content:
                            reasoning_content = (
                                content.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
                            )
                            content = content.split("</think>")[-1].lstrip("\n")
                    reasoning_content = reasoning_content.strip()
                    if idx > last_query_index:
                        parts.append(
                            f"<|im_start|>assistant\n<think>\n{reasoning_content}\n</think>\n\n{content}<|im_end|>\n"
                        )
                    else:
                        parts.append(f"<|im_start|>assistant\n{content}<|im_end|>\n")
            rendered = "".join(parts)
            return self._enc(re.findall(r"<[^>]+>|\n\n|\n|[^\s<]+", rendered))

    qwen_tok = RealSpecQwen35TokenizerR4()
    inv = lambda ids: [next(k for k, v in qwen_tok.vocab.items() if v == i) for i in ids]

    # Round4 P1-1: <think>...</think> immediately AFTER </contract> MUST be stripped from Prefix-SFT too!
    ex_d_post = build_assistant_masked_example(
        qwen_tok,
        [
            {"role": "user", "content": "Answer carefully."},
            {"role": "assistant", "content": "<think>hidden_post_contract_thought</think>\nFinal_answer"},
        ],
        max_seq_length=256,
        disable_thinking=True,
    )
    ex_p_post = build_assistant_masked_example(
        qwen_tok,
        [
            {"role": "user", "content": "Answer carefully."},
            {
                "role": "assistant",
                "content": "<contract>{\"u\":1}</contract>\n\n<think>hidden_post_contract_thought</think>\nFinal_answer",
            },
        ],
        max_seq_length=256,
        disable_thinking=True,
    )
    sup_d_post = inv([y for y in ex_d_post["labels"] if y != -100])
    sup_p_post = inv([y for y in ex_p_post["labels"] if y != -100])
    assert "hidden_post_contract_thought" not in inv(ex_p_post["input_ids"])
    assert "hidden_post_contract_thought" not in sup_p_post
    assert sup_d_post == ["Final_answer", "<|im_end|>", "\n"]
    assert sup_p_post == ["<contract>", '{"u":1}', "</contract>", "\n\n", "Final_answer", "<|im_end|>", "\n"]

    # Post-contract think-only or unclosed <think> MUST yield 0 supervised tokens on Prefix too
    ex_p_only = build_assistant_masked_example(
        qwen_tok,
        [
            {"role": "user", "content": "Riddle"},
            {"role": "assistant", "content": "<contract>{\"u\":1}</contract>\n\n<think>only_thought</think>"},
        ],
        max_seq_length=256,
        disable_thinking=True,
    )
    ex_p_unclosed = build_assistant_masked_example(
        qwen_tok,
        [
            {"role": "user", "content": "Riddle"},
            {"role": "assistant", "content": "<contract>{\"u\":1}</contract>\n\n<think>unclosed_thought"},
        ],
        max_seq_length=256,
        disable_thinking=True,
    )
    assert ex_p_only["supervised_tokens"] == 0
    assert ex_p_unclosed["supervised_tokens"] == 0

    # Round4 P1-2: IFEval resume MUST reject changing --temperature, --max-output-tokens, or env temperature override
    in_if4 = tmp_path / "if4.jsonl"
    in_if4.write_text(
        json.dumps({"key": 1, "prompt": "Say one.", "instruction_id_list": ["x"], "kwargs": [{}]}) + "\n"
        + json.dumps({"key": 2, "prompt": "Say two.", "instruction_id_list": ["x"], "kwargs": [{}]}) + "\n",
        encoding="utf-8",
    )
    run_dir4 = tmp_path / "if4_run"
    monkeypatch.setenv("IF4_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("IF4_API_KEY", "local")
    monkeypatch.setenv("IF4_MODEL", "Qwen3.5-9B")
    monkeypatch.setenv("IF4_WIRE_API", "chat")
    monkeypatch.delenv("IF4_THINKING", raising=False)
    monkeypatch.delenv("IF4_CHAT_TEMPLATE_KWARGS", raising=False)
    monkeypatch.delenv("IF4_TEMPERATURE", raising=False)
    monkeypatch.setattr(ifeval_mod.OpenAICompatibleClient, "complete", lambda self, prompt, **kw: "One!")

    ifeval_mod.run(
        ifeval_mod.build_parser().parse_args(
            [
                "--input-jsonl", str(in_if4),
                "--out-dir", str(run_dir4),
                "--env-prefix", "IF4",
                "--temperature", "0.0",
                "--max-output-tokens", "2048",
                "--limit", "1",
            ]
        )
    )
    gen4_1 = json.loads((run_dir4 / "generations" / "1.json").read_text(encoding="utf-8"))
    assert gen4_1["metadata"]["generation_config"] == {"temperature": 0.0, "max_output_tokens": 2048}

    # Changing temperature on resume MUST raise before generating key 2
    with pytest.raises(RuntimeError, match="Cannot resume"):
        ifeval_mod.run(
            ifeval_mod.build_parser().parse_args(
                [
                    "--input-jsonl", str(in_if4),
                    "--out-dir", str(run_dir4),
                    "--env-prefix", "IF4",
                    "--temperature", "0.7",
                    "--max-output-tokens", "2048",
                ]
            )
        )
    # Changing max-output-tokens on resume MUST raise before generating key 2
    with pytest.raises(RuntimeError, match="Cannot resume"):
        ifeval_mod.run(
            ifeval_mod.build_parser().parse_args(
                [
                    "--input-jsonl", str(in_if4),
                    "--out-dir", str(run_dir4),
                    "--env-prefix", "IF4",
                    "--temperature", "0.0",
                    "--max-output-tokens", "512",
                ]
            )
        )
    # Env temperature override changing effective temperature MUST also raise
    monkeypatch.setenv("IF4_TEMPERATURE", "0.5")
    with pytest.raises(RuntimeError, match="Cannot resume"):
        ifeval_mod.run(
            ifeval_mod.build_parser().parse_args(
                [
                    "--input-jsonl", str(in_if4),
                    "--out-dir", str(run_dir4),
                    "--env-prefix", "IF4",
                    "--temperature", "0.0",
                    "--max-output-tokens", "2048",
                ]
            )
        )
    monkeypatch.delenv("IF4_TEMPERATURE", raising=False)
    assert not (run_dir4 / "generations" / "2.json").exists()

    # Round4 P2-1: Legacy a9a5ac0 records with disable_thinking=False and no thinking_config MUST be rejected on --export-only!
    leg_allow_dir = tmp_path / "if4_leg_allow"
    (leg_allow_dir / "generations").mkdir(parents=True)
    for k in (1, 2):
        (leg_allow_dir / "generations" / f"{k}.json").write_text(
            json.dumps(
                {
                    "key": k,
                    "prompt": f"Say {k}.",
                    "response": str(k),
                    "metadata": {"model": "Qwen3.5-9B", "wire_api": "chat", "disable_thinking": False},
                }
            ),
            encoding="utf-8",
        )
    with pytest.raises(RuntimeError, match="disable_thinking=False without canonical metadata.thinking_config"):
        ifeval_mod.run(
            ifeval_mod.build_parser().parse_args(
                ["--input-jsonl", str(in_if4), "--out-dir", str(leg_allow_dir), "--export-only"]
            )
        )

    # Round4 P2-2: Default unset thinking params under --allow-thinking MUST report disable_thinking=None (server default), not False!
    c_default = ifeval_mod.make_ifeval_client("IF4", allow_thinking=True)
    _, dt_default = ifeval_mod._client_thinking_identity(c_default)
    assert dt_default is None
    monkeypatch.setenv("IF4_THINKING", "enabled")
    monkeypatch.setenv("IF4_CHAT_TEMPLATE_KWARGS", '{"enable_thinking": false}')
    c_conflict = ifeval_mod.make_ifeval_client("IF4", allow_thinking=True)
    _, dt_conflict = ifeval_mod._client_thinking_identity(c_conflict)
    assert dt_conflict is None
    monkeypatch.setenv("IF4_WIRE_API", "responses")
    monkeypatch.delenv("IF4_REASONING_EFFORT", raising=False)
    c_resp_default = ifeval_mod.make_ifeval_client("IF4", allow_thinking=True)
    _, dt_resp_default = ifeval_mod._client_thinking_identity(c_resp_default)
    assert dt_resp_default is None

    # Round4 P2-3: normalize_chat_record preserves valid assistant reasoning_content for --allow-thinking training
    rec_with_rc = {
        "messages": [
            {"role": "user", "content": "Solve 3 + 4."},
            {"role": "assistant", "reasoning_content": "three_plus_four_is_seven", "content": "The answer is 7."},
        ]
    }
    norm_rc = normalize_chat_record(rec_with_rc)
    assert norm_rc is not None and norm_rc[1].get("reasoning_content") == "three_plus_four_is_seven"
    ex_allow_rc = build_assistant_masked_example(qwen_tok, norm_rc, max_seq_length=256, disable_thinking=False)
    sup_allow_rc = inv([y for y in ex_allow_rc["labels"] if y != -100])
    assert "three_plus_four_is_seven" in sup_allow_rc and "7." in sup_allow_rc
    ex_block_rc = build_assistant_masked_example(qwen_tok, norm_rc, max_seq_length=256, disable_thinking=True)
    assert "three_plus_four_is_seven" not in inv(ex_block_rc["input_ids"])
    assert normalize_chat_record({
        "messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "reasoning_content": {"bad": 1}, "content": "Valid reply text."},
        ]
    }) is None

    # Round4 P2-4: Non-replay multi-turn paired samples with DIFFERENT history MUST be rejected!
    mt_d = tmp_path / "mt_d.jsonl"
    mt_p = tmp_path / "mt_p.jsonl"
    mt_d.write_text(
        json.dumps({
            "messages": [
                {"role": "system", "content": "System A"},
                {"role": "user", "content": "Turn 1"},
                {"role": "assistant", "content": "History A"},
                {"role": "user", "content": "Turn 2"},
                {"role": "assistant", "content": "Final body."},
            ],
            "meta": {"spec_id": "mt1", "source": "contractflow_self_bootstrap", "variant": "direct"},
        }) + "\n",
        encoding="utf-8",
    )
    mt_p.write_text(
        json.dumps({
            "messages": [
                {"role": "system", "content": "System B"},
                {"role": "user", "content": "Turn 1"},
                {"role": "assistant", "content": "History B"},
                {"role": "user", "content": "Turn 2"},
                {"role": "assistant", "content": "<contract>{\"u\":1}</contract>\n\nFinal body."},
            ],
            "meta": {"spec_id": "mt1", "source": "contractflow_self_bootstrap", "variant": "contract_prefix"},
        }) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="conversation history mismatch"):
        train_mod._tokenize_split(
            mt_d, qwen_tok, max_seq_length=256, drop_overlong=True, disable_thinking=True, paired_jsonl=mt_p
        )

    # Round4 P2-5: Mixer MUST reject direct rows that themselves start with <contract> (double-prefixed pair)
    # AND strip mismatched stale replay_id on long rows so trainer always accepts mixer exports!
    double_d = {
        "messages": [
            {"role": "user", "content": "Write a doc."},
            {"role": "assistant", "content": "<contract>inner</contract>\n\nBody text."},
        ],
        "meta": {"spec_id": "dbl_1"},
    }
    double_p = {
        "messages": [
            {"role": "user", "content": "Write a doc."},
            {"role": "assistant", "content": "<contract>outer</contract>\n\n<contract>inner</contract>\n\nBody text."},
        ],
        "meta": {"spec_id": "dbl_1"},
    }
    with pytest.raises(ValueError, match="Direct arm unexpectedly starts with <contract>"):
        verify_paired_sft_rows([double_d], [double_p])

    rid_d = tmp_path / "rid_d.jsonl"
    rid_p = tmp_path / "rid_p.jsonl"
    rid_d.write_text(
        json.dumps({
            "messages": [{"role": "user", "content": "Write doc."}, {"role": "assistant", "content": "Clean body."}],
            "meta": {"spec_id": "rid_1", "replay_id": "stale_a", "bucket": "open_a2", "language": "en", "length_tier": "4K"},
        }) + "\n",
        encoding="utf-8",
    )
    rid_p.write_text(
        json.dumps({
            "messages": [{"role": "user", "content": "Write doc."}, {"role": "assistant", "content": "<contract>{\"u\":1}</contract>\n\nClean body."}],
            "meta": {"spec_id": "rid_1", "replay_id": "stale_b", "bucket": "open_a2", "language": "en", "length_tier": "4K"},
        }) + "\n",
        encoding="utf-8",
    )
    rid_mix = tmp_path / "rid_mix"
    build_paired_sft_mixes(direct_jsonl=rid_d, prefix_jsonl=rid_p, out_dir=rid_mix, val_ratio=0.0)
    rid_exs, _ = train_mod._tokenize_split(
        rid_mix / "direct_train.jsonl",
        qwen_tok,
        max_seq_length=256,
        drop_overlong=True,
        disable_thinking=True,
        paired_jsonl=rid_mix / "contract_prefix_train.jsonl",
    )
    assert len(rid_exs) == 1


def test_review_round5_all_2_p1_and_7_p2_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    import re
    import struct

    train_mod = _load_script_module("train_sft_lora_r5", "train_sft_lora.py")
    ifeval_mod = _load_script_module("run_ifeval_r5", "run_ifeval.py")

    class RealSpecQwen35Tokenizer:
        def __init__(self) -> None:
            self.vocab: dict[str, int] = {}

        def _enc(self, tokens: list[str]) -> list[int]:
            ids: list[int] = []
            for tok in tokens:
                if tok not in self.vocab:
                    self.vocab[tok] = len(self.vocab) + 1
                ids.append(self.vocab[tok])
            return ids

        def _tok_text(self, text: str) -> list[str]:
            return re.findall(r"<[^>]+>|\n\n|\n|[^\s<]+", text)

        def render_text(
            self,
            messages: list[dict[str, Any]],
            *,
            add_generation_prompt: bool = False,
            enable_thinking: bool = True,
        ) -> str:
            last_query_index = len(messages) - 1
            for i in range(len(messages) - 1, -1, -1):
                if messages[i]["role"] == "user":
                    last_query_index = i
                    break
            out: list[str] = []
            for idx, msg in enumerate(messages):
                role = msg["role"]
                content = msg.get("content", "")
                if role != "assistant":
                    out.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
                else:
                    if isinstance(msg.get("reasoning_content"), str):
                        rc = msg["reasoning_content"]
                    else:
                        rc = ""
                        if "</think>" in content:
                            rc = content.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
                            content = content.split("</think>")[-1].lstrip("\n")
                    if idx > last_query_index:
                        out.append(f"<|im_start|>assistant\n<think>\n{rc}\n</think>\n\n{content}<|im_end|>\n")
                    else:
                        out.append(f"<|im_start|>assistant\n{content}<|im_end|>\n")
            if add_generation_prompt:
                out.append("<|im_start|>assistant\n")
                if not enable_thinking:
                    out.append("<think>\n\n</think>\n\n")
            return "".join(out)

        def apply_chat_template(
            self,
            messages: list[dict[str, Any]],
            *,
            tokenize: bool = True,
            add_generation_prompt: bool = False,
            enable_thinking: bool = True,
        ) -> list[int]:
            return self._enc(self._tok_text(self.render_text(
                messages,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
            )))

    qwen_tok = RealSpecQwen35Tokenizer()

    def inv(ids: list[int]) -> list[str]:
        rev = {v: k for k, v in qwen_tok.vocab.items()}
        return [rev[i] for i in ids]

    def _make_fake_safetensors_ckpt(ckpt_dir: Path, q_proj_byte: bytes) -> None:
        """Create a >400KB safetensors file where frozen embed_tokens & lm_head are IDENTICAL and only interior q_proj differs."""
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "config.json").write_text('{"model_type": "qwen3_5", "hidden_size": 16}\n', encoding="utf-8")
        embed_bytes = b"\x00" * 200_000
        q_proj_bytes = q_proj_byte * 8_192
        lm_head_bytes = b"\xff" * 200_000
        header_bytes = json.dumps({
            "model.embed_tokens.weight": {"dtype": "BF16", "shape": [100000], "data_offsets": [0, 200000]},
            "model.layers.0.self_attn.q_proj.weight": {"dtype": "BF16", "shape": [4096], "data_offsets": [200000, 208192]},
            "lm_head.weight": {"dtype": "BF16", "shape": [100000], "data_offsets": [208192, 408192]},
        }).encode("utf-8")
        raw = struct.pack("<Q", len(header_bytes)) + header_bytes + embed_bytes + q_proj_bytes + lm_head_bytes
        (ckpt_dir / "model.safetensors").write_bytes(raw)

    # ------------------------------------------------------------------
    # Round5 P1-1: Reused model alias across different real weights MUST be caught
    # ------------------------------------------------------------------
    ckpt_direct = tmp_path / "ckpt_direct"
    ckpt_prefix = tmp_path / "ckpt_prefix"
    _make_fake_safetensors_ckpt(ckpt_direct, b"\x11")
    _make_fake_safetensors_ckpt(ckpt_prefix, b"\x22")
    assert (ckpt_direct / "model.safetensors").stat().st_size == (ckpt_prefix / "model.safetensors").stat().st_size

    fp_d = ifeval_mod._fingerprint_local_checkpoint(ckpt_direct)
    fp_p = ifeval_mod._fingerprint_local_checkpoint(ckpt_prefix)
    assert fp_d is not None and fp_p is not None and fp_d != fp_p

    in_if5 = tmp_path / "if5.jsonl"
    in_if5.write_text(
        json.dumps({"key": 1, "prompt": "Say alpha.", "instruction_id_list": ["x"], "kwargs": [{}]}) + "\n"
        + json.dumps({"key": 2, "prompt": "Say beta.", "instruction_id_list": ["x"], "kwargs": [{}]}) + "\n",
        encoding="utf-8",
    )

    # (a) Local vLLM /v1/models exposes `root` pointing to Direct vs Prefix under the EXACT same served model alias
    served_state = {"root": str(ckpt_direct), "created": 1700000001}

    class _FakeResp:
        def __init__(self, data: bytes) -> None:
            self._buf = io.BytesIO(data)

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    def _fake_urlopen(req: Any, timeout: float = 3.0, context: Any = None) -> _FakeResp:
        payload = {
            "data": [{
                "id": "shared-alias",
                "root": served_state["root"],
                "parent": None,
                "created": served_state["created"],
                "owned_by": "vllm",
            }]
        }
        return _FakeResp(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(ifeval_mod.urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(ifeval_mod.OpenAICompatibleClient, "complete", lambda self, prompt, **kw: "Alpha response.")
    monkeypatch.setenv("IF5_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("IF5_API_KEY", "local")
    monkeypatch.setenv("IF5_MODEL", "shared-alias")
    monkeypatch.setenv("IF5_WIRE_API", "chat")

    alias_dir = tmp_path / "alias_vllm"
    ifeval_mod.run(
        ifeval_mod.build_parser().parse_args(
            ["--input-jsonl", str(in_if5), "--out-dir", str(alias_dir), "--env-prefix", "IF5", "--limit", "1"]
        )
    )
    rec1 = json.loads((alias_dir / "generations" / "1.json").read_text(encoding="utf-8"))
    assert rec1["metadata"]["endpoint_identity"]["weight_fingerprint"] == fp_d
    assert rec1["metadata"]["endpoint_identity"]["model_created"] is None

    # Swapping server to Prefix weights under the SAME alias MUST fail before generating key 2
    served_state["root"] = str(ckpt_prefix)
    served_state["created"] = 1700000099
    with pytest.raises(RuntimeError, match="Cannot resume"):
        ifeval_mod.run(
            ifeval_mod.build_parser().parse_args(
                ["--input-jsonl", str(in_if5), "--out-dir", str(alias_dir), "--env-prefix", "IF5"]
            )
        )
    assert not (alias_dir / "generations" / "2.json").exists()

    # Passing stale/wrong --model-path that disagrees with /v1/models root MUST fail immediately
    with pytest.raises(RuntimeError, match="does not match the served checkpoint root"):
        ifeval_mod.run(
            ifeval_mod.build_parser().parse_args(
                [
                    "--input-jsonl", str(in_if5), "--out-dir", str(alias_dir),
                    "--env-prefix", "IF5", "--model-path", str(ckpt_direct),
                ]
            )
        )

    # Restarting the EXACT same Direct checkpoint (even with a newer created timestamp) MUST resume cleanly
    served_state["root"] = str(ckpt_direct)
    served_state["created"] = 1700000555
    ifeval_mod.run(
        ifeval_mod.build_parser().parse_args(
            ["--input-jsonl", str(in_if5), "--out-dir", str(alias_dir), "--env-prefix", "IF5"]
        )
    )
    assert (alias_dir / "generations" / "2.json").exists()

    # (b) No /v1/models metadata & no --model-path: deterministic greedy canary catches swapped live weights
    # even when env sets a non-zero temperature override (canary MUST force greedy temperature=0.0!)
    def _fail_urlopen(req: Any, timeout: float = 3.0, context: Any = None) -> Any:
        raise OSError("no /models endpoint")

    monkeypatch.setattr(ifeval_mod.urllib.request, "urlopen", _fail_urlopen)
    live_arm = {"name": "direct"}
    canary_temps_seen: list[float] = []

    def _arm_complete(self, prompt, **kw):
        if prompt == ifeval_mod._ENDPOINT_CANARY_PROMPT:
            canary_temps_seen.append(self._temperature(kw.get("temperature", 0.2)))
            return "Direct handbook overview." if live_arm["name"] == "direct" else "<contract>{}</contract>\n\nPrefix handbook."
        return "Item reply."

    monkeypatch.setattr(ifeval_mod.OpenAICompatibleClient, "complete", _arm_complete)
    monkeypatch.setenv("IF5_TEMPERATURE", "0.7")
    canary_dir = tmp_path / "alias_canary"
    ifeval_mod.run(
        ifeval_mod.build_parser().parse_args(
            ["--input-jsonl", str(in_if5), "--out-dir", str(canary_dir), "--env-prefix", "IF5", "--limit", "1"]
        )
    )
    assert canary_temps_seen == [0.0, 0.0]
    canary_sum = json.loads((canary_dir / "summary.json").read_text(encoding="utf-8"))
    assert canary_sum["provenance_verified"] is False
    assert canary_sum["endpoint_identity"]["weight_provenance"] == "unverified_canary_only"

    # Switch underlying weights from Direct to Prefix while reusing same base_url + same model alias
    live_arm["name"] = "prefix"
    with pytest.raises(RuntimeError, match="Cannot resume"):
        ifeval_mod.run(
            ifeval_mod.build_parser().parse_args(
                ["--input-jsonl", str(in_if5), "--out-dir", str(canary_dir), "--env-prefix", "IF5"]
            )
        )
    assert not (canary_dir / "generations" / "2.json").exists()

    # Switching base_url port with same alias is caught before generating key 2
    live_arm["name"] = "direct"
    monkeypatch.setenv("IF5_BASE_URL", "http://127.0.0.1:8001/v1")
    with pytest.raises(RuntimeError, match="Cannot resume"):
        ifeval_mod.run(
            ifeval_mod.build_parser().parse_args(
                ["--input-jsonl", str(in_if5), "--out-dir", str(canary_dir), "--env-prefix", "IF5"]
            )
        )
    monkeypatch.setenv("IF5_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.delenv("IF5_TEMPERATURE", raising=False)

    # ------------------------------------------------------------------
    # Round5 P1-2: All-legacy mixed-sampling cache (5d95e9f format) MUST NOT produce official score
    # ------------------------------------------------------------------
    legacy_5d = tmp_path / "legacy_5d95e9f"
    (legacy_5d / "generations").mkdir(parents=True)
    for k, resp_txt in [(1, "Alpha"), (2, "Beta")]:
        (legacy_5d / "generations" / f"{k}.json").write_text(
            json.dumps({
                "key": k,
                "prompt": "Say alpha." if k == 1 else "Say beta.",
                "response": resp_txt,
                "raw_response": resp_txt,
                "metadata": {
                    "model": "Qwen3.5-9B",
                    "wire_api": "chat",
                    "disable_thinking": True,
                    "thinking_config": {
                        "wire_api": "chat",
                        "thinking": "disabled",
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                },
            }),
            encoding="utf-8",
        )
    with pytest.raises(RuntimeError, match="unverified legacy cache"):
        ifeval_mod.run(
            ifeval_mod.build_parser().parse_args(
                ["--input-jsonl", str(in_if5), "--out-dir", str(legacy_5d), "--export-only"]
            )
        )
    assert not (legacy_5d / "summary.json").exists()

    # --allow-unverified-legacy-export MUST NOT be accepted without --export-only
    with pytest.raises(ValueError, match="only be used together with --export-only"):
        ifeval_mod.run(
            ifeval_mod.build_parser().parse_args(
                [
                    "--input-jsonl", str(in_if5), "--out-dir", str(legacy_5d),
                    "--env-prefix", "IF5", "--allow-unverified-legacy-export",
                ]
            )
        )

    # Hollow endpoint_identity without weight_fingerprint or endpoint_canary_sha256 MUST ALSO be rejected
    hollow_dir = tmp_path / "hollow_ep"
    (hollow_dir / "generations").mkdir(parents=True)
    (hollow_dir / "generations" / "1.json").write_text(
        json.dumps({
            "key": 1,
            "prompt": "Say alpha.",
            "response": "Alpha",
            "raw_response": "Alpha",
            "metadata": {
                "model": "Qwen3.5-9B",
                "wire_api": "chat",
                "disable_thinking": True,
                "thinking_config": {"wire_api": "chat", "thinking": "disabled", "chat_template_kwargs": {"enable_thinking": False}},
                "generation_config": {"temperature": 0.0, "max_output_tokens": 2048},
                "endpoint_identity": {"base_url": "http://127.0.0.1:8000/v1", "model": "Qwen3.5-9B"},
            },
        }),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="unverified legacy cache"):
        ifeval_mod.run(
            ifeval_mod.build_parser().parse_args(
                ["--input-jsonl", str(in_if5), "--out-dir", str(hollow_dir), "--limit", "1", "--export-only"]
            )
        )

    # ------------------------------------------------------------------
    # Round5 P2-1: Exact float temperature (0.0 greedy vs 1e-7 stochastic MUST NOT merge!)
    # ------------------------------------------------------------------
    c_temp = ifeval_mod.make_ifeval_client("IF5", allow_thinking=False)
    gc_zero = ifeval_mod._client_generation_config(c_temp, temperature=0.0, max_output_tokens=2048)
    gc_neg_zero = ifeval_mod._client_generation_config(c_temp, temperature=-0.0, max_output_tokens=2048)
    gc_tiny = ifeval_mod._client_generation_config(c_temp, temperature=1e-7, max_output_tokens=2048)
    assert gc_zero == gc_neg_zero
    assert gc_zero != gc_tiny
    assert gc_tiny["temperature"] == 1e-7
    with pytest.raises(ValueError, match="Invalid effective temperature"):
        ifeval_mod._client_generation_config(c_temp, temperature=-0.1, max_output_tokens=2048)

    temp_dir = tmp_path / "temp_exact"
    ifeval_mod.run(
        ifeval_mod.build_parser().parse_args(
            [
                "--input-jsonl", str(in_if5), "--out-dir", str(temp_dir),
                "--env-prefix", "IF5", "--temperature", "0.0", "--limit", "1",
            ]
        )
    )
    with pytest.raises(RuntimeError, match="Cannot resume"):
        ifeval_mod.run(
            ifeval_mod.build_parser().parse_args(
                [
                    "--input-jsonl", str(in_if5), "--out-dir", str(temp_dir),
                    "--env-prefix", "IF5", "--temperature", "1e-7",
                ]
            )
        )
    assert not (temp_dir / "generations" / "2.json").exists()

    # ------------------------------------------------------------------
    # Round5 P2-2: Top-level `thinking` alone (without enable_thinking) MUST yield disable_thinking=None on Chat API
    # ------------------------------------------------------------------
    monkeypatch.setenv("T5_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("T5_API_KEY", "local")
    monkeypatch.setenv("T5_MODEL", "Qwen3.5-9B")
    monkeypatch.setenv("T5_WIRE_API", "chat")
    monkeypatch.delenv("T5_CHAT_TEMPLATE_KWARGS", raising=False)
    for t_val in ("disabled", "enabled"):
        monkeypatch.setenv("T5_THINKING", t_val)
        c_only_t = ifeval_mod.make_ifeval_client("T5", allow_thinking=True)
        _, dt_only_t = ifeval_mod._client_thinking_identity(c_only_t)
        assert dt_only_t is None
    monkeypatch.setenv("T5_THINKING", "disabled")
    monkeypatch.setenv("T5_CHAT_TEMPLATE_KWARGS", '{"enable_thinking": false}')
    _, dt_both_off = ifeval_mod._client_thinking_identity(ifeval_mod.make_ifeval_client("T5", allow_thinking=True))
    assert dt_both_off is True
    monkeypatch.setenv("T5_THINKING", "enabled")
    monkeypatch.setenv("T5_CHAT_TEMPLATE_KWARGS", '{"enable_thinking": true}')
    _, dt_both_on = ifeval_mod._client_thinking_identity(ifeval_mod.make_ifeval_client("T5", allow_thinking=True))
    assert dt_both_on is False
    monkeypatch.setenv("T5_THINKING", "enabled")
    monkeypatch.setenv("T5_CHAT_TEMPLATE_KWARGS", '{"enable_thinking": false}')
    _, dt_conflict = ifeval_mod._client_thinking_identity(ifeval_mod.make_ifeval_client("T5", allow_thinking=True))
    assert dt_conflict is None

    # ------------------------------------------------------------------
    # Round5 P2-3: Direct arm hiding `<contract>` behind `<think>` MUST be rejected by BOTH mixer and trainer
    # ------------------------------------------------------------------
    sneaky_d = {
        "messages": [
            {"role": "user", "content": "Write guide."},
            {"role": "assistant", "content": '<think>plan</think>\n<contract>{"u":1}</contract>\n\nFinal body.'},
        ],
        "meta": {"spec_id": "sneaky_1", "source": "contractflow_self_bootstrap", "variant": "direct"},
    }
    sneaky_p = {
        "messages": [
            {"role": "user", "content": "Write guide."},
            {"role": "assistant", "content": '<contract>{"u":2}</contract>\n\n<think>plan</think>\n<contract>{"u":1}</contract>\n\nFinal body.'},
        ],
        "meta": {"spec_id": "sneaky_1", "source": "contractflow_self_bootstrap", "variant": "contract_prefix"},
    }
    with pytest.raises(ValueError, match="Direct arm unexpectedly starts with <contract>"):
        verify_paired_sft_rows([sneaky_d], [sneaky_p])
    sd_path = tmp_path / "sneaky_d.jsonl"
    sp_path = tmp_path / "sneaky_p.jsonl"
    sd_path.write_text(json.dumps(sneaky_d) + "\n", encoding="utf-8")
    sp_path.write_text(json.dumps(sneaky_p) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="leading/unclosed <contract> prefix"):
        train_mod._tokenize_split(
            sd_path, qwen_tok, max_seq_length=256, drop_overlong=True, disable_thinking=True, paired_jsonl=sp_path
        )

    # ------------------------------------------------------------------
    # Round5 P2-4: Pure-XML `<contract>...</contract>` replay answer MUST NOT be cleared!
    # ------------------------------------------------------------------
    xml_msgs = [
        {"role": "user", "content": "Return the contract record as XML."},
        {"role": "assistant", "content": "<contract><party>Alice</party><term>12m</term></contract>"},
    ]
    ex_xml = build_assistant_masked_example(qwen_tok, xml_msgs, max_seq_length=256, disable_thinking=True)
    assert ex_xml["supervised_tokens"] > 0
    sup_xml = inv([y for y in ex_xml["labels"] if y != -100])
    assert "<contract>" in sup_xml and "<party>" in sup_xml and "Alice" in sup_xml and "</contract>" in sup_xml

    # Meanwhile a post-contract think-only turn (had_post_think=True, empty post_cleaned) MUST still be masked to 0
    think_only_after_contract = [
        {"role": "user", "content": "Write report."},
        {"role": "assistant", "content": '<contract>{"u":1}</contract>\n\n<think>unfinished_reasoning</think>'},
    ]
    ex_toac = build_assistant_masked_example(qwen_tok, think_only_after_contract, max_seq_length=256, disable_thinking=True)
    assert ex_toac["supervised_tokens"] == 0

    # ------------------------------------------------------------------
    # Round5 P2-5: Thinking mode (`disable_thinking=False`) places reasoning in the EXACT SAME slot across Direct & Prefix
    # ------------------------------------------------------------------
    d_think_msgs = [
        {"role": "user", "content": "Solve carefully."},
        {"role": "assistant", "content": "<think>step_one</think>\n<think>step_two</think>\nFinal_ans"},
    ]
    p_think_msgs = [
        {"role": "user", "content": "Solve carefully."},
        {"role": "assistant", "content": '<contract>{"u":1}</contract>\n\n<think>step_one</think>\n<think>step_two</think>\nFinal_ans'},
    ]
    ex_dt = build_assistant_masked_example(qwen_tok, d_think_msgs, max_seq_length=256, disable_thinking=False)
    ex_pt = build_assistant_masked_example(qwen_tok, p_think_msgs, max_seq_length=256, disable_thinking=False)
    toks_dt = inv(ex_dt["input_ids"])
    toks_pt = inv(ex_pt["input_ids"])
    # Both MUST place `step_one`, `step_two` inside `<think> ... </think>` BEFORE `<contract>` / `Final_ans`!
    assert toks_dt.index("<think>") < toks_dt.index("step_one") < toks_dt.index("step_two") < toks_dt.index("</think>") < toks_dt.index("Final_ans")
    assert toks_pt.index("<think>") < toks_pt.index("step_one") < toks_pt.index("step_two") < toks_pt.index("</think>") < toks_pt.index("<contract>") < toks_pt.index("Final_ans")
    # Exact token prefix through `</think>\n\n` must be IDENTICAL across arms!
    close_dt = toks_dt.index("</think>") + 2
    close_pt = toks_pt.index("</think>") + 2
    assert toks_dt[:close_dt] == toks_pt[:close_pt]
    assert toks_dt[close_dt:] == ["Final_ans", "<|im_end|>", "\n"]
    assert toks_pt[close_pt:] == ["<contract>", '{"u":1}', "</contract>", "\n\n", "Final_ans", "<|im_end|>", "\n"]

    # ------------------------------------------------------------------
    # Round5 P2-6: Separate `reasoning_content` MUST count toward `max_total_chars` / `replay_max_chars`
    # ------------------------------------------------------------------
    huge_rc_rec = {
        "messages": [
            {"role": "user", "content": "Short question?"},
            {"role": "assistant", "reasoning_content": "R" * 9000, "content": "Short concise final answer."},
        ]
    }
    assert normalize_chat_record(huge_rc_rec, max_total_chars=8000) is None
    ok_rc_rec = {
        "messages": [
            {"role": "user", "content": "Short question?"},
            {"role": "assistant", "reasoning_content": "R" * 200, "content": "Short concise final answer."},
        ]
    }
    assert normalize_chat_record(ok_rc_rec, max_total_chars=8000) is not None

    # ------------------------------------------------------------------
    # Round5 P2-7: Literal `</contract>` inside contract JSON MUST NOT truncate outer `<contract>...</contract>`
    # ------------------------------------------------------------------
    contract_with_inner_tag = '<contract>{"total_units": 2, "note": "never emit </contract> in body"}</contract>'
    prefixed_literal = f"{contract_with_inner_tag}\n\n<think>secret_plan</think>\nFinal_clean_output"
    c_blk, rem_txt = split_leading_contract_prefix(prefixed_literal)
    assert c_blk == contract_with_inner_tag
    assert rem_txt == "\n\n<think>secret_plan</think>\nFinal_clean_output"

    # Unclosed JSON contract containing literal `</contract>` MUST return (None, text) and NOT match inner tag
    unclosed_with_inner = '<contract>{"note": "avoid </contract>"} TRAILING_NO_CLOSE'
    assert split_leading_contract_prefix(unclosed_with_inner) == (None, unclosed_with_inner)

    # SFT tokenization preserves full JSON contract, strips post-contract <think>, and supervises Final_clean_output
    ex_lit = build_assistant_masked_example(
        qwen_tok,
        [{"role": "user", "content": "Write doc."}, {"role": "assistant", "content": prefixed_literal}],
        max_seq_length=256,
        disable_thinking=True,
    )
    sup_lit = " ".join(inv([y for y in ex_lit["labels"] if y != -100]))
    assert "secret_plan" not in sup_lit
    assert "never emit </contract> in body" in sup_lit
    assert "Final_clean_output" in sup_lit

    # Paired verification & trainer alignment accept JSON contract containing literal `</contract>`
    lit_d = {
        "messages": [{"role": "user", "content": "Write doc."}, {"role": "assistant", "content": "Final_clean_output"}],
        "meta": {"spec_id": "lit_1", "source": "contractflow_self_bootstrap", "variant": "direct"},
    }
    lit_p = {
        "messages": [
            {"role": "user", "content": "Write doc."},
            {"role": "assistant", "content": f"{contract_with_inner_tag}\n\nFinal_clean_output"},
        ],
        "meta": {"spec_id": "lit_1", "source": "contractflow_self_bootstrap", "variant": "contract_prefix"},
    }
    verify_paired_sft_rows([lit_d], [lit_p])
    ld_path = tmp_path / "lit_d.jsonl"
    lp_path = tmp_path / "lit_p.jsonl"
    ld_path.write_text(json.dumps(lit_d) + "\n", encoding="utf-8")
    lp_path.write_text(json.dumps(lit_p) + "\n", encoding="utf-8")
    lit_exs, _ = train_mod._tokenize_split(
        ld_path, qwen_tok, max_seq_length=256, drop_overlong=True, disable_thinking=True, paired_jsonl=lp_path
    )
    assert len(lit_exs) == 1

    # IFEval --strip-contract-prefix strips the ENTIRE outer contract block without leaking `"}</contract>`
    exported_lit, has_p, has_unc, was_s = ifeval_mod._resolve_exported_response(
        {"raw_response": f"{contract_with_inner_tag}\n\nFinal_clean_output", "response": ""},
        strip_prefix=True,
    )
    assert exported_lit == "Final_clean_output"
    assert has_p is True and has_unc is False and was_s is True


def test_review_round6_final_closeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    import re
    import struct

    train_mod = _load_script_module("train_sft_lora_r6", "train_sft_lora.py")
    ifeval_mod = _load_script_module("run_ifeval_r6", "run_ifeval.py")

    class MiniQwenTok:
        def __init__(self) -> None:
            self.vocab: dict[str, int] = {}

        def _enc(self, tokens: list[str]) -> list[int]:
            return [self.vocab.setdefault(t, len(self.vocab) + 1) for t in tokens]

        def apply_chat_template(
            self,
            messages: list[dict[str, Any]],
            *,
            tokenize: bool = True,
            add_generation_prompt: bool = False,
            enable_thinking: bool = True,
        ) -> list[int]:
            out: list[str] = []
            for m in messages:
                role = m["role"]
                if role != "assistant":
                    out.append(f"<|im_start|>{role}\n{m['content']}<|im_end|>\n")
                else:
                    rc = m.get("reasoning_content", "")
                    out.append(f"<|im_start|>assistant\n<think>\n{rc}\n</think>\n\n{m['content']}<|im_end|>\n")
            return self._enc(re.findall(r"<[^>]+>|\n\n|\n|[^\s<]+", "".join(out)))

    tok = MiniQwenTok()

    # 1. Config-only directory MUST NOT pass _fingerprint_local_checkpoint or be treated as verified weights
    cfg_only = tmp_path / "cfg_only"
    cfg_only.mkdir()
    (cfg_only / "config.json").write_text('{"model_type": "qwen3_5"}\n', encoding="utf-8")
    assert ifeval_mod._fingerprint_local_checkpoint(cfg_only) is None

    # 2. Mid-run server/weight swap MUST fail post-run verification BEFORE exporting summary.json
    ckpt_a = tmp_path / "ckpt_a"
    ckpt_b = tmp_path / "ckpt_b"
    for ckpt, val in [(ckpt_a, b"\x01"), (ckpt_b, b"\x02")]:
        ckpt.mkdir()
        (ckpt / "config.json").write_text('{"model_type": "qwen3_5"}\n', encoding="utf-8")
        hdr = json.dumps({"w": {"dtype": "BF16", "shape": [64], "data_offsets": [0, 128]}}).encode("utf-8")
        (ckpt / "model.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + val * 128)

    in_r6 = tmp_path / "if6.jsonl"
    in_r6.write_text(
        json.dumps({"key": 1, "prompt": "Say one.", "instruction_id_list": ["x"], "kwargs": [{}]}) + "\n"
        + json.dumps({"key": 2, "prompt": "Say two.", "instruction_id_list": ["x"], "kwargs": [{}]}) + "\n",
        encoding="utf-8",
    )
    served = {"root": str(ckpt_a), "created": 1700000010}

    class _Resp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self) -> "_Resp":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    monkeypatch.setattr(
        ifeval_mod.urllib.request,
        "urlopen",
        lambda req, timeout=3.0, context=None: _Resp(
            {"data": [{"id": "alias-9b", "root": served["root"], "created": served["created"], "owned_by": "vllm"}]}
        ),
    )

    def _swap_mid_run(self, prompt, **kw):
        served["root"] = str(ckpt_b)
        served["created"] = 1700000099
        return "Response text."

    monkeypatch.setattr(ifeval_mod.OpenAICompatibleClient, "complete", _swap_mid_run)
    monkeypatch.setenv("R6_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("R6_API_KEY", "local")
    monkeypatch.setenv("R6_MODEL", "alias-9b")
    monkeypatch.setenv("R6_WIRE_API", "chat")

    mid_dir = tmp_path / "mid_swap"
    with pytest.raises(RuntimeError, match="changed mid-run"):
        ifeval_mod.run(
            ifeval_mod.build_parser().parse_args(
                ["--input-jsonl", str(in_r6), "--out-dir", str(mid_dir), "--env-prefix", "R6", "--workers", "1"]
            )
        )
    assert not (mid_dir / "summary.json").exists()

    # 3. kimi-* skips stochastic temperature=0.6 canary probe cleanly (0 canary calls, provenance_verified=False)
    def _fail_urlopen(req, timeout=3.0, context=None):
        raise OSError("offline")

    monkeypatch.setattr(ifeval_mod.urllib.request, "urlopen", _fail_urlopen)
    kimi_calls: list[str] = []
    monkeypatch.setattr(
        ifeval_mod.OpenAICompatibleClient,
        "complete",
        lambda self, prompt, **kw: (kimi_calls.append(prompt) or "Kimi ok."),
    )
    monkeypatch.setenv("K6_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("K6_API_KEY", "local")
    monkeypatch.setenv("K6_MODEL", "kimi-k2")
    monkeypatch.setenv("K6_WIRE_API", "chat")
    kimi_dir = tmp_path / "kimi_run"
    ifeval_mod.run(
        ifeval_mod.build_parser().parse_args(
            ["--input-jsonl", str(in_r6), "--out-dir", str(kimi_dir), "--env-prefix", "K6", "--limit", "1"]
        )
    )
    assert kimi_calls == ["Say one."]
    kimi_sum = json.loads((kimi_dir / "summary.json").read_text(encoding="utf-8"))
    assert kimi_sum["provenance_verified"] is False
    assert kimi_sum["endpoint_identity"]["weight_provenance"] == "unverified_non_deterministic_endpoint"

    # 4. Legacy allow_thinking cache (disable_thinking=False without thinking_config) opens under --allow-unverified-legacy-export
    leg_at = tmp_path / "leg_allow_thinking"
    (leg_at / "generations").mkdir(parents=True)
    (leg_at / "generations" / "1.json").write_text(
        json.dumps({"key": 1, "prompt": "Say one.", "response": "One", "metadata": {"model": "Base-9B", "disable_thinking": False}}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="disable_thinking=False without canonical metadata.thinking_config"):
        ifeval_mod.run(
            ifeval_mod.build_parser().parse_args(
                ["--input-jsonl", str(in_r6), "--out-dir", str(leg_at), "--limit", "1", "--export-only"]
            )
        )
    ifeval_mod.run(
        ifeval_mod.build_parser().parse_args(
            [
                "--input-jsonl", str(in_r6), "--out-dir", str(leg_at), "--limit", "1",
                "--export-only", "--allow-unverified-legacy-export",
            ]
        )
    )
    assert json.loads((leg_at / "summary.json").read_text(encoding="utf-8"))["provenance_verified"] is False

    # 5. Truncated JSON string containing literal `</contract>` MUST NOT split at the inner tag
    trunc_json = '<contract>{"note": "never emit </contract> unfinished string'
    assert split_leading_contract_prefix(trunc_json) == (None, trunc_json)

    # 6. Direct arm starting with unclosed `<contract>` (raw or after `<think>`) MUST be rejected
    unclosed_d = {
        "messages": [{"role": "user", "content": "Write doc."}, {"role": "assistant", "content": '<think>p</think>\n<contract>{"u":1'}],
        "meta": {"spec_id": "unc_1", "source": "contractflow_self_bootstrap", "variant": "direct"},
    }
    unclosed_p = {
        "messages": [
            {"role": "user", "content": "Write doc."},
            {"role": "assistant", "content": '<contract>{"u":2}</contract>\n\n<think>p</think>\n<contract>{"u":1'},
        ],
        "meta": {"spec_id": "unc_1", "source": "contractflow_self_bootstrap", "variant": "contract_prefix"},
    }
    with pytest.raises(ValueError, match="Direct arm unexpectedly starts with <contract>"):
        verify_paired_sft_rows([unclosed_d], [unclosed_p])
    ud_p = tmp_path / "ud.jsonl"
    up_p = tmp_path / "up.jsonl"
    ud_p.write_text(json.dumps(unclosed_d) + "\n", encoding="utf-8")
    up_p.write_text(json.dumps(unclosed_p) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="leading/unclosed <contract> prefix"):
        train_mod._tokenize_split(ud_p, tok, max_seq_length=256, drop_overlong=True, disable_thinking=True, paired_jsonl=up_p)

    # 7. Unclosed `<think>` under disable_thinking=False MUST be masked to 0 supervised tokens on both Direct & Prefix
    ex_ut_d = build_assistant_masked_example(
        tok,
        [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "<think>cutoff reasoning"}],
        max_seq_length=256,
        disable_thinking=False,
    )
    ex_ut_p = build_assistant_masked_example(
        tok,
        [{"role": "user", "content": "Q"}, {"role": "assistant", "content": '<contract>{"u":1}</contract>\n\n<think>cutoff reasoning'}],
        max_seq_length=256,
        disable_thinking=False,
    )
    assert ex_ut_d["supervised_tokens"] == 0
    assert ex_ut_p["supervised_tokens"] == 0


def test_chunked_ce_loss_cli_and_hook_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect

    train_mod = _load_script_module("train_sft_lora_ce", "train_sft_lora.py")

    # 1. CLI default --ce-chunk-size=2048 and explicit 0 disable
    args_def = train_mod.build_parser().parse_args(
        ["--model-name-or-path", "/m", "--train-jsonl", "t.jsonl", "--output-dir", str(tmp_path)]
    )
    assert args_def.ce_chunk_size == 2048
    args_off = train_mod.build_parser().parse_args(
        ["--model-name-or-path", "/m", "--train-jsonl", "t.jsonl", "--output-dir", str(tmp_path), "--ce-chunk-size", "0"]
    )
    assert args_off.ce_chunk_size == 0

    # 2. TrainingArguments sets prediction_loss_only=True so eval never gathers 36K x 248K logits
    def _fake_ta_init(self, output_dir, eval_strategy="no", warmup_steps=0, prediction_loss_only=False, **kw):
        pass

    ta_kwargs, _, _ = train_mod.build_training_arguments_kwargs(
        args_def,
        ta_params=inspect.signature(_fake_ta_init).parameters,
        out_dir=tmp_path,
        num_train_examples=2787,
        has_val=True,
        world_size=8,
        cuda_available=True,
    )
    assert ta_kwargs["prediction_loss_only"] is True

    # 3. enable_chunked_ce_loss preserves **kwargs signature, stubs lm_head input to 1 token, cleans up hook,
    #    passes labels=None straight through, and is idempotent on repeated calls.
    class FakeTensor:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self.shape = shape
            self.ndim = len(shape)
            self.detached = False

        def __getitem__(self, item: Any) -> "FakeTensor":
            # Stub slice [:, :1, ...]
            return FakeTensor((self.shape[0], 1, self.shape[2]))

        def detach(self) -> "FakeTensor":
            t = FakeTensor(self.shape)
            t.detached = True
            return t

    class FakeLMHead:
        def __init__(self) -> None:
            self.hooks: list[Any] = []
            self.seen_shapes: list[tuple[int, ...]] = []
            self.seen_detached: list[bool] = []

        def register_forward_pre_hook(self, fn: Any) -> Any:
            self.hooks.append(fn)

            class _Handle:
                def remove(self_h) -> None:
                    if fn in self.hooks:
                        self.hooks.remove(fn)

            return _Handle()

        def __call__(self, h: FakeTensor) -> FakeTensor:
            args: tuple[Any, ...] = (h,)
            for fn in list(self.hooks):
                args = fn(self, args)
            h_in = args[0]
            self.seen_shapes.append(h_in.shape)
            self.seen_detached.append(h_in.detached)
            return FakeTensor((h_in.shape[0], h_in.shape[1], 100))

    class FakeBaseModel:
        def __init__(self) -> None:
            self.lm_head = FakeLMHead()
            self.forward_calls: list[dict[str, Any]] = []

        def get_output_embeddings(self) -> FakeLMHead:
            return self.lm_head

        def forward(self, input_ids: Any = None, labels: Any = None, **kwargs: Any) -> Any:
            self.forward_calls.append({"labels": labels, "kwargs": dict(kwargs)})
            h = FakeTensor((1, 36774, 4096))
            logits = self.lm_head(h)
            return SimpleNamespace(loss=None, logits=logits)

    fake_model = FakeBaseModel()
    train_mod.enable_chunked_ce_loss(fake_model, chunk_size=2048)
    train_mod.enable_chunked_ce_loss(fake_model, chunk_size=2048)  # idempotent
    # Signature must preserve **kwargs so HF Trainer sets model_accepts_loss_kwargs=True
    sig_params = inspect.signature(fake_model.forward).parameters
    assert any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())

    # Inference (labels=None) passes straight through without stubbing
    out_inf = fake_model.forward(input_ids=FakeTensor((1, 36774)))
    assert out_inf.logits.shape == (1, 36774, 100)
    assert fake_model.lm_head.seen_shapes[-1] == (1, 36774, 4096)

    # Training (labels!=None) stubs lm_head to 1 detached token, removes hook, and invokes chunked_causal_lm_loss
    seen_chunked: dict[str, Any] = {}

    def _fake_chunked_ce(hidden_states, labels, lm_head, *, chunk_size=2048, num_items_in_batch=None, loss_weighting="token"):
        seen_chunked["hidden_shape"] = hidden_states.shape
        seen_chunked["chunk_size"] = chunk_size
        seen_chunked["num_items_in_batch"] = num_items_in_batch
        seen_chunked["loss_weighting"] = loss_weighting
        assert len(lm_head.hooks) == 0  # hook MUST already be removed before chunked CE calls lm_head!
        return 1.2345

    monkeypatch.setattr(train_mod, "chunked_causal_lm_loss", _fake_chunked_ce)
    out_train = fake_model.forward(
        input_ids=FakeTensor((1, 36774)),
        labels=FakeTensor((1, 36774)),
        num_items_in_batch=50000,
    )
    assert out_train.loss == 1.2345
    assert fake_model.lm_head.seen_shapes[-1] == (1, 1, 4096)
    assert fake_model.lm_head.seen_detached[-1] is True
    assert fake_model.forward_calls[-1]["labels"] is None
    assert "num_items_in_batch" not in fake_model.forward_calls[-1]["kwargs"]
    assert seen_chunked == {
        "hidden_shape": (1, 36774, 4096),
        "chunk_size": 2048,
        "num_items_in_batch": 50000,
        "loss_weighting": "token",
    }


def test_chunked_ce_loss_exact_numerical_and_gradient_equivalence_torch() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    import torch.nn.functional as F

    train_mod = _load_script_module("train_sft_lora_ce_torch", "train_sft_lora.py")

    class TinyCausalLM(nn.Module):
        def __init__(self, vocab: int = 31, hidden: int = 16) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, hidden)
            self.proj = nn.Linear(hidden, hidden)
            self.lm_head = nn.Linear(hidden, vocab, bias=False)
            self.lm_head.weight.requires_grad_(False)  # matches LoRA where lm_head is frozen

        def get_output_embeddings(self) -> nn.Module:
            return self.lm_head

        def forward(self, input_ids: Any = None, labels: Any = None, num_items_in_batch: Any = None, **kwargs: Any) -> Any:
            h = torch.tanh(self.proj(self.embed(input_ids)))
            logits = self.lm_head(h)
            loss = None
            if labels is not None:
                shift_logits = logits[..., :-1, :].contiguous().float().view(-1, logits.size(-1))
                shift_labels = labels[..., 1:].contiguous().view(-1)
                if num_items_in_batch is not None:
                    loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100, reduction="sum") / float(num_items_in_batch)
                else:
                    loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100, reduction="mean")
            return SimpleNamespace(loss=loss, logits=logits)

    torch.manual_seed(7)
    ref_model = TinyCausalLM()
    chunk_model = TinyCausalLM()
    chunk_model.load_state_dict(ref_model.state_dict())
    train_mod.enable_chunked_ce_loss(chunk_model, chunk_size=3)

    input_ids = torch.randint(0, 31, (2, 11))
    labels = input_ids.clone()
    labels[:, :4] = -100  # prompt masking

    # (a) Mean reduction (num_items_in_batch=None)
    ref_out = ref_model(input_ids=input_ids, labels=labels)
    ref_out.loss.backward()
    chk_out = chunk_model(input_ids=input_ids, labels=labels)
    chk_out.loss.backward()
    assert torch.allclose(chk_out.loss, ref_out.loss, atol=1e-5, rtol=1e-5)
    assert torch.allclose(chunk_model.proj.weight.grad, ref_model.proj.weight.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(chunk_model.proj.bias.grad, ref_model.proj.bias.grad, atol=1e-5, rtol=1e-5)
    assert chk_out.logits.shape == (2, 1, 31)  # full logits never materialized!

    # (b) Token-sum reduction with num_items_in_batch tensor (HF Trainer grad-accum path)
    ref_model.zero_grad()
    chunk_model.zero_grad()
    n_items = torch.tensor(29)
    ref_out2 = ref_model(input_ids=input_ids, labels=labels, num_items_in_batch=n_items)
    ref_out2.loss.backward()
    chk_out2 = chunk_model(input_ids=input_ids, labels=labels, num_items_in_batch=n_items)
    chk_out2.loss.backward()
    assert torch.allclose(chk_out2.loss, ref_out2.loss, atol=1e-5, rtol=1e-5)
    assert torch.allclose(chunk_model.proj.weight.grad, ref_model.proj.weight.grad, atol=1e-5, rtol=1e-5)

    # (c) Eval mode under torch.no_grad()
    with torch.no_grad():
        ref_eval = ref_model(input_ids=input_ids, labels=labels)
        chk_eval = chunk_model(input_ids=input_ids, labels=labels)
    assert torch.allclose(chk_eval.loss, ref_eval.loss, atol=1e-5, rtol=1e-5)


def test_resume_from_checkpoint_cli_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect
    import sys

    train_mod = _load_script_module("train_sft_lora_resume_test", "train_sft_lora.py")
    parser = train_mod.build_parser()

    args_default = parser.parse_args(
        ["--model-name-or-path", "/tmp/m", "--output-dir", str(tmp_path / "out"), "--train-jsonl", str(tmp_path / "t.jsonl")]
    )
    assert args_default.resume_from_checkpoint is None
    assert train_mod._validate_resume_checkpoint(None) is None
    assert train_mod._validate_resume_checkpoint("   ") is None

    # Non-existent checkpoint directory rejected
    missing = tmp_path / "checkpoint-88"
    with pytest.raises(FileNotFoundError, match="does not exist"):
        train_mod._validate_resume_checkpoint(str(missing))

    # Directory missing trainer_state.json rejected
    ckpt = tmp_path / "checkpoint-88"
    ckpt.mkdir()
    with pytest.raises(FileNotFoundError, match="trainer_state.json"):
        train_mod._validate_resume_checkpoint(str(ckpt))

    # Invalid JSON trainer_state.json rejected
    (ckpt / "trainer_state.json").write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid trainer_state.json"):
        train_mod._validate_resume_checkpoint(str(ckpt))

    # Valid trainer_state.json but missing weights rejected
    (ckpt / "trainer_state.json").write_text('{"global_step": 88, "epoch": 1.0}', encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="no adapter/model weights"):
        train_mod._validate_resume_checkpoint(str(ckpt))

    # Valid HF PEFT checkpoint directory accepted
    (ckpt / "adapter_model.safetensors").write_bytes(b"stub")
    assert train_mod._validate_resume_checkpoint(str(ckpt)) == str(ckpt)

    args_resume = parser.parse_args(
        [
            "--model-name-or-path", "/tmp/m",
            "--output-dir", str(tmp_path / "out"),
            "--train-jsonl", str(tmp_path / "t.jsonl"),
            "--resume-from-checkpoint", str(ckpt),
        ]
    )
    assert args_resume.resume_from_checkpoint == str(ckpt)

    # Verify run_train forwards resume_from_checkpoint into trainer.train(...)
    run_train_src = inspect.getsource(train_mod.run_train)
    assert "trainer.train(resume_from_checkpoint=resume_ckpt)" in run_train_src

    # Combining --merge-only with --resume-from-checkpoint MUST fail fast
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_sft_lora.py",
            "--model-name-or-path", "/tmp/m",
            "--output-dir", str(tmp_path / "out"),
            "--merge-only",
            "--merge-output-dir", str(tmp_path / "merged"),
            "--resume-from-checkpoint", str(ckpt),
        ],
    )
    with pytest.raises(ValueError, match="cannot be combined with --merge-only"):
        train_mod.main()


def test_extract_contract_prefix_telemetry_and_eval_runners(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from posttrain.sft_data import extract_contract_prefix_telemetry

    # 1. Valid JSON containing literal `</contract>` inside a string value
    raw_nested = '<contract>\n{"note": "avoid </contract> literal", "total_units": 2}\n</contract>\n\n## Section 1\nBody.'
    stripped, tel = extract_contract_prefix_telemetry(raw_nested, strip_prefix=True)
    assert stripped == "## Section 1\nBody."
    assert tel["has_contract_prefix"] is True
    assert tel["has_unclosed_contract_prefix"] is False
    assert tel["stripped_contract_prefix"] is True
    assert tel["contract_prefix_valid_json"] is True
    assert tel["contract_prefix_chars"] > 0
    assert "avoid </contract> literal" in str(tel["contract_prefix"])

    # When strip_prefix=False, still records telemetry without modifying text
    kept, tel_keep = extract_contract_prefix_telemetry(raw_nested, strip_prefix=False)
    assert kept == raw_nested.strip()
    assert tel_keep["has_contract_prefix"] is True
    assert tel_keep["stripped_contract_prefix"] is False
    assert tel_keep["contract_prefix_valid_json"] is True

    # 2. Unclosed <contract>
    raw_unclosed = '<contract>\n{"total_units": 2'
    out_unc, tel_unc = extract_contract_prefix_telemetry(raw_unclosed, strip_prefix=True)
    assert out_unc == raw_unclosed
    assert tel_unc["has_contract_prefix"] is True
    assert tel_unc["has_unclosed_contract_prefix"] is True
    assert tel_unc["stripped_contract_prefix"] is False
    assert tel_unc["contract_prefix_valid_json"] is None
    assert tel_unc["contract_prefix"] is None

    # 3. Plain response (no prefix)
    out_plain, tel_plain = extract_contract_prefix_telemetry("Plain document body.", strip_prefix=True)
    assert out_plain == "Plain document body."
    assert tel_plain["has_contract_prefix"] is False
    assert tel_plain["has_unclosed_contract_prefix"] is False
    assert tel_plain["stripped_contract_prefix"] is False
    assert tel_plain["contract_prefix_chars"] == 0
    assert tel_plain["contract_prefix"] is None

    # 4. Integration check on run_statelong + run_longbench_write
    class _StubLLM:
        model = "merged_contract_prefix_sft"

        def __init__(self, reply: str) -> None:
            self._reply = reply

        def complete(self, prompt: str, **kwargs: Any) -> str:
            return self._reply

        def completion_history(self) -> list[dict[str, Any]]:
            return [{"prompt_tokens": 20, "completion_tokens": 50, "total_tokens": 70, "finish_reason": "stop"}]

    sl_mod = _load_script_module("run_statelong_tel", "run_statelong.py")
    sl_rec = sl_mod.run_direct_statelong(
        {"id": "SL-T1", "length_tier": "16K", "genre": "Spec", "prompt": "Write 2 sections."},
        _StubLLM(raw_nested),
        max_output_tokens=1024,
        strip_prefix=True,
    )
    assert sl_rec["response"] == "## Section 1\nBody."
    assert sl_rec["metadata"]["has_contract_prefix"] is True
    assert sl_rec["metadata"]["stripped_contract_prefix"] is True
    assert sl_rec["metadata"]["contract_prefix_valid_json"] is True
    assert "avoid </contract> literal" in str(sl_rec["metadata"]["contract_prefix"])

    lbw_mod = _load_script_module("run_lbw_tel", "run_longbench_write.py")
    item_short = {"id": "lbw_000", "index": 0, "prompt": "Write 200 words.", "type": "Essay", "length": 200}
    item_long = {"id": "lbw_001", "index": 1, "prompt": "Write 5000 words.", "type": "Essay", "length": 5000}
    g_short = lbw_mod.run_direct_lbw(item_short, _StubLLM("Short plain response."), max_output_tokens=1024, temperature=0.5, strip_prefix=True)
    g_long = lbw_mod.run_direct_lbw(item_long, _StubLLM(raw_nested), max_output_tokens=1024, temperature=0.5, strip_prefix=True)
    lbw_mod.write_json(tmp_path / "generations" / "direct" / "lbw_000.json", g_short)
    lbw_mod.write_json(tmp_path / "generations" / "direct" / "lbw_001.json", g_long)
    lbw_sum = lbw_mod.summarize_system([item_short, item_long], tmp_path, "direct")
    assert lbw_sum["bins"]["[0,500)"]["prefix_emit_rate"] == 0.0
    assert lbw_sum["bins"]["[4k,20k)"]["prefix_emit_rate"] == 100.0
    assert lbw_sum["bins"]["[4k,20k)"]["prefix_valid_json_count"] == 1
    assert lbw_sum["bins"]["Overall"]["prefix_emit_rate"] == 50.0

    lgb_mod = _load_script_module("run_lgb_tel", "run_longgenbench.py")
    lgb_raw = '<contract>\n{"note": "ignore </contract> inside", "total_units": 2}\n</contract>\n\n#*#Week 1:\nAlpha.\n#*#Week 2:\nBeta.'
    monkeypatch.setattr(lgb_mod.OpenAICompatibleClient, "from_env", classmethod(lambda cls, prefix: _StubLLM(lgb_raw)))
    lgb_dataset = [
        {
            "type": "Week",
            "number": 2,
            "prompt": "Write 2 weeks separated by #*#Week N:.",
            "checks_once": [],
            "checks_range": [],
            "checks_periodic": [],
        }
    ]
    lgb_args = SimpleNamespace(
        run_dir=str(tmp_path / "lgb_run"),
        direct_max_output_tokens=1024,
        strip_contract_prefix=True,
        continue_on_error=False,
    )
    status = lgb_mod.generate_one(lgb_args, lgb_dataset, "direct", 0)
    assert status == "completed"
    lgb_saved = json.loads((tmp_path / "lgb_run" / "generations" / "direct" / "0000_week.json").read_text(encoding="utf-8"))
    assert lgb_saved["final_text"].startswith("#*#Week 1:")
    assert [s["index"] for s in lgb_saved["segments"]] == [1, 2]
    assert lgb_saved["metadata"]["has_contract_prefix"] is True
    assert lgb_saved["metadata"]["stripped_contract_prefix"] is True
    assert lgb_saved["metadata"]["contract_prefix_valid_json"] is True
    assert "ignore </contract> inside" in str(lgb_saved["metadata"]["contract_prefix"])


def test_sample_loss_weighting_and_vllm_created_timestamp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect
    import io

    train_mod = _load_script_module("train_sft_lora_sample_lw", "train_sft_lora.py")
    parser = train_mod.build_parser()

    args_tok = parser.parse_args(
        ["--model-name-or-path", "/tmp/m", "--output-dir", str(tmp_path / "out"), "--train-jsonl", str(tmp_path / "t.jsonl")]
    )
    assert args_tok.loss_weighting == "token"

    args_samp = parser.parse_args(
        [
            "--model-name-or-path", "/tmp/m",
            "--output-dir", str(tmp_path / "out"),
            "--train-jsonl", str(tmp_path / "t.jsonl"),
            "--loss-weighting", "sample",
        ]
    )
    assert args_samp.loss_weighting == "sample"

    ta_params = {"eval_strategy", "warmup_ratio", "prediction_loss_only", "average_tokens_across_devices"}
    ta_tok, _, _ = train_mod.build_training_arguments_kwargs(
        args_tok,
        ta_params=ta_params,
        out_dir=tmp_path / "out",
        num_train_examples=100,
        has_val=True,
        world_size=8,
        cuda_available=False,
    )
    ta_samp, _, _ = train_mod.build_training_arguments_kwargs(
        args_samp,
        ta_params=ta_params,
        out_dir=tmp_path / "out",
        num_train_examples=100,
        has_val=True,
        world_size=8,
        cuda_available=False,
    )
    assert "average_tokens_across_devices" not in ta_tok
    assert ta_samp["average_tokens_across_devices"] is False

    # Verify hook forwards loss_weighting='sample' and strips num_items_in_batch
    class _FakeTensor:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self.shape = shape
            self.ndim = len(shape)

        def detach(self) -> "_FakeTensor":
            return self

        def __getitem__(self, item: Any) -> "_FakeTensor":
            return _FakeTensor((self.shape[0], 1, self.shape[2]))

    class _FakeLMHead:
        def __init__(self) -> None:
            self.hooks: list[Any] = []

        def register_forward_pre_hook(self, fn: Any) -> Any:
            self.hooks.append(fn)
            return SimpleNamespace(remove=lambda: self.hooks.remove(fn))

        def __call__(self, h: Any) -> Any:
            for fn in list(self.hooks):
                h = fn(self, (h,))[0]
            return _FakeTensor((h.shape[0], h.shape[1], 16))

    class _FakeModel:
        def __init__(self) -> None:
            self.lm_head = _FakeLMHead()

        def get_output_embeddings(self) -> _FakeLMHead:
            return self.lm_head

        def forward(self, input_ids: Any = None, labels: Any = None, **kwargs: Any) -> Any:
            logits = self.lm_head(_FakeTensor((1, input_ids.shape[1], 32)))
            return SimpleNamespace(loss=None, logits=logits)

    fm = _FakeModel()
    train_mod.enable_chunked_ce_loss(fm, chunk_size=128, loss_weighting="sample")
    seen: dict[str, Any] = {}

    def _capture_loss(h, labels, lm_head, *, chunk_size=2048, num_items_in_batch=None, loss_weighting="token"):
        seen["num_items_in_batch"] = num_items_in_batch
        seen["loss_weighting"] = loss_weighting
        return 0.42

    monkeypatch.setattr(train_mod, "chunked_causal_lm_loss", _capture_loss)
    out = fm.forward(input_ids=_FakeTensor((1, 64)), labels=_FakeTensor((1, 64)), num_items_in_batch=99999)
    assert out.loss == 0.42
    assert seen == {"num_items_in_batch": None, "loss_weighting": "sample"}

    run_src = inspect.getsource(train_mod.run_train)
    assert "trainer.model_accepts_loss_kwargs = False" in run_src

    # Dynamic vLLM /v1/models `created` timestamp on a locally weight-attested checkpoint MUST NOT false-alarm
    ifeval_mod = _load_script_module("run_ifeval_dynamic_created", "run_ifeval.py")
    ckpt_same = tmp_path / "ckpt_same"
    ckpt_same.mkdir()
    (ckpt_same / "model.safetensors").write_bytes(b"real-weight-bytes-same")

    in_jsonl = tmp_path / "if_dyn.jsonl"
    in_jsonl.write_text(
        json.dumps({"key": 1, "prompt": "Say hi.", "instruction_id_list": ["x"], "kwargs": [{}]}) + "\n",
        encoding="utf-8",
    )
    tick = {"created": 1700000100}

    class _Resp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self) -> "_Resp":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    def _urlopen_dynamic_created(req, timeout=3.0, context=None):
        tick["created"] += 7  # simulates vLLM returning int(time.time()) freshly on every GET /v1/models
        return _Resp({"data": [{"id": str(ckpt_same), "root": str(ckpt_same), "created": tick["created"], "owned_by": "vllm"}]})

    monkeypatch.setattr(ifeval_mod.urllib.request, "urlopen", _urlopen_dynamic_created)
    monkeypatch.setattr(ifeval_mod.OpenAICompatibleClient, "complete", lambda self, prompt, **kw: "Hi!")
    monkeypatch.setattr(ifeval_mod, "score_with_official_ifeval", lambda **kw: {"scorer_backend": "stub"})
    monkeypatch.setenv("DYN_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("DYN_API_KEY", "local")
    monkeypatch.setenv("DYN_MODEL", str(ckpt_same))
    monkeypatch.setenv("DYN_WIRE_API", "chat")

    out_dir = tmp_path / "dyn_run"
    ifeval_mod.run(
        ifeval_mod.build_parser().parse_args(
            ["--input-jsonl", str(in_jsonl), "--out-dir", str(out_dir), "--env-prefix", "DYN", "--model-path", str(ckpt_same)]
        )
    )
    summ = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summ["provenance_verified"] is True
    assert summ["completed"] == 1


def test_sample_loss_weighting_asymmetric_short_long_torch() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    import torch.nn.functional as F

    train_mod = _load_script_module("train_sft_lora_sample_torch", "train_sft_lora.py")
    torch.manual_seed(13)

    hidden = torch.randn(2, 11, 16, requires_grad=True)
    lm_head = nn.Linear(16, 29, bias=False)
    lm_head.weight.requires_grad_(False)

    # Asymmetric batch: seq 0 has only 2 valid supervised tokens; seq 1 has 8 valid supervised tokens!
    labels = torch.full((2, 11), -100, dtype=torch.long)
    labels[0, 9:11] = torch.randint(0, 29, (2,))
    labels[1, 3:11] = torch.randint(0, 29, (8,))

    # Exact reference: 0.5 * mean_CE(seq 0) + 0.5 * mean_CE(seq 1)
    hidden_ref = hidden.detach().clone().requires_grad_(True)
    logits_ref = lm_head(hidden_ref).float()
    loss_seq0 = F.cross_entropy(logits_ref[0, :-1], labels[0, 1:], ignore_index=-100, reduction="mean")
    loss_seq1 = F.cross_entropy(logits_ref[1, :-1], labels[1, 1:], ignore_index=-100, reduction="mean")
    ref_sample_loss = 0.5 * (loss_seq0 + loss_seq1)
    ref_sample_loss.backward()

    # Chunked sample-weighted loss (chunk_size=3 splits seq 1 across multiple chunks)
    chk_sample_loss = train_mod.chunked_causal_lm_loss(
        hidden,
        labels,
        lm_head,
        chunk_size=3,
        num_items_in_batch=torch.tensor(999),  # MUST be ignored under sample weighting
        loss_weighting="sample",
    )
    chk_sample_loss.backward()

    assert torch.allclose(chk_sample_loss, ref_sample_loss, atol=1e-5, rtol=1e-5)
    assert torch.allclose(hidden.grad, hidden_ref.grad, atol=1e-5, rtol=1e-5)

    # Verify it strictly differs from token-weighted loss (2:8 vs 5:5 ratio)
    with torch.no_grad():
        tok_loss = train_mod.chunked_causal_lm_loss(hidden.detach(), labels, lm_head, chunk_size=3, loss_weighting="token")
    assert not torch.allclose(chk_sample_loss.detach(), tok_loss, atol=1e-4)






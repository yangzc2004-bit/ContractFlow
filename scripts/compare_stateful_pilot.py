from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from learnbyai_research.io_utils import read_json
from learnbyai_research.longgenbench import (
    load_dataset,
    select_balanced_count,
    select_balanced_indices,
    task_from_dataset_item,
    task_id,
)
from learnbyai_research.longgenbench_official_eval import summarize_official


STAGES = ("compile", "draft", "review", "repair", "state_commit")


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def select_indices(
    dataset: list[dict[str, Any]],
    *,
    run_all: bool,
    per_type: int | None,
    num_tasks: int | None,
    indices: list[int] | None,
) -> list[int]:
    if run_all:
        return list(range(len(dataset)))
    if indices is not None:
        return list(indices)
    if num_tasks is not None:
        return select_balanced_count(dataset, num_tasks)
    if per_type is not None:
        return select_balanced_indices(dataset, per_type)
    raise ValueError("one of --all, --per-type, --num-tasks, or --indices is required")


def _history_total_tokens(gen: dict[str, Any]) -> int:
    hist = gen.get("metadata", {}).get("completion_history", [])
    total = 0
    for item in hist:
        p = int(item.get("prompt_tokens") or 0)
        c = int(item.get("completion_tokens") or 0)
        total += int(item.get("total_tokens") or (p + c))
    return total


def _resolve_run_dir(
    system: str,
    primary_dir: Path,
    baseline_dir: Path | None,
    tid: str,
) -> Path:
    if (primary_dir / "generations" / system / f"{tid}.json").exists():
        return primary_dir
    if baseline_dir and (baseline_dir / "generations" / system / f"{tid}.json").exists():
        return baseline_dir
    return primary_dir


def _collect_system_bundle(
    system: str,
    dataset: list[dict[str, Any]],
    indices: list[int],
    primary_dir: Path,
    baseline_dir: Path | None,
) -> dict[str, Any]:
    gens: dict[int, dict[str, Any]] = {}
    evals: dict[int, dict[str, Any]] = {}
    failures = 0
    for idx in indices:
        task = task_from_dataset_item(idx, dataset[idx])
        tid = task_id(task)
        rdir = _resolve_run_dir(system, primary_dir, baseline_dir, tid)
        gpath = rdir / "generations" / system / f"{tid}.json"
        epath = rdir / "evaluations" / "official" / system / f"{tid}.json"
        errpath = rdir / "errors" / system / f"{tid}.json"
        if gpath.exists():
            gens[idx] = read_json(gpath)
        elif errpath.exists():
            failures += 1
        if epath.exists():
            evals[idx] = read_json(epath)
    return {"generations": gens, "evaluations": evals, "failures": failures}


def _fmt_summary_row(
    label: str,
    scope: str,
    eval_rows: list[dict[str, Any]],
    gens: list[dict[str, Any]],
    failures: int,
) -> str:
    if not eval_rows:
        return f"| {label} | {scope} | N/A | N/A | N/A | N/A | {failures} | N/A | N/A |"
    st = summarize_official(eval_rows, model_name=label)
    yes_total = sum(st["yes_counts"].values())
    chk_total = sum(st["total_check_counts"].values())
    toks = sum(_history_total_tokens(g) for g in gens)
    elapsed = sum(float(g.get("metadata", {}).get("elapsed_seconds") or 0.0) for g in gens)
    avg_sec = elapsed / len(gens) if gens else 0.0
    return (
        f"| `{label}` | {scope} ({len(eval_rows)}) | {st['Completion Rate']:.2f}% | "
        f"{st['Strict Accuracy Once'] * 100:.2f}% / {st['Strict Accuracy Range'] * 100:.2f}% / {st['Strict Accuracy Periodic'] * 100:.2f}% | "
        f"{st['Strict Average Accuracy'] * 100:.2f}% | "
        f"**{st['Ratio Yes/Checks'] * 100:.2f}%** ({yes_total}/{chk_total}) | "
        f"{failures} | {toks:,} | {avg_sec:.1f}s |"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare ContractFlow v2 vs. StateLedger v2 pilot accuracy, stage tokens, and ledger behavior."
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument(
        "--baseline-run-dir",
        default=None,
        help="Optional existing run directory containing baseline v2_contractflow generations/evaluations.",
    )
    parser.add_argument(
        "--systems",
        nargs="+",
        default=["v2_contractflow", "v2_state_ledger"],
    )
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--all", action="store_true")
    selection.add_argument("--per-type", type=positive_int)
    selection.add_argument("--num-tasks", type=positive_int)
    selection.add_argument("--indices", nargs="+", type=int)
    args = parser.parse_args()

    dataset = load_dataset(args.dataset)
    indices = select_indices(
        dataset,
        run_all=bool(args.all),
        per_type=args.per_type,
        num_tasks=args.num_tasks,
        indices=args.indices,
    )
    primary_dir = Path(args.run_dir)
    baseline_dir = Path(args.baseline_run_dir) if args.baseline_run_dir else None

    bundles = {
        sys_name: _collect_system_bundle(sys_name, dataset, indices, primary_dir, baseline_dir)
        for sys_name in args.systems
    }

    print(f"# Stateful ContractFlow Pilot Report ({len(indices)} tasks: indices={indices})\n")
    print("## 1. Accuracy, Completion & Compute Summary\n")
    print("| System | Scope | CR | Strict Once / Range / Periodic | Strict Avg | Yes/Checks | Fail | Total Tokens | Avg Time/Task |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for sys_name in args.systems:
        b = bundles[sys_name]
        all_evals = [b["evaluations"][i] for i in indices if i in b["evaluations"]]
        all_gens = [b["generations"][i] for i in indices if i in b["generations"]]
        nb_indices = [i for i in indices if str(dataset[i].get("type", "")) != "Block"]
        nb_evals = [b["evaluations"][i] for i in nb_indices if i in b["evaluations"]]
        nb_gens = [b["generations"][i] for i in nb_indices if i in b["generations"]]
        print(_fmt_summary_row(sys_name, "All", all_evals, all_gens, b["failures"]))
        print(_fmt_summary_row(sys_name, "Non-Block", nb_evals, nb_gens, 0))

    print("\n## 2. Stage-Level Token & Call Anatomy\n")
    print("| System | Compile Tok (Calls) | Draft Tok (Calls) | Review Tok (Calls) | Repair Tok (Calls) | State Commit Tok (Calls) | Reviews Failed / Checked |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for sys_name in args.systems:
        gens = list(bundles[sys_name]["generations"].values())
        if not gens:
            continue
        stage_toks = {s: 0 for s in STAGES}
        stage_calls = {s: 0 for s in STAGES}
        has_breakdown = False
        rev_checked = 0
        rev_failed = 0
        for g in gens:
            meta = g.get("metadata", {})
            rev_res = meta.get("review_results", [])
            rev_checked += len(rev_res)
            rev_failed += sum(1 for r in rev_res if not r.get("passed", True))
            bd = meta.get("stage_token_breakdown")
            if isinstance(bd, dict):
                has_breakdown = True
                for s in STAGES:
                    stage_toks[s] += int(bd.get(s, {}).get("total_tokens") or 0)
                    stage_calls[s] += int(bd.get(s, {}).get("calls") or 0)
        if has_breakdown:
            cells = [f"{stage_toks[s]:,} ({stage_calls[s]})" for s in STAGES]
        else:
            tot = sum(_history_total_tokens(g) for g in gens)
            tot_c = sum(len(g.get("metadata", {}).get("completion_history", [])) for g in gens)
            cells = [f"(combined {tot:,} / {tot_c} calls)", "-", "-", "-", "-"]
        print(f"| `{sys_name}` | " + " | ".join(cells) + f" | {rev_failed} / {rev_checked} |")

    for sys_name in args.systems:
        gens_by_idx = bundles[sys_name]["generations"]
        stateful_gens = {
            i: g for i, g in gens_by_idx.items()
            if isinstance(g.get("state_ledger"), dict) and g.get("metadata", {}).get("use_state_ledger")
        }
        if not stateful_gens:
            continue
        print(f"\n## 3. State Ledger Telemetry (`{sys_name}`)\n")
        print("| Task ID | Type | Units | Constrained Units | Windows Committed (Non-Empty) | Ledger Entries (Active / Rev / Dep) | Sample Entry |")
        print("| --- | --- | --- | --- | --- | --- | --- |")
        for i in sorted(stateful_gens):
            g = stateful_gens[i]
            task = task_from_dataset_item(i, dataset[i])
            meta = g.get("metadata", {})
            commits = meta.get("state_commit_records", [])
            non_empty = sum(
                1 for c in commits
                if (c.get("added", 0) + c.get("revised", 0) + c.get("deprecated", 0)) > 0
            )
            entries = g.get("state_ledger", {}).get("entries", [])
            act = sum(1 for e in entries if e.get("status") == "active")
            rev = sum(1 for e in entries if e.get("history"))
            dep = sum(1 for e in entries if e.get("status") == "deprecated")
            sample = entries[0].get("statement", "")[:72] if entries else "(empty)"
            sample = sample.replace("|", "/")
            print(
                f"| `{task_id(task)}` | {task.segment_type} | {task.segment_count} | "
                f"{meta.get('constrained_unit_count', 0)} | {len(commits)} ({non_empty}) | "
                f"{len(entries)} ({act} / {rev} / {dep}) | {sample} |"
            )

    if len(args.systems) >= 2:
        base_sys, cand_sys = args.systems[0], args.systems[1]
        b_evals = bundles[base_sys]["evaluations"]
        c_evals = bundles[cand_sys]["evaluations"]
        shared = [i for i in indices if i in b_evals and i in c_evals]
        if shared:
            gains = 0
            losses = 0
            both_yes = 0
            both_no = 0
            for i in shared:
                item = dataset[i]
                be = b_evals[i]
                ce = c_evals[i]
                for cat in ("once", "range", "periodic"):
                    checks = item.get(f"checks_{cat}", {}) or {}
                    br = be.get(f"results_{cat}", {}) or {}
                    cr = ce.get(f"results_{cat}", {}) or {}
                    for key in checks:
                        bv = br.get(str(key)) == "yes" or br.get(key) == "yes"
                        cv = cr.get(str(key)) == "yes" or cr.get(key) == "yes"
                        if bv and cv:
                            both_yes += 1
                        elif not bv and cv:
                            gains += 1
                        elif bv and not cv:
                            losses += 1
                        else:
                            both_no += 1
            print(f"\n## 4. Check-Level Head-to-Head Diff (`{cand_sys}` vs. `{base_sys}` across {len(shared)} shared tasks)\n")
            print(
                f"- **Both Yes**: {both_yes} | **Gained (`No -> Yes`)**: +{gains} | "
                f"**Lost (`Yes -> No`)**: -{losses} | **Net Yes Delta**: **{gains - losses:+d}** | **Both No**: {both_no}"
            )


if __name__ == "__main__":
    main()

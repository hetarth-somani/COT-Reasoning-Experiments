"""Command-line entrypoint: one subcommand per pipeline step.

    python -m cot_reasoning.cli collect        --model smoke --limit 2
    python -m cot_reasoning.cli classify       --model smoke
    python -m cot_reasoning.cli label-validate --model smoke
    python -m cot_reasoning.cli patch          --model smoke
    python -m cot_reasoning.cli per-layer      --model smoke
    python -m cot_reasoning.cli occurrence     --model smoke
    python -m cot_reasoning.cli align-bench    --model smoke
    python -m cot_reasoning.cli metrics        --model smoke
    python -m cot_reasoning.cli text-replace   --model smoke
    python -m cot_reasoning.cli cross-model
    python -m cot_reasoning.cli report
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .data import (
    build_pairs,
    load_gsm8k,
    load_jsonl,
    load_model,
    load_tokenizer,
    pair_stats,
    read_pairs,
    save_jsonl,
)
from .metrics import commitment_point
from .patching import (
    filter_soft_failures,
    highest_signal_stage,
    run_alignment_bench,
    run_label_validation,
    run_null_control,
    run_occurrence,
    run_per_layer,
    run_sentence_replacement,
    run_stage_patching,
    self_patch_check,
)
from .stages import (
    DEFAULT_COMPUTATION_REGEX,
    DEFAULT_PRECEDENCE,
    DEFAULT_TRANSITION_LEXICON,
    classify_with_tokenizer,
)


# ---------------------------------------------------------------------------
# Config / path helpers
# ---------------------------------------------------------------------------
def load_config(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"config not found: {p}")
    try:
        from omegaconf import OmegaConf

        return OmegaConf.to_container(OmegaConf.load(str(p)), resolve=True)
    except ImportError:
        import yaml

        with p.open("r", encoding="utf-8") as fh:
            return yaml.safe_load(fh)


def _paths(cfg: dict) -> tuple[Path, Path, Path]:
    paths = cfg.get("paths", {}) or {}
    root = Path(paths.get("data_root", "data"))
    pairs = Path(paths.get("pairs", root / "pairs"))
    results = Path(paths.get("results", root / "results"))
    pairs.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    return root, pairs, results


def _read_kept_pairs(pairs_dir: Path):
    return [p for p in read_pairs(pairs_dir / "pairs.jsonl") if not p.is_excluded]


def _stage_kwargs(cfg: dict):
    sc = cfg.get("stages", {}) or {}
    return (
        tuple(sc.get("transition_lexicon", DEFAULT_TRANSITION_LEXICON)),
        sc.get("computation_regex", DEFAULT_COMPUTATION_REGEX),
        tuple(sc.get("precedence", DEFAULT_PRECEDENCE)),
    )


def _write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def cmd_collect(cfg: dict, model_key: str, limit: int | None) -> None:
    _, pairs_dir, results_dir = _paths(cfg)
    problems = load_gsm8k(cfg)
    model, tokenizer, spec = load_model(cfg, model_key)
    records = build_pairs(cfg, model, tokenizer, problems, out_dir=pairs_dir, limit=limit)
    stats = pair_stats(records)
    _write_json(stats, pairs_dir / "stats.json")
    _write_json(stats, results_dir / "stats.json")  # report/ reads from results/
    print(f"[collect] model={spec['hf_id']} records={len(records)} kept={stats['final_pairs']}")
    print(json.dumps(stats, indent=2))


def cmd_classify(cfg: dict, model_key: str, limit: int | None) -> None:
    _, pairs_dir, results_dir = _paths(cfg)
    pairs = _read_kept_pairs(pairs_dir)
    if limit:
        pairs = pairs[:limit]
    tokenizer = load_tokenizer(cfg, model_key)
    lexicon, comp_re, prec = _stage_kwargs(cfg)
    out = []
    for pair in pairs:
        full = pair.prompt + pair.wrong_trace
        enc = classify_with_tokenizer(full, len(pair.prompt), tokenizer, lexicon, comp_re, prec)
        out.append(
            {
                "id": pair.id,
                "n_trace_tokens": len(enc.trace_positions),
                "stage_counts": enc.stage_counts(),
                "labels": enc.labels,
            }
        )
    save_jsonl(out, results_dir / "stages.jsonl")
    print(f"[classify] wrote {len(out)} stage records")


def cmd_label_validate(cfg: dict, model_key: str, limit: int | None) -> None:
    _, pairs_dir, results_dir = _paths(cfg)
    pairs = _read_kept_pairs(pairs_dir)
    model, tokenizer, _spec = load_model(cfg, model_key)
    out = run_label_validation(model, tokenizer, pairs, cfg, limit=limit)
    save_jsonl(out, results_dir / "label_validation.jsonl")
    print(f"[label-validate] {len(out)} pairs; mean ARI="
          f"{(sum(r['ari'] for r in out) / len(out)) if out else float('nan'):.4f}")


def cmd_patch(cfg: dict, model_key: str, limit: int | None) -> None:
    _, pairs_dir, results_dir = _paths(cfg)
    pairs = _read_kept_pairs(pairs_dir)
    if limit:
        pairs = pairs[:limit]
    model, tokenizer, spec = load_model(cfg, model_key)
    kept, dropped = filter_soft_failures(model, tokenizer, pairs, cfg)
    save_jsonl([p.to_json() for p in kept], results_dir / "pairs_filtered.jsonl")
    save_jsonl(dropped, results_dir / "excluded_soft_failures.jsonl")
    print(f"[patch] model={spec['hf_id']} kept={len(kept)} soft-failure-dropped={len(dropped)}")
    if cfg.get("patching", {}).get("self_patch_check", True) and kept:
        full = kept[0].prompt + kept[0].correct_trace
        check = self_patch_check(model, tokenizer, full, len(kept[0].prompt), cfg)
        print("[patch] self-patch check:", json.dumps(check, default=str))
    out = run_stage_patching(model, tokenizer, kept, cfg)
    save_jsonl(out, results_dir / "stage.jsonl")
    print(f"[patch] wrote {len(out)} stage-patching records")


def cmd_per_layer(cfg: dict, model_key: str, limit: int | None) -> None:
    _, pairs_dir, results_dir = _paths(cfg)
    pairs = _read_kept_pairs(pairs_dir)
    model, tokenizer, _spec = load_model(cfg, model_key)
    stage_results = None
    stage_path = results_dir / "stage.jsonl"
    if stage_path.exists():
        stage_results = load_jsonl(stage_path)
    stage = highest_signal_stage(stage_results or [])
    out = run_per_layer(model, tokenizer, pairs, cfg, stage=stage,
                        stage_results=stage_results, limit=limit)
    save_jsonl(out, results_dir / "per_layer.jsonl")
    print(f"[per-layer] stage={stage} records={len(out)}")


def cmd_occurrence(cfg: dict, model_key: str, limit: int | None) -> None:
    _, pairs_dir, results_dir = _paths(cfg)
    pairs = _read_kept_pairs(pairs_dir)
    model, tokenizer, _spec = load_model(cfg, model_key)
    out = run_occurrence(model, tokenizer, pairs, cfg, limit=limit)
    save_jsonl(out, results_dir / "occurrence.jsonl")
    print(f"[occurrence] records={len(out)}")


def cmd_align_bench(cfg: dict, model_key: str, limit: int | None) -> None:
    _, pairs_dir, results_dir = _paths(cfg)
    pairs = _read_kept_pairs(pairs_dir)
    model, tokenizer, _spec = load_model(cfg, model_key)
    out = run_alignment_bench(model, tokenizer, pairs, cfg, limit=limit)
    save_jsonl(out, results_dir / "alignment.jsonl")
    print(f"[align-bench] records={len(out)}")


def cmd_text_replace(cfg: dict, model_key: str, limit: int | None) -> None:
    _, pairs_dir, results_dir = _paths(cfg)
    pairs = _read_kept_pairs(pairs_dir)
    model, tokenizer, _spec = load_model(cfg, model_key)
    out = run_sentence_replacement(model, tokenizer, pairs, cfg, limit=limit)
    save_jsonl(out, results_dir / "sentence.jsonl")
    print(f"[text-replace] records={len(out)}")


def cmd_null_control(cfg: dict, model_key: str, limit: int | None) -> None:
    _, pairs_dir, results_dir = _paths(cfg)
    pairs = _read_kept_pairs(pairs_dir)
    model, tokenizer, _spec = load_model(cfg, model_key)
    identity = run_null_control(model, tokenizer, pairs, cfg, mode="identity", limit=limit)
    other = run_null_control(model, tokenizer, pairs, cfg, mode="other", limit=limit)
    save_jsonl(identity, results_dir / "null_identity.jsonl")
    save_jsonl(other, results_dir / "null_other.jsonl")
    print(f"[null-control] identity={len(identity)} other={len(other)}")


def cmd_metrics(cfg: dict, model_key: str, limit: int | None) -> None:
    from .report import aggregate_stages

    _, _pairs_dir, results_dir = _paths(cfg)
    stage_path = results_dir / "stage.jsonl"
    if not stage_path.exists():
        raise FileNotFoundError(f"{stage_path} not found; run `patch` first")
    stage = load_jsonl(stage_path)
    rows = aggregate_stages(stage, cfg)
    metrics_cfg = cfg.get("metrics", {}) or {}
    eps_fr = float(metrics_cfg.get("eps_fr", 0.05))
    eps_ld = float(metrics_cfg.get("eps_ld", 1.0))
    fr = {r["stage"]: r["flip_rate"] for r in rows}
    dld = {r["stage"]: r["dld"] for r in rows}
    s_star = commitment_point(fr, dld, eps_fr, eps_ld,
                              metrics_cfg.get("stage_order", ("setup", "computation", "transition", "conclusion")))
    payload = {
        "stages": rows,
        "commitment_point": s_star,
        "eps_fr": eps_fr,
        "eps_ld": eps_ld,
    }
    _write_json(payload, results_dir / "metrics.json")
    print(f"[metrics] commitment point S* = {s_star}")
    print(json.dumps(payload, indent=2, default=str))


def cmd_cross_model(cfg: dict, model_key: str, limit: int | None) -> None:
    _, pairs_dir, results_dir = _paths(cfg)
    problems = load_gsm8k(cfg)
    if limit:
        problems = problems[:limit]
    cross_dir = results_dir / "cross_model"
    cross_dir.mkdir(parents=True, exist_ok=True)
    for spec in cfg["models"]["main"]:
        name = str(spec["hf_id"]).replace("/", "__")
        print(f"[cross-model] running {spec['hf_id']}")
        model, tokenizer, loaded = load_model(cfg, spec["hf_id"])
        model_pairs_dir = pairs_dir / f"cross_{name}"
        records = build_pairs(cfg, model, tokenizer, problems, out_dir=model_pairs_dir)
        kept = [r for r in records if not r.is_excluded]
        kept, _dropped = filter_soft_failures(model, tokenizer, kept, cfg)
        out = run_stage_patching(model, tokenizer, kept, cfg)
        save_jsonl(out, cross_dir / f"{name}.jsonl")
        print(f"[cross-model] wrote {len(out)} records for {loaded['hf_id']}")


def cmd_report(cfg: dict, model_key: str, limit: int | None) -> None:
    from .report import run_report

    _, _pairs_dir, results_dir = _paths(cfg)
    written = run_report(results_dir, results_dir / "report", cfg)
    print(f"[report] wrote {len(written)} artifacts:")
    for path in written:
        print(f"  - {path}")


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------
COMMANDS = {
    "collect": cmd_collect,
    "classify": cmd_classify,
    "label-validate": cmd_label_validate,
    "patch": cmd_patch,
    "per-layer": cmd_per_layer,
    "occurrence": cmd_occurrence,
    "align-bench": cmd_align_bench,
    "text-replace": cmd_text_replace,
    "null-control": cmd_null_control,
    "metrics": cmd_metrics,
    "cross-model": cmd_cross_model,
    "report": cmd_report,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cot-reasoning",
        description="COT-Reasoning — causal stage-wise CoT commitment-point pipeline.",
    )
    parser.add_argument("--config", default="config.yaml", help="path to config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in COMMANDS:
        sp = sub.add_parser(name)
        sp.add_argument("--model", default="smoke", help="model key or HF id")
        sp.add_argument("--limit", type=int, default=None, help="limit number of problems/pairs")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    handler = COMMANDS[args.command]
    handler(cfg, args.model, args.limit)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

"""Result aggregation, paper tables (1-8) and figures (1-6).

Consumes the per-pair JSONL artifacts produced by the pipeline and writes CSV +
LaTeX tables and PNG figures.  Every cell is computed from saved results; nothing
is invented.  pandas / matplotlib are imported lazily.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .data import load_jsonl, pair_stats
from .metrics import bootstrap_ci

STAGE_ORDER = ("setup", "computation", "transition", "conclusion")


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------
def _bootstrap_cfg(cfg: Mapping) -> tuple[int, float, int]:
    bs = (cfg.get("metrics", {}) or {}).get("bootstrap", {}) or {}
    return (
        int(bs.get("n_resamples", 1000)),
        float(bs.get("confidence", 0.95)),
        int(bs.get("seed", 42)),
    )


def aggregate_stages(
    stage_results: Sequence[dict], cfg: Mapping, stages: Sequence[str] = STAGE_ORDER
) -> list[dict]:
    """Mean flip rate and mean dLD per stage, each with a 95% bootstrap CI."""
    B, conf, seed = _bootstrap_cfg(cfg)
    rows: list[dict] = []
    for s in stages:
        flips: list[float] = []
        dlds: list[float] = []
        for r in stage_results:
            rec = (r.get("stages") or {}).get(s)
            if not rec:
                continue
            flips.append(1.0 if rec.get("flip") else 0.0)
            dlds.append(float(rec.get("dld", float("nan"))))
        fr = float(np.mean(flips)) if flips else float("nan")
        fr_lo, fr_hi = (
            bootstrap_ci(flips, np.mean, B, conf, seed) if flips else (np.nan, np.nan)
        )
        dld = float(np.mean(dlds)) if dlds else float("nan")
        dld_lo, dld_hi = (
            bootstrap_ci(dlds, np.mean, B, conf, seed) if dlds else (np.nan, np.nan)
        )
        rows.append(
            {
                "stage": s,
                "n": len(flips),
                "flip_rate": fr,
                "fr_lo": fr_lo,
                "fr_hi": fr_hi,
                "dld": dld,
                "dld_lo": dld_lo,
                "dld_hi": dld_hi,
            }
        )
    return rows


def aggregate_per_layer(per_layer: Sequence[dict]) -> list[dict]:
    by_layer: dict[int, list[float]] = {}
    for rec in per_layer:
        for row in rec.get("layers", []):
            by_layer.setdefault(int(row["layer"]), []).append(float(row["dld"]))
    return [
        {"layer": layer, "dld": float(np.mean(vals)), "n": len(vals)}
        for layer, vals in sorted(by_layer.items())
    ]


def aggregate_occurrence(occurrence: Sequence[dict]) -> list[dict]:
    buckets: dict[tuple[str, int], list[float]] = {}
    for rec in occurrence:
        for row in rec.get("occurrences", []):
            key = (row["stage"], int(row["occurrence"]))
            buckets.setdefault(key, []).append(float(row["dld"]))
    out = [
        {"stage": s, "occurrence": k, "dld": float(np.mean(v)), "n": len(v)}
        for (s, k), v in buckets.items()
    ]
    out.sort(key=lambda r: (STAGE_ORDER.index(r["stage"]) if r["stage"] in STAGE_ORDER else 99, r["occurrence"]))
    return out


def aggregate_alignment(alignment: Sequence[dict], kind: str) -> list[dict]:
    """dLD per stage under one alignment ``kind`` (proportional/dtw/step)."""
    stage_results: list[dict] = []
    for rec in alignment:
        kinds = rec.get("kinds", {})
        stage_results.append({"stages": kinds.get(kind) or {}})
    return aggregate_stages(stage_results, {"metrics": {"bootstrap": {"n_resamples": 1000}}},
                            stages=STAGE_ORDER)


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------
def _write_frame(df, out_dir: Path, name: str, caption: str = "", label: str = "") -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{name}.csv"
    df.to_csv(csv_path, index=False)
    try:
        latex = df.to_latex(
            index=False,
            escape=True,
            caption=caption or None,
            label=label or None,
        )
        (out_dir / f"{name}.tex").write_text(latex, encoding="utf-8")
    except Exception:  # pragma: no cover - optional LaTeX formatting
        pass
    return csv_path


def _jsonable(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def emit_tables(results: Mapping[str, Any], out_dir: str | Path, cfg: Mapping) -> list[Path]:
    """Write Tables 3-8 (and the model registry table) as CSV + LaTeX."""
    import pandas as pd

    out_dir = Path(out_dir)
    written: list[Path] = []

    # Table 3 — pair collection statistics
    stats = results.get("stats")
    if stats:
        df = pd.DataFrame([{k: _jsonable(v) for k, v in stats.items()}])
        written.append(_write_frame(df, out_dir, "table3_pair_stats", "Pair collection statistics", "tab:pairs"))

    # Table 4 / 5 — stage-wise flip rate and dLD
    stage = results.get("stage") or []
    rows = aggregate_stages(stage, cfg)
    if rows:
        df4 = pd.DataFrame(
            [
                {
                    "stage": r["stage"],
                    "n": r["n"],
                    "flip_rate": r["flip_rate"],
                    "ci95_low": r["fr_lo"],
                    "ci95_high": r["fr_hi"],
                }
                for r in rows
            ]
        )
        written.append(_write_frame(df4, out_dir, "table4_flip_rate", "Flip rate by patched stage", "tab:flip"))
        df5 = pd.DataFrame(
            [
                {
                    "stage": r["stage"],
                    "n": r["n"],
                    "dld": r["dld"],
                    "ci95_low": r["dld_lo"],
                    "ci95_high": r["dld_hi"],
                }
                for r in rows
            ]
        )
        written.append(_write_frame(df5, out_dir, "table5_delta_ld", "Logit-difference shift by patched stage", "tab:dld"))

    # Table 6 — cross-model
    cross = results.get("cross_model") or {}
    if cross:
        records = []
        for model_name, stage_list in cross.items():
            for r in aggregate_stages(stage_list, cfg):
                records.append(
                    {
                        "model": model_name,
                        "stage": r["stage"],
                        "flip_rate": r["flip_rate"],
                        "dld": r["dld"],
                        "dld_ci_low": r["dld_lo"],
                        "dld_ci_high": r["dld_hi"],
                        "n": r["n"],
                    }
                )
        written.append(_write_frame(pd.DataFrame(records), out_dir, "table6_cross_model", "Cross-model validation", "tab:cross"))

    # Table 7 — alignment benchmark
    alignment = results.get("alignment") or []
    if alignment:
        records = []
        for kind in ("proportional", "dtw", "step"):
            for r in aggregate_alignment(alignment, kind):
                records.append(
                    {
                        "alignment": kind,
                        "stage": r["stage"],
                        "dld": r["dld"],
                        "ci95_low": r["dld_lo"],
                        "ci95_high": r["dld_hi"],
                    }
                )
        written.append(_write_frame(pd.DataFrame(records), out_dir, "table7_alignment", "Stage-wise dLD under alignment schemes", "tab:align"))

    # Table 8 — residual patching vs sentence replacement
    sentence = results.get("sentence") or []
    if sentence:
        residual = {r["stage"]: r for r in aggregate_stages(stage, cfg)}
        text_rows: dict[str, dict] = {}
        for s in STAGE_ORDER:
            dlds, frs = [], []
            for rec in sentence:
                rec_s = (rec.get("stages") or {}).get(s)
                if not rec_s:
                    continue
                dlds.append(float(rec_s.get("dld", float("nan"))))
                frs.append(float(rec_s.get("flip_rate", float("nan"))))
            text_rows[s] = {
                "dld": float(np.nanmean(dlds)) if dlds else float("nan"),
                "flip_rate": float(np.nanmean(frs)) if frs else float("nan"),
            }
        records = []
        for s in STAGE_ORDER:
            res = residual.get(s, {})
            txt = text_rows.get(s, {})
            records.append(
                {
                    "stage": s,
                    "residual_dld": res.get("dld", float("nan")),
                    "residual_flip": res.get("flip_rate", float("nan")),
                    "sentence_dld": txt.get("dld", float("nan")),
                    "sentence_flip": txt.get("flip_rate", float("nan")),
                }
            )
        written.append(_write_frame(pd.DataFrame(records), out_dir, "table8_comparison", "Residual patching vs sentence replacement", "tab:compare"))

    return written


def _safe(rows, key, default=float("nan")) -> list[float]:
    return [float(r.get(key, default)) if r.get(key) is not None else default for r in rows]


def emit_figures(results: Mapping[str, Any], out_dir: str | Path, cfg: Mapping) -> list[Path]:
    """Write Figures 1-6 as PNG (matplotlib Agg backend)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    stage = results.get("stage") or []
    rows = aggregate_stages(stage, cfg)
    stages = [r["stage"] for r in rows]

    def _bar(values, lo, hi, title, ylabel, name):
        vals = np.asarray(values, dtype=float)
        lo_arr = np.asarray([max(0.0, v - l) for v, l in zip(vals, lo)], dtype=float)
        hi_arr = np.asarray([max(0.0, h - v) for v, h in zip(vals, hi)], dtype=float)
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        x = np.arange(len(stages))
        ax.bar(x, vals, color="#4C72B0")
        ax.errorbar(x, vals, yerr=[lo_arr, hi_arr], fmt="none", ecolor="black", capsize=4)
        ax.set_xticks(x)
        ax.set_xticklabels(stages)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        fig.tight_layout()
        path = out_dir / name
        fig.savefig(path, dpi=200)
        plt.close(fig)
        return path

    if rows:
        written.append(
            _bar(_safe(rows, "flip_rate"), _safe(rows, "fr_lo"), _safe(rows, "fr_hi"),
                 "Flip rate by patched stage", "Flip rate", "figure1_flip_rate.png")
        )
        written.append(
            _bar(_safe(rows, "dld"), _safe(rows, "dld_lo"), _safe(rows, "dld_hi"),
                 "Logit-difference shift by patched stage", "Δld", "figure2_delta_ld.png")
        )

    # Figure 3 — per-layer
    per_layer = results.get("per_layer") or []
    if per_layer:
        agg = aggregate_per_layer(per_layer)
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.plot([r["layer"] for r in agg], [r["dld"] for r in agg], marker="o")
        ax.set_xlabel("layer (1-based)")
        ax.set_ylabel("Δld")
        ax.set_title("Per-layer patching signal (highest-signal stage)")
        fig.tight_layout()
        path = out_dir / "figure3_per_layer.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        written.append(path)

    # Figure 4 — cross-model
    cross = results.get("cross_model") or {}
    if cross:
        fig, ax = plt.subplots(figsize=(7, 4.2))
        width = 0.8 / max(len(cross), 1)
        for i, (model_name, stage_list) in enumerate(cross.items()):
            agg = {r["stage"]: r["dld"] for r in aggregate_stages(stage_list, cfg)}
            xs = np.arange(len(stages)) + i * width
            ax.bar(xs, [agg.get(s, np.nan) for s in stages], width=width, label=model_name)
        ax.set_xticks(np.arange(len(stages)) + width * (len(cross) - 1) / 2)
        ax.set_xticklabels(stages)
        ax.set_ylabel("Δld")
        ax.set_title("Cross-model stage-wise Δld")
        ax.legend(fontsize=7)
        fig.tight_layout()
        path = out_dir / "figure4_cross_model.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        written.append(path)

    # Figure 5 — label validation
    lab = results.get("label_validation") or []
    if lab:
        aris = [r.get("ari", float("nan")) for r in lab]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist([a for a in aris if not np.isnan(a)], bins=10, color="#55A868")
        ax.set_xlabel("adjusted Rand index (surface vs. clustering)")
        ax.set_ylabel("pairs")
        ax.set_title("Stage-label validation")
        fig.tight_layout()
        path = out_dir / "figure5_label_validation.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        written.append(path)

    # Figure 6 — occurrence-indexed
    occ = results.get("occurrence") or []
    if occ:
        agg = aggregate_occurrence(occ)
        fig, ax = plt.subplots(figsize=(7, 4.2))
        labels = [f"{r['stage']}-{r['occurrence']}" for r in agg]
        ax.bar(np.arange(len(labels)), [r["dld"] for r in agg], color="#C44E52")
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("Δld")
        ax.set_title("Occurrence-indexed patching")
        fig.tight_layout()
        path = out_dir / "figure6_occurrence.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        written.append(path)

    return written


# ---------------------------------------------------------------------------
# Loading + top-level report driver
# ---------------------------------------------------------------------------
def _load_optional(path: Path):
    if not path.exists():
        return None
    return load_jsonl(path)


def load_results(results_dir: str | Path) -> dict:
    base = Path(results_dir)
    out: dict = {}
    stats_path = base / "stats.json"
    if stats_path.exists():
        out["stats"] = json.loads(stats_path.read_text(encoding="utf-8"))
    for name, key in [
        ("stage", "stage"),
        ("per_layer", "per_layer"),
        ("occurrence", "occurrence"),
        ("alignment", "alignment"),
        ("label_validation", "label_validation"),
        ("sentence", "sentence"),
    ]:
        data = _load_optional(base / f"{name}.jsonl")
        if data is not None:
            out[key] = data
    cross_dir = base / "cross_model"
    if cross_dir.exists():
        cross = {}
        for f in sorted(cross_dir.glob("*.jsonl")):
            cross[f.stem] = load_jsonl(f)
        if cross:
            out["cross_model"] = cross
    return out


def run_report(results_dir: str | Path, out_dir: str | Path, cfg: Mapping) -> list[Path]:
    results = load_results(results_dir)
    written = emit_tables(results, Path(out_dir), cfg)
    written += emit_figures(results, out_dir, cfg)
    return written

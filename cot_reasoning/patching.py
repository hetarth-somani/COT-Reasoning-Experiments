"""Residual-stream activation patching for CoT commitment-point experiments.

Design
------
* ``h^(l)`` is defined as the **post-block residual stream** of decoder layer
  ``l`` (0-based, ``l = 0 .. L-1``), i.e. the tuple element ``output[0]`` of
  ``model.model.layers[l]``.  The report's "all layers simultaneously" maps to
  patching every one of these L states.  The report numbers layers 1..L; tables
  emit ``layer_id = l + 1``.
* Two intervention backends exist conceptually; the implemented (and default)
  backend is raw PyTorch ``register_forward_hook`` interception, which is the
  exact operation nnsight's intervention graph performs and is robust across
  model versions.  The pure alignment math below is backend-independent.

Pure functions (no torch): ``proportional_map``, ``dtw_map``, ``step_map``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .data import generate_continuation, normalise_number, parse_answer
from .stages import (
    DEFAULT_COMPUTATION_REGEX,
    DEFAULT_PRECEDENCE,
    DEFAULT_TRANSITION_LEXICON,
    STAGES,
    StageResult,
    classify_with_tokenizer,
    contiguous_stage_spans,
    find_sentence_spans,
)

# ---------------------------------------------------------------------------
# Pure alignment maps
# ---------------------------------------------------------------------------
def proportional_map(
    rel_positions: Sequence[int] | np.ndarray, tc: int, tw: int
) -> np.ndarray:
    """Eq 1: ``pi(t) = floor(t * Tc / Tw)`` mapping wrong-trace -> correct-trace.

    ``rel_positions`` are trace-relative indices of the *wrong* trace; the return
    value is the aligned trace-relative index of the *correct* trace.
    """
    if tw <= 0:
        raise ValueError("tw must be positive")
    rel = np.asarray(rel_positions, dtype=np.int64)
    mapped = np.floor_divide(rel * int(tc), int(tw))
    if tc > 0:
        np.clip(mapped, 0, tc - 1, out=mapped)
    return mapped


def _l2_normalise(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(n, 1e-12, None)


def dtw_map(
    correct_states: np.ndarray,
    wrong_states: np.ndarray,
    window_frac: float = 0.2,
) -> np.ndarray:
    """Dynamic-Time-Warping alignment: map each wrong token -> a correct token.

    Representations are L2-normalised hidden states; the local cost is cosine
    distance ``1 - cos``.  A Sakoe-Chiba band of ``window_frac`` around the
    proportional diagonal keeps the path from degenerate warping.  Falls back to
    :func:`proportional_map` when the matrices are too large.
    """
    C = np.asarray(correct_states, dtype=np.float64)
    W = np.asarray(wrong_states, dtype=np.float64)
    tc, tw = C.shape[0], W.shape[0]
    if tw == 0:
        return np.zeros(0, dtype=np.int64)
    if tc == 0:
        return np.zeros(tw, dtype=np.int64)
    if tw * tc > 4_000_000:  # guard: fall back on very long traces
        return proportional_map(np.arange(tw), tc, tw)

    Cn = _l2_normalise(C)
    Wn = _l2_normalise(W)
    cost = 1.0 - (Wn @ Cn.T)  # [tw, tc]

    INF = np.inf
    D = np.full((tw + 1, tc + 1), INF)
    D[0, 0] = 0.0
    band = max(1, int(round(window_frac * max(tc, tw))))
    for i in range(1, tw + 1):
        lo = max(1, int((i / tw - window_frac) * tc) - band)
        hi = min(tc, int((i / tw + window_frac) * tc) + band)
        for j in range(max(1, lo), hi + 1):
            d = cost[i - 1, j - 1]
            D[i, j] = d + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])

    # backtrace
    mapping = proportional_map(np.arange(tw), tc, tw).astype(np.int64)
    i, j = tw, tc
    guard = 0
    while i > 0 and j > 0 and guard <= tw + tc + 5:
        guard += 1
        prev = min(D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
        mapping[i - 1] = min(max(j - 1, 0), tc - 1)
        if prev == D[i - 1, j - 1]:
            i, j = i - 1, j - 1
        elif prev == D[i - 1, j]:
            i -= 1
        else:
            j -= 1
    return mapping


def _assign_sentences(
    offsets: Sequence[tuple[int, int]], spans: Sequence[tuple[int, int]]
) -> list[int]:
    if not spans:
        return [0] * len(offsets)
    out: list[int] = []
    for s, _e in offsets:
        found = len(spans) - 1
        for k, (a, b) in enumerate(spans):
            if a <= s < b:
                found = k
                break
        out.append(found)
    return out


def step_map(
    wrong_offsets: Sequence[tuple[int, int]],
    correct_offsets: Sequence[tuple[int, int]],
    wrong_text: str,
    correct_text: str,
) -> np.ndarray:
    """Step-based (sentence-level) semantic token alignment.

    Sentences are the semantic steps.  Step ``i`` of the wrong trace is matched to
    step ``i`` of the correct trace (index-aligned, scaled if step counts differ),
    then tokens are mapped proportionally *within* the matched step.
    """
    tw, tc = len(wrong_offsets), len(correct_offsets)
    if tw == 0:
        return np.zeros(0, dtype=np.int64)
    if tc == 0:
        return np.zeros(tw, dtype=np.int64)

    w_spans = find_sentence_spans(wrong_text) or [(0, len(wrong_text))]
    c_spans = find_sentence_spans(correct_text) or [(0, len(correct_text))]
    w_sent = _assign_sentences(wrong_offsets, w_spans)
    c_sent = _assign_sentences(correct_offsets, c_spans)

    w_groups: dict[int, list[int]] = {}
    c_groups: dict[int, list[int]] = {}
    for t, k in enumerate(w_sent):
        w_groups.setdefault(k, []).append(t)
    for t, k in enumerate(c_sent):
        c_groups.setdefault(k, []).append(t)

    nw, nc = len(w_spans), len(c_spans)
    mapping = np.zeros(tw, dtype=np.int64)
    for wi, k in enumerate(w_sent):
        ck = k if nw == nc else min(nc - 1, (k * nc) // max(nw, 1))
        w_list = w_groups[k]
        c_list = c_groups.get(ck) or c_groups[max(0, min(ck, nc - 1))] or list(range(tc))
        lw = w_list.index(wi)
        lc = min(len(c_list) - 1, (lw * len(c_list)) // max(len(w_list), 1))
        mapping[wi] = c_list[lc]
    return mapping


# ---------------------------------------------------------------------------
# Model plumbing (torch imported lazily)
# ---------------------------------------------------------------------------
def _require_torch():
    try:
        import torch  # noqa: F401
        return torch
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "PyTorch is required for patching. Install torch with the correct CUDA "
            "build for this machine (see requirements.txt)."
        ) from exc


def _model_device(model):
    dev = getattr(model, "device", None)
    if dev is not None and str(dev) != "meta":
        return dev
    try:
        return next(model.parameters()).device
    except StopIteration:  # pragma: no cover
        return "cpu"


def get_decoder_layers(model) -> Sequence[Any]:
    base = getattr(model, "model", None)
    layers = getattr(base, "layers", None)
    if layers is None:
        raise AttributeError(
            "Could not find decoder layers at model.model.layers "
            f"(got {type(model).__name__}); unsupported architecture."
        )
    return layers


def num_layers(model) -> int:
    return len(get_decoder_layers(model))


def _ids_tensor(ids: Sequence[int], device):
    torch = _require_torch()
    return torch.tensor([list(ids)], dtype=torch.long, device=device)


def unpatched_logits(model, ids: Sequence[int]):
    """Teacher-forced forward pass with no intervention; returns logits [1, T, V]."""
    torch = _require_torch()
    device = _model_device(model)
    input_ids = _ids_tensor(ids, device)
    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=False)
    return out.logits if hasattr(out, "logits") else out[0]


def cache_residual_states(
    model,
    ids: Sequence[int],
    positions: Sequence[int],
    layer_indices: Sequence[int] | None = None,
) -> dict[int, Any]:
    """Cache post-block residual states at ``positions`` for selected layers.

    Returns ``{layer_idx: tensor[n_positions, D]}`` stored on CPU.
    """
    torch = _require_torch()
    device = _model_device(model)
    layers = get_decoder_layers(model)
    if layer_indices is None:
        layer_indices = list(range(len(layers)))
    positions = list(positions)
    if not positions:
        return {}
    store: dict[int, Any] = {}

    def make_hook(li: int):
        def hook(module, args, output):
            hs = output[0] if isinstance(output, tuple) else output
            if hs is None:
                return None
            store[li] = hs[0, positions, :].detach().to("cpu").clone()
            return None

        return hook

    handles = [layers[li].register_forward_hook(make_hook(li)) for li in layer_indices]
    input_ids = _ids_tensor(ids, device)
    try:
        with torch.no_grad():
            model(input_ids=input_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return store


def forward_with_patch(
    model,
    ids: Sequence[int],
    patch_rows: Mapping[int, Any],
    positions: Sequence[int],
) -> Any:
    """Forward pass with post-block residual states replaced at ``positions``.

    ``patch_rows[l]`` is a tensor ``[len(positions), D]`` for layer ``l``; rows are
    aligned to ``positions`` in order.
    """
    torch = _require_torch()
    device = _model_device(model)
    layers = get_decoder_layers(model)
    positions = list(positions)
    if positions and patch_rows:
        pos_index = list(range(len(positions)))

    def make_hook(replacement):
        def hook(module, args, output):
            hs = output[0] if isinstance(output, tuple) else output
            if hs is None:
                return None
            new_hs = hs.clone()
            repl = replacement.to(device=new_hs.device, dtype=new_hs.dtype)
            new_hs[0, positions, :] = repl
            if isinstance(output, tuple):
                return (new_hs,) + tuple(output[1:])
            return new_hs

        return hook

    handles = []
    if positions:
        for li, repl in patch_rows.items():
            handles.append(layers[li].register_forward_hook(make_hook(repl)))
    input_ids = _ids_tensor(ids, device)
    try:
        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return out.logits if hasattr(out, "logits") else out[0]


# ---------------------------------------------------------------------------
# Prepared-pair bookkeeping
# ---------------------------------------------------------------------------
@dataclass
class PreparedPair:
    pair_id: int
    enc_c: StageResult
    enc_w: StageResult
    yc_id: int
    yw_id: int
    pred_pos_w: int
    ids_c: list[int]
    ids_w: list[int]
    correct_answer: str
    wrong_answer: str


def _stage_settings(cfg: Mapping) -> tuple[tuple[str, ...], str, tuple[str, ...]]:
    sc = cfg.get("stages", {}) or {}
    lexicon = tuple(sc.get("transition_lexicon", DEFAULT_TRANSITION_LEXICON))
    comp_re = sc.get("computation_regex", DEFAULT_COMPUTATION_REGEX)
    prec = tuple(sc.get("precedence", DEFAULT_PRECEDENCE))
    return lexicon, comp_re, prec


def prepare_pair(model, tokenizer, pair: Any, cfg: Mapping) -> PreparedPair | None:
    """Tokenize both traces, locate answers, and prepare ids for patching."""
    lexicon, comp_re, prec = _stage_settings(cfg)
    prompt = pair.prompt
    full_c = prompt + pair.correct_trace
    full_w = prompt + pair.wrong_trace
    enc_c = classify_with_tokenizer(
        full_c, len(prompt), tokenizer, lexicon, comp_re, prec
    )
    enc_w = classify_with_tokenizer(
        full_w, len(prompt), tokenizer, lexicon, comp_re, prec
    )
    ans_c = enc_c.answer_first_token()
    ans_w = enc_w.answer_first_token()
    if ans_c is None or ans_w is None:
        return None
    yc_id = enc_c.token_ids[ans_c[0]]
    yw_id = enc_w.token_ids[ans_w[0]]
    pred_pos_w = ans_w[0] - 1
    if pred_pos_w < 0 or pred_pos_w >= len(enc_w.token_ids):
        return None
    return PreparedPair(
        pair_id=int(getattr(pair, "id", 0)),
        enc_c=enc_c,
        enc_w=enc_w,
        yc_id=yc_id,
        yw_id=yw_id,
        pred_pos_w=pred_pos_w,
        ids_c=list(enc_c.token_ids),
        ids_w=list(enc_w.token_ids),
        correct_answer=str(ans_c[1]),
        wrong_answer=str(ans_w[1]),
    )


def trace_rel_index_map(result: StageResult) -> dict[int, int]:
    """Absolute token index -> trace-relative index."""
    return {abs_idx: rel for rel, abs_idx in enumerate(result.trace_positions)}


def build_alignment_map(
    kind: str,
    pp: PreparedPair,
    cfg: Mapping,
    correct_cache: Mapping[int, Any] | None = None,
    wrong_states_ref: np.ndarray | None = None,
) -> np.ndarray:
    tc = len(pp.enc_c.trace_positions)
    tw = len(pp.enc_w.trace_positions)
    if kind == "proportional":
        return proportional_map(np.arange(tw), tc, tw)
    if kind == "dtw":
        if correct_cache is None or wrong_states_ref is None:
            raise ValueError("dtw alignment requires correct_cache and wrong_states_ref")
        al = cfg.get("alignment", {}) or {}
        frac = float(al.get("reference_layer_frac", 0.5))
        layers = sorted(correct_cache.keys())
        if not layers:
            raise ValueError("empty correct cache")
        ref = layers[int(round(frac * (len(layers) - 1)))]
        correct_ref = correct_cache[ref].numpy()
        return dtw_map(
            correct_ref,
            np.asarray(wrong_states_ref),
            float(al.get("dtw_window_frac", 0.2)),
        )
    if kind == "step":
        w_off = [pp.enc_w.trace_offsets[p] for p in pp.enc_w.trace_positions]
        c_off = [pp.enc_c.trace_offsets[p] for p in pp.enc_c.trace_positions]
        return step_map(w_off, c_off, pp.enc_w.trace_text, pp.enc_c.trace_text)
    raise ValueError(f"unknown alignment kind: {kind!r}")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def _baseline(model, pp: PreparedPair):
    torch = _require_torch()
    logits = unpatched_logits(model, pp.ids_w)
    row = logits[0, pp.pred_pos_w]
    ld = float(row[pp.yc_id].item() - row[pp.yw_id].item())
    pred = int(torch.argmax(row).item())
    return {"ld": ld, "pred": pred, "flip": pred != pp.yw_id, "logits": logits}


def evaluate_prepared_pair(
    model,
    pp: PreparedPair,
    cfg: Mapping,
    alignment_kind: str = "proportional",
    cache: Mapping[int, Any] | None = None,
) -> dict:
    """Stage-wise patching for one prepared pair (proportional or chosen alignment)."""
    torch = _require_torch()
    base = _baseline(model, pp)
    ld0 = base["ld"]
    if cache is None:
        cache = cache_residual_states(model, pp.ids_c, pp.enc_c.trace_positions)

    wrong_ref = None
    if alignment_kind == "dtw" and cache:
        al = cfg.get("alignment", {}) or {}
        frac = float(al.get("reference_layer_frac", 0.5))
        layers = sorted(cache.keys())
        ref = layers[int(round(frac * (len(layers) - 1)))]
        wrong_ref = cache_residual_states(
            model, pp.ids_w, pp.enc_w.trace_positions, layer_indices=[ref]
        )[ref].numpy()
    mapping = build_alignment_map(
        alignment_kind, pp, cfg, correct_cache=cache, wrong_states_ref=wrong_ref
    )

    out: dict = {
        "id": pp.pair_id,
        "baseline": {"ld": ld0, "pred": base["pred"]},
        "stages": {},
    }
    for stage in STAGES:
        rel_w = pp.enc_w.stage_relative_indices(stage)
        if not rel_w:
            out["stages"][stage] = None
            continue
        aligned = mapping[np.asarray(rel_w, dtype=np.int64)].tolist()
        abs_positions = [pp.enc_w.trace_positions[r] for r in rel_w]
        patch_rows = {li: cache[li][aligned] for li in cache}
        logits = forward_with_patch(model, pp.ids_w, patch_rows, abs_positions)
        row = logits[0, pp.pred_pos_w]
        ld = float(row[pp.yc_id].item() - row[pp.yw_id].item())
        pred = int(torch.argmax(row).item())
        out["stages"][stage] = {
            "ld": ld,
            "dld": ld - ld0,
            "pred": pred,
            "flip": pred != pp.yw_id,
            "flip_correct": pred == pp.yc_id,
            "n_tokens": len(rel_w),
            "ld0": ld0,
        }
    return out


def run_stage_patching(
    model,
    tokenizer,
    pairs: Sequence[Any],
    cfg: Mapping,
    alignment_kind: str = "proportional",
    limit: int | None = None,
) -> list[dict]:
    """Stage-wise patching over pairs; returns per-pair result dicts."""
    results: list[dict] = []
    items = list(pairs)[:limit] if limit else list(pairs)
    for pair in items:
        pp = prepare_pair(model, tokenizer, pair, cfg)
        if pp is None:
            results.append({"id": int(getattr(pair, "id", 0)), "skipped": "no_answer"})
            continue
        results.append(
            evaluate_prepared_pair(model, pp, cfg, alignment_kind=alignment_kind)
        )
    return results


# ---------------------------------------------------------------------------
# Per-layer and occurrence-indexed patching
# ---------------------------------------------------------------------------
def highest_signal_stage(stage_results: Sequence[dict]) -> str:
    """Stage with the largest mean |dld| across pairs (falls back to computation)."""
    sums: dict[str, float] = {s: 0.0 for s in STAGES}
    counts: dict[str, int] = {s: 0 for s in STAGES}
    for r in stage_results:
        for s in STAGES:
            rec = (r.get("stages") or {}).get(s)
            if rec:
                sums[s] += abs(rec["dld"])
                counts[s] += 1
    best, best_score = "computation", -1.0
    for s in STAGES:
        if counts[s]:
            score = sums[s] / counts[s]
            if score > best_score:
                best, best_score = s, score
    return best


def run_per_layer(
    model,
    tokenizer,
    pairs: Sequence[Any],
    cfg: Mapping,
    stage: str | None = None,
    stage_results: Sequence[dict] | None = None,
    limit: int | None = None,
) -> list[dict]:
    """Patch a single layer at a time for the highest-signal stage."""
    torch = _require_torch()
    if stage is None:
        stage = highest_signal_stage(stage_results or [])
    items = list(pairs)[:limit] if limit else list(pairs)
    out: list[dict] = []
    for pair in items:
        pp = prepare_pair(model, tokenizer, pair, cfg)
        if pp is None:
            continue
        rel_w = pp.enc_w.stage_relative_indices(stage)
        if not rel_w:
            continue
        abs_positions = [pp.enc_w.trace_positions[r] for r in rel_w]
        cache = cache_residual_states(model, pp.ids_c, pp.enc_c.trace_positions)
        mapping = build_alignment_map("proportional", pp, cfg, correct_cache=cache)
        aligned = mapping[np.asarray(rel_w, dtype=np.int64)].tolist()
        base = _baseline(model, pp)
        per_layer = []
        for li in sorted(cache.keys()):
            logits = forward_with_patch(
                model, pp.ids_w, {li: cache[li][aligned]}, abs_positions
            )
            row = logits[0, pp.pred_pos_w]
            ld = float(row[pp.yc_id].item() - row[pp.yw_id].item())
            pred = int(torch.argmax(row).item())
            per_layer.append(
                {
                    "layer": li + 1,  # report 1-based
                    "dld": ld - base["ld"],
                    "flip": pred != pp.yw_id,
                    "flip_correct": pred == pp.yc_id,
                }
            )
        out.append({"id": pp.pair_id, "stage": stage, "layers": per_layer})
    return out


def run_occurrence(
    model,
    tokenizer,
    pairs: Sequence[Any],
    cfg: Mapping,
    k: int | None = None,
    limit: int | None = None,
) -> list[dict]:
    """Occurrence-indexed patching: Computation-1, Computation-2, ... (all layers)."""
    torch = _require_torch()
    if k is None:
        k = int(cfg.get("patching", {}).get("occurrence_k", 3))
    items = list(pairs)[:limit] if limit else list(pairs)
    out: list[dict] = []
    for pair in items:
        pp = prepare_pair(model, tokenizer, pair, cfg)
        if pp is None:
            continue
        cache = cache_residual_states(model, pp.ids_c, pp.enc_c.trace_positions)
        mapping = build_alignment_map("proportional", pp, cfg, correct_cache=cache)
        rel_map = trace_rel_index_map(pp.enc_w)
        base = _baseline(model, pp)
        rec = {"id": pp.pair_id, "occurrences": []}
        for stage in STAGES:
            spans = contiguous_stage_spans(pp.enc_w, stage)[:k]
            for occ_idx, span in enumerate(spans, start=1):
                rel_w = [rel_map[p] for p in span]
                if not rel_w:
                    continue
                abs_positions = [pp.enc_w.trace_positions[r] for r in rel_w]
                aligned = mapping[np.asarray(rel_w, dtype=np.int64)].tolist()
                patch_rows = {li: cache[li][aligned] for li in cache}
                logits = forward_with_patch(model, pp.ids_w, patch_rows, abs_positions)
                row = logits[0, pp.pred_pos_w]
                ld = float(row[pp.yc_id].item() - row[pp.yw_id].item())
                pred = int(torch.argmax(row).item())
                rec["occurrences"].append(
                    {
                        "stage": stage,
                        "occurrence": occ_idx,
                        "dld": ld - base["ld"],
                        "flip": pred != pp.yw_id,
                        "flip_correct": pred == pp.yc_id,
                        "n_tokens": len(rel_w),
                    }
                )
        out.append(rec)
    return out


# ---------------------------------------------------------------------------
# Alignment benchmark
# ---------------------------------------------------------------------------
def run_alignment_bench(
    model,
    tokenizer,
    pairs: Sequence[Any],
    cfg: Mapping,
    kinds: Sequence[str] = ("proportional", "dtw", "step"),
    limit: int | None = None,
) -> list[dict]:
    """Recompute stage-wise dLD under each alignment scheme on the same pairs."""
    items = list(pairs)[:limit] if limit else list(pairs)
    out: list[dict] = []
    for pair in items:
        pp = prepare_pair(model, tokenizer, pair, cfg)
        if pp is None:
            continue
        cache = cache_residual_states(model, pp.ids_c, pp.enc_c.trace_positions)
        entry: dict = {"id": pp.pair_id, "kinds": {}}
        for kind in kinds:
            res = evaluate_prepared_pair(
                model,
                pp,
                cfg,
                alignment_kind=kind,
                cache=cache,
            )
            entry["kinds"][kind] = res["stages"]
        out.append(entry)
    return out


# ---------------------------------------------------------------------------
# Null-control experiments (threshold calibration)
# ---------------------------------------------------------------------------
def run_null_control(
    model,
    tokenizer,
    pairs: Sequence[Any],
    cfg: Mapping,
    mode: str = "identity",
    limit: int | None = None,
) -> list[dict]:
    """Null interventions used to calibrate ``eps_fr`` / ``eps_ld``.

    ``mode='identity'``  : patch the wrong run with its **own** cached states
                           (must reproduce the unpatched prediction; dLD ~ 0).
    ``mode='other'``     : patch the wrong run with the correct states of a
                           **different** problem (should not systematically rescue).
    """
    torch = _require_torch()
    items = list(pairs)[:limit] if limit else list(pairs)
    out: list[dict] = []
    for idx, pair in enumerate(items):
        pp = prepare_pair(model, tokenizer, pair, cfg)
        if pp is None:
            continue
        base = _baseline(model, pp)
        if mode == "identity":
            source = pp
            source_ids = pp.ids_w
            source_positions = pp.enc_w.trace_positions
        else:
            other = items[(idx + 1) % len(items)]
            source = prepare_pair(model, tokenizer, other, cfg)
            if source is None:
                continue
            source_ids = source.ids_c
            source_positions = source.enc_c.trace_positions
        cache = cache_residual_states(model, source_ids, source_positions)
        tc = len(source_positions)
        tw = len(pp.enc_w.trace_positions)
        rec = {"id": pp.pair_id, "mode": mode, "stages": {}}
        for stage in STAGES:
            rel_w = pp.enc_w.stage_relative_indices(stage)
            if not rel_w:
                rec["stages"][stage] = None
                continue
            abs_positions = [pp.enc_w.trace_positions[r] for r in rel_w]
            mapping = proportional_map(np.asarray(rel_w, dtype=np.int64), tc, tw).tolist()
            patch_rows = {li: cache[li][mapping] for li in cache}
            logits = forward_with_patch(model, pp.ids_w, patch_rows, abs_positions)
            row = logits[0, pp.pred_pos_w]
            ld = float(row[pp.yc_id].item() - row[pp.yw_id].item())
            pred = int(torch.argmax(row).item())
            rec["stages"][stage] = {
                "dld": ld - base["ld"],
                "flip": pred != pp.yw_id,
                "flip_correct": pred == pp.yc_id,
            }
        out.append(rec)
    return out


# ---------------------------------------------------------------------------
# Self-patch sanity gate
# ---------------------------------------------------------------------------
def self_patch_check(
    model,
    tokenizer,
    full_text: str,
    prompt_char_len: int,
    cfg: Mapping,
) -> dict:
    """Runtime gate: patching a run with its own states must be a no-op.

    Verifies that the hook mechanics and the answer-position logic are correct
    before any patching result is trusted.  Returns ``{"ok": bool, ...}``.
    """
    torch = _require_torch()
    lexicon, comp_re, prec = _stage_settings(cfg)
    enc = classify_with_tokenizer(
        full_text, prompt_char_len, tokenizer, lexicon, comp_re, prec
    )
    ans = enc.answer_first_token()
    if ans is None:
        return {"ok": False, "reason": "no answer span found"}
    pred_pos = ans[0] - 1
    if pred_pos < 0:
        return {"ok": False, "reason": "answer at position 0"}
    base = unpatched_logits(model, enc.token_ids)
    base_pred = int(torch.argmax(base[0, pred_pos]).item())
    cache = cache_residual_states(model, enc.token_ids, enc.trace_positions)
    if not cache:
        return {"ok": False, "reason": "no cached layers"}
    patch_rows = {li: cache[li] for li in cache}
    logits = forward_with_patch(model, enc.token_ids, patch_rows, enc.trace_positions)
    patched_pred = int(torch.argmax(logits[0, pred_pos]).item())
    return {
        "ok": base_pred == patched_pred,
        "base_pred": base_pred,
        "patched_pred": patched_pred,
        "n_trace_tokens": len(enc.trace_positions),
    }


# ---------------------------------------------------------------------------
# Soft-failure exclusion (report Section 3.5)
# ---------------------------------------------------------------------------
def filter_soft_failures(
    model, tokenizer, pairs: Sequence[Any], cfg: Mapping
) -> tuple[list[Any], list[dict]]:
    """Drop pairs where the unpatched wrong run already favours the correct answer.

    Returns ``(kept_pairs, dropped_records)``; dropped records carry the reason and
    the two logits for auditing.
    """
    kept: list[Any] = []
    dropped: list[dict] = []
    for pair in pairs:
        pp = prepare_pair(model, tokenizer, pair, cfg)
        if pp is None:
            dropped.append({"id": int(getattr(pair, "id", 0)), "reason": "no_answer"})
            continue
        logits = unpatched_logits(model, pp.ids_w)
        row = logits[0, pp.pred_pos_w]
        z_yc = float(row[pp.yc_id].item())
        z_yw = float(row[pp.yw_id].item())
        if z_yc > z_yw:
            dropped.append(
                {"id": pp.pair_id, "reason": "soft_failure", "z_yc": z_yc, "z_yw": z_yw}
            )
        else:
            kept.append(pair)
    return kept, dropped


# ---------------------------------------------------------------------------
# Stage-label validation against activation clustering (pointer #3)
# ---------------------------------------------------------------------------
def run_label_validation(
    model,
    tokenizer,
    pairs: Sequence[Any],
    cfg: Mapping,
    limit: int | None = None,
) -> list[dict]:
    """KMeans on mid-layer residual states vs surface labels; ARI + heuristic agreement."""
    import numpy as np
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score

    from .stages import heuristic_stage_labels

    cl = cfg.get("clustering", {}) or {}
    k = int(cl.get("k", 4))
    frac = float(cl.get("layer_frac", 0.5))
    n_init = int(cl.get("n_init", 10))
    seed = int(cfg.get("seed", 42))
    items = list(pairs)[:limit] if limit else list(pairs)
    out: list[dict] = []
    for pair in items:
        pp = prepare_pair(model, tokenizer, pair, cfg)
        if pp is None:
            continue
        cache = cache_residual_states(model, pp.ids_w, pp.enc_w.trace_positions)
        if not cache:
            continue
        layers = sorted(cache.keys())
        ref = layers[int(round(frac * (len(layers) - 1)))]
        X = cache[ref].numpy().astype(np.float32)
        if X.shape[0] < k:
            continue
        km = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(X)
        cluster = km.labels_
        surface = [pp.enc_w.labels[p] for p in pp.enc_w.trace_positions]
        mapping: dict[int, str] = {}
        for c in range(k):
            members = [surface[i] for i in range(len(surface)) if cluster[i] == c]
            mapping[c] = max(set(members), key=members.count) if members else "setup"
        clus_stage = [mapping[c] for c in cluster]
        ari = float(adjusted_rand_score(surface, clus_stage))
        offsets = [pp.enc_w.trace_offsets[p] for p in pp.enc_w.trace_positions]
        heur = heuristic_stage_labels(pp.enc_w.trace_text, offsets)
        agreement = float(np.mean([a == b for a, b in zip(surface, heur)]))
        out.append(
            {
                "id": pp.pair_id,
                "ari": ari,
                "heuristic_agreement": agreement,
                "n_tokens": len(surface),
                "stage_counts": pp.enc_w.stage_counts(),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Sentence-level text replacement (pointer #6)
# ---------------------------------------------------------------------------
def _sentence_stage_sequence(result: StageResult) -> list[tuple[tuple[int, int], str]]:
    spans = find_sentence_spans(result.trace_text) or [(0, len(result.trace_text))]
    seq: list[tuple[tuple[int, int], str]] = []
    for a, b in spans:
        labels: list[str] = []
        for p in result.trace_positions:
            s, _e = result.trace_offsets[p]
            if a <= s < b and result.labels[p] is not None:
                labels.append(result.labels[p])
        if not labels:
            continue
        seq.append(((a, b), max(set(labels), key=labels.count)))
    return seq


def replace_stage_sentences(
    enc_w: StageResult, enc_c: StageResult, stage: str
) -> str | None:
    """Replace wrong-trace sentences of ``stage`` with correct-trace sentences."""
    w = _sentence_stage_sequence(enc_w)
    c = _sentence_stage_sequence(enc_c)
    w_sel = [i for i, (_span, st) in enumerate(w) if st == stage]
    c_sel = [i for i, (_span, st) in enumerate(c) if st == stage]
    if not w_sel or not c_sel:
        return None
    repl: dict[int, tuple[int, int]] = {}
    for j, wi in enumerate(w_sel):
        ci = c_sel[min(len(c_sel) - 1, (j * len(c_sel)) // len(w_sel))]
        repl[wi] = c[ci][0]
    parts: list[str] = []
    last = 0
    for i, (a, b) in enumerate(w):
        parts.append(enc_w.trace_text[last:a])
        if i in repl:
            ca, cb = repl[i]
            parts.append(enc_c.trace_text[ca:cb])
        else:
            parts.append(enc_w.trace_text[a:b])
        last = b
    parts.append(enc_w.trace_text[last:])
    return "".join(parts)


def run_sentence_replacement(
    model,
    tokenizer,
    pairs: Sequence[Any],
    cfg: Mapping,
    limit: int | None = None,
) -> list[dict]:
    """Residual-patch analogue in text space: replace sentences, resample answer."""
    import numpy as np

    sr = cfg.get("sentence_replacement", {}) or {}
    k = int(sr.get("n_resamples", 5))
    items = list(pairs)[:limit] if limit else list(pairs)
    out: list[dict] = []
    for pair in items:
        pp = prepare_pair(model, tokenizer, pair, cfg)
        if pp is None:
            continue
        base = _baseline(model, pp)
        rec: dict = {"id": pp.pair_id, "baseline_ld": base["ld"], "stages": {}}
        for stage in STAGES:
            repl_trace = replace_stage_sentences(pp.enc_w, pp.enc_c, stage)
            if repl_trace is None:
                rec["stages"][stage] = None
                continue
            full_repl = pair.prompt + repl_trace
            lexicon, comp_re, prec = _stage_settings(cfg)
            enc = classify_with_tokenizer(
                full_repl, len(pair.prompt), tokenizer, lexicon, comp_re, prec
            )
            ans = enc.answer_first_token()
            if ans is None:
                rec["stages"][stage] = None
                continue
            pred_pos = ans[0] - 1
            logits = unpatched_logits(model, enc.token_ids)
            row = logits[0, pred_pos]
            ld = float(row[pp.yc_id].item() - row[pp.yw_id].item())
            pred = int(_require_torch().argmax(row).item())
            idx = full_repl.rfind("####")
            prefix = full_repl[: idx + 4] if idx >= 0 else full_repl
            flips: list[bool] = []
            for _ in range(k):
                text = generate_continuation(cfg, model, tokenizer, prefix)
                parsed = parse_answer(
                    text, cfg["generation"].get("answer_marker", "####")
                )
                flips.append(
                    parsed is None
                    or normalise_number(parsed) != normalise_number(pp.wrong_answer)
                )
            rec["stages"][stage] = {
                "ld": ld,
                "dld": ld - base["ld"],
                "pred": pred,
                "flip_rate": float(np.mean(flips)) if flips else float("nan"),
                "n_resamples": len(flips),
            }
        out.append(rec)
    return out

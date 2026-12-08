"""Pure-logic unit tests (no GPU, no model download).

Run with:  pytest tests/test_core.py

These cover the deterministic core: stage classification, Eq 1 alignment, DTW and
step alignment, the metric formulas, and bootstrap reproducibility.  The
self-patch *runtime* gate lives in ``patching.self_patch_check`` because it needs
a real model.
"""
from __future__ import annotations

import numpy as np

from cot_reasoning.metrics import (
    bootstrap_ci,
    calibrate_thresholds,
    commitment_point,
    delta_ld,
    flip_rate,
    is_flip,
    logit_difference,
    predicted_token,
)
from cot_reasoning.patching import (
    dtw_map,
    proportional_map,
    step_map,
)
from cot_reasoning.stages import (
    StageResult,
    classify_offsets,
    contiguous_stage_spans,
    find_answer_char_span,
    find_sentence_spans,
    find_transition_spans,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _char_offsets(text: str) -> list[tuple[int, int]]:
    return [(i, i + 1) for i in range(len(text))]


def _char_tokens(text: str) -> list[int]:
    return list(range(len(text)))


def _mk_result(labels, trace_positions) -> StageResult:
    return StageResult(
        token_ids=list(range(len(labels))),
        labels=labels,
        trace_positions=list(trace_positions),
        trace_offsets={p: (0, 0) for p in trace_positions},
        prompt_char_len=0,
        trace_text="",
        full_text="",
    )


# ---------------------------------------------------------------------------
# alignment (Eq 1)
# ---------------------------------------------------------------------------
def test_proportional_map_matches_formula():
    # tc=10, tw=4: floor(t*10/4)
    out = proportional_map([0, 1, 2, 3], tc=10, tw=4)
    assert out.tolist() == [0, 2, 5, 7]


def test_proportional_map_short_correct_trace():
    # tc=3, tw=6: floor(t*3/6)
    out = proportional_map([0, 1, 2, 3, 4, 5], tc=3, tw=6)
    assert out.tolist() == [0, 0, 1, 1, 2, 2]


def test_proportional_map_in_range():
    out = proportional_map(np.arange(80), tc=37, tw=80)
    assert out.shape == (80,)
    assert out.min() >= 0 and out.max() <= 36


def test_dtw_identity_mapping():
    rng = np.random.default_rng(0)
    states = rng.normal(size=(6, 8))
    mapping = dtw_map(states, states, window_frac=0.5)
    assert len(mapping) == 6
    assert mapping[0] == 0
    assert mapping[-1] == 5
    assert mapping.min() >= 0 and mapping.max() <= 5


def test_step_map_shape_and_range():
    wrong_text = "One step. Two step."
    correct_text = "One. Two bigger step."
    w_off = _char_offsets(wrong_text)
    c_off = _char_offsets(correct_text)
    mapping = step_map(w_off, c_off, wrong_text, correct_text)
    assert len(mapping) == len(wrong_text)
    assert mapping.min() >= 0
    assert mapping.max() < len(correct_text)


# ---------------------------------------------------------------------------
# stage classification
# ---------------------------------------------------------------------------
def test_transition_word_boundary():
    spans = find_transition_spans("also so", ("so",))
    assert spans == [(5, 7)]


def test_classify_precedence():
    text = "a 1 = 2. So b 3"
    labels = classify_offsets(
        trace_text=text,
        prompt_char_len=0,
        offsets=_char_offsets(text),
        token_ids=_char_tokens(text),
        special_ids=set(),
        lexicon=("so",),
        computation_regex=r"[0-9=]",
    )
    assert labels[text.index("a")] == "setup"
    assert labels[text.index("1")] == "computation"
    assert labels[text.index("=")] == "computation"
    assert labels[text.index("S")] == "transition"
    # tokens after the final transition phrase are conclusion, even if numeric
    assert labels[text.index("b")] == "conclusion"
    assert labels[text.rindex("3")] == "conclusion"


def test_classify_without_transition_has_no_conclusion():
    text = "a 1 = 2"
    labels = classify_offsets(
        trace_text=text,
        prompt_char_len=0,
        offsets=_char_offsets(text),
        token_ids=_char_tokens(text),
        special_ids=set(),
        lexicon=("therefore",),
        computation_regex=r"[0-9=]",
    )
    assert "conclusion" not in labels
    assert labels[text.index("1")] == "computation"


def test_prompt_tokens_are_ignored():
    prompt = "Question: "
    trace = "a 1 = 2. So b 3"
    full = prompt + trace
    labels = classify_offsets(
        trace_text=trace,
        prompt_char_len=len(prompt),
        offsets=_char_offsets(full),
        token_ids=_char_tokens(full),
        special_ids=set(),
        lexicon=("so",),
        computation_regex=r"[0-9=]",
    )
    assert all(labels[i] is None for i in range(len(prompt)))
    assert labels[len(prompt)] == "setup"


def test_contiguous_stage_spans():
    labels = [None, "setup", "computation", "computation", None, "setup", "setup"]
    positions = [1, 2, 3, 5, 6]
    result = _mk_result(labels, positions)
    assert contiguous_stage_spans(result, "computation") == [[2, 3]]
    assert contiguous_stage_spans(result, "setup") == [[1], [5, 6]]


def test_answer_span_marker_and_fallback():
    assert find_answer_char_span("the answer is #### 105")[2] == "105"
    assert find_answer_char_span("so the answer is 42")[2] == "42"


def test_sentence_spans():
    spans = find_sentence_spans("First. Second! Third?")
    assert len(spans) == 3


# ---------------------------------------------------------------------------
# metrics (Eq 3 / Eq 4 / Eq 5)
# ---------------------------------------------------------------------------
def test_logit_difference_and_prediction():
    row = np.array([1.0, 2.0, 3.0])
    assert logit_difference(row, correct_id=2, wrong_id=0) == 2.0
    assert predicted_token(row) == 2


def test_flip_helpers():
    assert is_flip(2, 0) is True
    assert is_flip(0, 0) is False
    assert abs(flip_rate([1, 2, 1], [1, 1, 2]) - 2 / 3) < 1e-12


def test_delta_ld():
    assert abs(delta_ld([5.0, 7.0], [3.0, 3.0]) - 3.0) < 1e-12


def test_commitment_point():
    fr = {"setup": 0.8, "computation": 0.7, "transition": 0.02, "conclusion": 0.0}
    dld = {"setup": 14.0, "computation": 13.0, "transition": 0.3, "conclusion": 0.0}
    s = commitment_point(fr, dld, eps_fr=0.05, eps_ld=1.0)
    assert s == "transition"


def test_commitment_point_none_when_never_collapses():
    fr = {"setup": 0.9, "computation": 0.9, "transition": 0.9, "conclusion": 0.9}
    dld = {"setup": 9.0, "computation": 9.0, "transition": 9.0, "conclusion": 9.0}
    assert commitment_point(fr, dld, eps_fr=0.05, eps_ld=1.0) is None


def test_bootstrap_reproducible_and_bounded():
    vals = [0, 0, 1, 1, 1, 0, 1, 0]
    lo1, hi1 = bootstrap_ci(vals, np.mean, n_resamples=200, confidence=0.95, seed=42)
    lo2, hi2 = bootstrap_ci(vals, np.mean, n_resamples=200, confidence=0.95, seed=42)
    assert lo1 == lo2 and hi1 == hi2
    assert 0.0 <= lo1 <= np.mean(vals) <= hi1 <= 1.0


def test_calibrate_thresholds():
    eps_fr, eps_ld = calibrate_thresholds(
        null_fr=[0.0, 0.0, 0.0], null_ld=[0.1, -0.1, 0.0], floor_fr=0.05, floor_ld=1.0
    )
    assert eps_fr >= 0.05
    assert eps_ld >= 1.0

"""Surface-text semantic stage classification for chain-of-thought traces.

Stages, in precedence order (first match wins):

    conclusion > transition > computation > setup

* conclusion : every trace token at/after the end of the *final* transition phrase
* transition : tokens overlapping a logical-connector phrase from the lexicon
* computation: tokens overlapping an arithmetic/number span
* setup      : every remaining trace token

Everything here is pure (stdlib only, no torch, no model) so it is unit-testable.
Tokenizer integration lives in :func:`classify_with_tokenizer`, which is the only
function that needs a fast tokenizer (for character-offset mapping).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

STAGES: tuple[str, ...] = ("conclusion", "transition", "computation", "setup")
DEFAULT_PRECEDENCE: tuple[str, ...] = STAGES

DEFAULT_TRANSITION_LEXICON: tuple[str, ...] = (
    "therefore",
    "so",
    "thus",
    "hence",
    "we get",
    "we find",
    "this gives",
    "this means",
    "consequently",
    "as a result",
    "it follows",
    "which gives",
    "which means",
    "in total",
    "finally",
)

DEFAULT_COMPUTATION_REGEX = r"[0-9]+(?:\.[0-9]+)?|[+\-*/=×÷%]"

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_ANSWER_RE = re.compile(r"####\s*(-?\d+(?:\.\d+)?)")
_SENTENCE_END_RE = re.compile(r"[.!?]+(?=\s|$)")


# ---------------------------------------------------------------------------
# Lexicon / regex span finders
# ---------------------------------------------------------------------------
def transition_pattern(lexicon: Sequence[str] = DEFAULT_TRANSITION_LEXICON) -> re.Pattern:
    parts = sorted({p.strip() for p in lexicon if p and p.strip()}, key=len, reverse=True)
    if not parts:
        return re.compile(r"(?!)")  # never matches
    alts = "|".join(re.escape(p) for p in parts)
    # case-insensitive, bounded by non-word chars so "so" does not match inside words
    return re.compile(rf"(?i)(?<!\w)(?:{alts})(?!\w)")


def find_transition_spans(
    text: str, lexicon: Sequence[str] = DEFAULT_TRANSITION_LEXICON
) -> list[tuple[int, int]]:
    pat = transition_pattern(lexicon)
    return [(m.start(), m.end()) for m in pat.finditer(text)]


def find_computation_spans(
    text: str, regex: str = DEFAULT_COMPUTATION_REGEX
) -> list[tuple[int, int]]:
    pat = re.compile(regex)
    return [(m.start(), m.end()) for m in pat.finditer(text)]


def find_answer_char_span(text: str) -> tuple[int, int, str] | None:
    """Return ``(start, end, value)`` for the final answer number in ``text``.

    Prefers the number following the last ``####`` marker; falls back to the last
    numeric token if the marker is absent.
    """
    matches = list(_ANSWER_RE.finditer(text))
    if matches:
        m = matches[-1]
        return m.start(1), m.end(1), m.group(1)
    nums = list(_NUMBER_RE.finditer(text))
    if not nums:
        return None
    m = nums[-1]
    return m.start(), m.end(), m.group(0)


def find_sentence_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of sentences (split after ``. ! ?`` + whitespace/end)."""
    spans: list[tuple[int, int]] = []
    start = 0
    for m in _SENTENCE_END_RE.finditer(text):
        end = m.end()
        if text[start:end].strip():
            spans.append((start, end))
        start = end
    if start < len(text) and text[start:].strip():
        spans.append((start, len(text)))
    return spans


# ---------------------------------------------------------------------------
# Core per-token classification
# ---------------------------------------------------------------------------
def _overlaps(rel_start: int, rel_end: int, spans: Sequence[tuple[int, int]]) -> bool:
    if rel_end <= rel_start:  # zero-width / special token
        return False
    return any(rel_start < b and a < rel_end for a, b in spans)


def classify_offsets(
    trace_text: str,
    prompt_char_len: int,
    offsets: Sequence[tuple[int, int]],
    token_ids: Sequence[int],
    special_ids: set[int],
    lexicon: Sequence[str] = DEFAULT_TRANSITION_LEXICON,
    computation_regex: str = DEFAULT_COMPUTATION_REGEX,
    precedence: Sequence[str] = DEFAULT_PRECEDENCE,
) -> list[str | None]:
    """Classify each token of a ``full_text = prompt + trace`` encoding.

    ``offsets`` are character offsets into the *full* text; ``prompt_char_len`` is
    the character length of the prompt prefix.  Prompt / special / boundary tokens
    receive ``None``; trace tokens receive one of :data:`STAGES`.

    Precedence is fixed to Conclusion -> Transition -> Computation -> Setup and is
    enforced by checking conclusion first, then transition, then computation.
    """
    trans = find_transition_spans(trace_text, lexicon)
    comp = find_computation_spans(trace_text, computation_regex)
    conclusion_start = trans[-1][1] if trans else None

    labels: list[str | None] = []
    for (s, e), tid in zip(offsets, token_ids):
        if tid in special_ids:
            labels.append(None)
            continue
        rel_s, rel_e = s - prompt_char_len, e - prompt_char_len
        if rel_s < 0:  # prompt token, or a token straddling the prompt boundary
            labels.append(None)
            continue
        if conclusion_start is not None and rel_s >= conclusion_start:
            labels.append("conclusion")
        elif _overlaps(rel_s, rel_e, trans):
            labels.append("transition")
        elif _overlaps(rel_s, rel_e, comp):
            labels.append("computation")
        else:
            labels.append("setup")
    return labels


@dataclass
class StageResult:
    """Stage labels plus the token-level provenance needed for patching."""

    token_ids: list[int]
    labels: list[str | None]
    trace_positions: list[int]              # absolute indices into the full encoding
    trace_offsets: dict[int, tuple[int, int]]  # abs index -> offset relative to trace text
    prompt_char_len: int
    trace_text: str
    full_text: str
    transition_spans: list[tuple[int, int]] = field(default_factory=list)
    computation_spans: list[tuple[int, int]] = field(default_factory=list)
    conclusion_char_start: int | None = None

    # -- convenience -------------------------------------------------------
    def stage_positions(self, stage: str) -> list[int]:
        return [p for p in self.trace_positions if self.labels[p] == stage]

    def stage_counts(self) -> dict[str, int]:
        counts = {s: 0 for s in STAGES}
        for p in self.trace_positions:
            lab = self.labels[p]
            if lab in counts:
                counts[lab] += 1
        return counts

    def stage_relative_indices(self, stage: str) -> list[int]:
        """Trace-relative indices (0..T-1) of tokens in ``stage``."""
        return [t for t, p in enumerate(self.trace_positions) if self.labels[p] == stage]

    def answer_char_span(self):
        return find_answer_char_span(self.trace_text)

    def answer_first_token(self):
        """Return ``(abs_index, numeric_value, char_span)`` for the first answer token.

        A token *overlapping* the numeric answer span is accepted (the tokenizer may
        merge a leading space with the number, e.g. ``" 105"``); a start-only check
        would miss it.
        """
        span = self.answer_char_span()
        if span is None:
            return None
        start, end, value = span
        for p in self.trace_positions:
            rs, re_ = self.trace_offsets[p]
            if rs < end and start < re_:
                return p, value, span
        for p in self.trace_positions:  # graceful fallback
            rs, _ = self.trace_offsets[p]
            if rs >= start:
                return p, value, span
        return None


def classify_with_tokenizer(
    full_text: str,
    prompt_char_len: int,
    tokenizer,
    lexicon: Sequence[str] = DEFAULT_TRANSITION_LEXICON,
    computation_regex: str = DEFAULT_COMPUTATION_REGEX,
    precedence: Sequence[str] = DEFAULT_PRECEDENCE,
) -> StageResult:
    """Tokenize ``full_text`` and return a :class:`StageResult`.

    Requires a *fast* tokenizer because character offset mapping is needed to map
    regex / lexicon spans onto token indices.
    """
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError(
            "classify_with_tokenizer requires a fast tokenizer with offset mapping "
            f"(got {type(tokenizer).__name__})"
        )
    enc = tokenizer(full_text, return_offsets_mapping=True, add_special_tokens=True)
    token_ids = list(enc["input_ids"])
    offsets = list(enc["offset_mapping"])
    if len(token_ids) != len(offsets):
        raise ValueError(
            f"tokenizer returned {len(token_ids)} ids but {len(offsets)} offsets"
        )
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    trace_text = full_text[prompt_char_len:]
    labels = classify_offsets(
        trace_text=trace_text,
        prompt_char_len=prompt_char_len,
        offsets=offsets,
        token_ids=token_ids,
        special_ids=special_ids,
        lexicon=lexicon,
        computation_regex=computation_regex,
        precedence=precedence,
    )
    trace_positions = [i for i, lab in enumerate(labels) if lab is not None]
    trace_offsets = {
        i: (offsets[i][0] - prompt_char_len, offsets[i][1] - prompt_char_len)
        for i in trace_positions
    }
    trans = find_transition_spans(trace_text, lexicon)
    comp = find_computation_spans(trace_text, computation_regex)
    return StageResult(
        token_ids=token_ids,
        labels=labels,
        trace_positions=trace_positions,
        trace_offsets=trace_offsets,
        prompt_char_len=prompt_char_len,
        trace_text=trace_text,
        full_text=full_text,
        transition_spans=trans,
        computation_spans=comp,
        conclusion_char_start=(trans[-1][1] if trans else None),
    )


def contiguous_stage_spans(result: StageResult, stage: str) -> list[list[int]]:
    """Contiguous runs (absolute indices) of ``stage`` in trace order.

    A run breaks when a trace token of a different stage is encountered; this is
    the occurrence-indexed unit (Computation-1, Computation-2, ...).
    """
    spans: list[list[int]] = []
    current: list[int] = []
    for p in result.trace_positions:
        if result.labels[p] == stage:
            current.append(p)
        else:
            if current:
                spans.append(current)
                current = []
    if current:
        spans.append(current)
    return spans


def stage_occurrences(result: StageResult, stage: str, k: int) -> list[list[int]]:
    """First ``k`` contiguous occurrences of ``stage`` (absolute indices)."""
    return contiguous_stage_spans(result, stage)[: max(0, int(k))]


# ---------------------------------------------------------------------------
# Secondary (independent-heuristic) labelling for robustness comparison
# ---------------------------------------------------------------------------
SECONDARY_TRANSITION_MARKERS: tuple[str, ...] = (
    "as a result",
    "it follows",
    "which gives",
    "which means",
    "consequently",
    "in total",
)


def heuristic_stage_labels(
    trace_text: str, offsets: Sequence[tuple[int, int]]
) -> list[str]:
    """A deliberately *different* surface parse used as a secondary check.

    Rules differ from the primary classifier:
      * conclusion = the whole final sentence that contains the answer number
      * transition  = a reduced, unambiguous multi-word connector set
      * computation = number / operator tokens (same arithmetic notion)

    Returns one label per entry of ``offsets`` (trace-relative char offsets).
    """
    trans = find_transition_spans(trace_text, SECONDARY_TRANSITION_MARKERS)
    comp = find_computation_spans(trace_text)
    ans = find_answer_char_span(trace_text)
    conclusion_start: int | None = None
    if ans is not None:
        for a, b in find_sentence_spans(trace_text):
            if a <= ans[0] < b:
                conclusion_start = a
                break
        if conclusion_start is None:
            conclusion_start = ans[0]

    labels: list[str] = []
    for s, e in offsets:
        if conclusion_start is not None and s >= conclusion_start:
            labels.append("conclusion")
        elif _overlaps(s, e, trans):
            labels.append("transition")
        elif _overlaps(s, e, comp):
            labels.append("computation")
        else:
            labels.append("setup")
    return labels

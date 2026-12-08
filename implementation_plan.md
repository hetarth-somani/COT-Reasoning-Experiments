# Implementation Plan — COT-Reasoning Computation Script

> Canonical context for every subagent lives in **`Memory.md`** (this repo root).
> Every subagent prompt below begins with that Memory block so nobody re-invents
> or mis-remembers the method. Formulas (Eq 1–5) are quoted verbatim and are canonical.

---

## 1. Objective & scope

Reproduce and complete the computation behind the journal draft
`CoT_Commitment_Points_journal_draft.docx`: generate paired wrong/correct CoT traces,
classify tokens into four semantic stages, run residual-stream activation patching,
compute **Flip Rate (FR)** and **Logit-Difference Shift (Δld)** with **95% bootstrap CIs**,
and run the validation/comparative experiments required by the six pointers.

**Models in scope** (final): a local **smoke test** on `Qwen2.5-14B-Instruct` (NF4, T4, N=2)
to verify the pipeline, then the **main unquantised (BF16) experiments** on
`Qwen2.5-32B-Instruct` and `Llama-3.1-70B-Instruct`. Larger families are future work.

**Out of scope now**: actually executing the heavy supercomputer runs; editing the `.docx`.
All numbers stay `[–]` placeholders until a real run populates `results/`.

---

## 2. Tech stack (fixed)

| Concern | Choice |
|---|---|
| Language | Python 3.11+ |
| Deep learning | PyTorch 2.x (CUDA) |
| Models | `transformers`, `accelerate` (device_map sharding), `bitsandbytes` (NF4 smoke model only) |
| Data | `datasets` (`openai/gsm8k`), `tokenizers` (offset mapping) |
| Patching | **`nnsight`** (local backend); raw HF `register_forward_hook` as documented fallback |
| Stats | `numpy`, `scipy` (`scipy.stats.bootstrap`), `pandas` |
| Clustering/labels | `scikit-learn` (KMeans + adjusted Rand index); `sentence-transformers` optional |
| DTW | `dtaidistance` (Sakoe-Chiba window) |
| Config/CLI | `omegaconf` + `argparse` (single `cli.py`) |
| Plots | `matplotlib` + `seaborn` |
| Tests | `pytest` (single `tests/test_core.py`) |

Dependency pins (incl. `transformers`, `nnsight`, `torch` versions) are recorded in
`requirements.txt` and echoed into every result's `config` snapshot.

---

## 3. File tree (compact — flat package, no `src/`, no per-step scripts)

```
pyproject.toml
requirements.txt            # pinned deps
config.yaml                 # single config: model registry + all knobs (seeds, temps, N, B, thresholds)
cot_reasoning/          # flat package (one module per concern area)
├── __init__.py
├── cli.py                  # one entrypoint; each pipeline step is a subcommand
├── data.py                 # GSM8K load + trace generation + pair assembly/exclusion
├── stages.py               # lexicons + surface-text classification + label validation
├── patching.py             # cache + align + patch (stage/per-layer/occurrence) + sentence replacement
├── metrics.py              # FR / LD / Δld / S* + bootstrap CI + null control
└── report.py               # Tables 1–8 + Figures 1–6 emitters
tests/
└── test_core.py            # all pure-logic unit tests (classify, align, metrics, bootstrap)
data/                       # gitignored artifacts: pairs/ caches/ results/
```

Naming is flat `snake_case`, one module per concern (data, stages, patching, metrics, report).
The CLI (`python -m cot_reasoning.cli …`) exposes each step as a subcommand —
`collect`, `classify`, `label-validate`, `patch`, `per-layer`, `occurrence`, `align-bench`,
`metrics`, `text-replace`, `cross-model`, `report` — replacing the previous `scripts/*.py` set.

---

## 4. Phases → subcommand → subagent

| Phase | Deliverable | CLI subcommands | Subagent |
|---|---|---|---|
| 0 | Scaffolding: pyproject, `requirements.txt`, `config.yaml`, flat package, `tests/test_core.py` | — | `lead` |
| 1 | **Smoke test** — full pipeline on Qwen2.5-14B NF4 (T4), N=2, end-to-end | `collect`, `classify`, `patch`, `metrics` | `data-engineer` + `patch-engineer` |
| 2 | N≥80 pair collection + stage classification + label validation | `collect`, `classify`, `label-validate` | `data-engineer`, `stage-engineer` |
| 3 | Patching (stage / per-layer / occurrence) + alignment benchmark | `patch`, `per-layer`, `occurrence`, `align-bench` | `patch-engineer` |
| 4 | Metrics: FR, Δld, S*, bootstrap CI, null control | `metrics` | `metrics-analyst` |
| 5 | Sentence-level text replacement comparative | `text-replace` | `text-engineer` |
| 6 | Cross-model run (Qwen2.5-32B + Llama-3.1-70B) + Tables/Figures | `cross-model`, `report` | `validation-runner` + `lead` |

---

## 5. Fixed specifications (no open design decisions)

### 5.1 Models (revisions pinned; dtype asserted)
- **Smoke test only (local, T4, N=2)** — `Qwen/Qwen2.5-14B-Instruct` (≈48 layers), NF4
  (`bitsandbytes` 4-bit nf4, `double_quant=True`). Purpose: verify the pipeline runs
  end-to-end on a single T4 before spending supercomputer time. Produces **no formal results**.
- **Main experiments (supercomputer, unquantised BF16)** — assert `model.dtype ∈ {float16, bfloat16}`:
  - `Qwen/Qwen2.5-32B-Instruct` (≈64 layers)
  - `meta-llama/Llama-3.1-70B-Instruct` (≈80 layers; drop-in alternative `Llama-3.3-70B-Instruct`)
  Together: **2 families (Qwen, Llama) × 2 scales (32B, 70B)**.
- **Future (out of scope)** — larger families/scales after the above validate.
- Layer counts read from `config.num_hidden_layers` at runtime — **never hardcoded**.

### 5.2 Dataset & trace construction
- GSM8K `test` split, indices **900–1319** (419 problems). Ground truth from the `answers` field.
- **Correct trace**: greedy (`do_sample=False`, T=0).
- **Wrong trace**: sampled `temperature=1.2` default (range 1.0–1.4), retry ≤ 10 until answer ≠ ground truth, `max_new_tokens=512`.
- Prompt: 8-shot GSM8K-style CoT prompt (stored in `config.yaml`), final answer `#### <n>`; fallback = last number token (logged).
- **Exclusion (soft failures)**: drop pairs where `z_yc(x_w) > z_yw(x_w)` under a teacher-forced pass on `x_w`. Target **N ≥ 80**.

### 5.3 Stage classification (surface text)
Precedence order (apply first-match): **Conclusion → Transition → Computation → Setup**.
- **Conclusion**: tokens after the *last* Transition match, through the answer.
- **Transition ℒ_Tr** (case-insensitive, configurable, calibrated on a 10-trace manual sample):
  `therefore, so, thus, hence, we get, we find, this gives, this means, consequently,
  as a result, it follows, which gives, which means, in total, finally`.
- **Computation**: spans matching `[0-9]+(\.[0-9]+)?|[+\-*/=×÷%]`; **character spans are mapped
  to token indices via tokenizer offset mapping** (mandatory; do not regex over tokens).
- **Setup**: residual.

### 5.4 Patching
- Residual stream = hidden states at the **input to each transformer block** (ℓ=0 ⇒ embedding output).
- Cache correct-run hidden states per layer; overwrite wrong-run positions `t ∈ P_S`.
- **Self-patch sanity tests gate every run**: patch all positions with `x_c` ⇒ answer `y_c`;
  patch all positions with `x_w` ⇒ answer `y_w` (a runtime gate in `patching.py`, not a pytest).
- **Per-layer**: single layer ℓ patched at a time (highest-signal stage), all others at wrong-run values.
- **Occurrence-indexed**: split each stage's tokens into contiguous spans; k-th span = occurrence k;
  report per k = 1..K (K=3 default) with pair counts; missing occurrence ⇒ NA (not 0).

### 5.5 Metrics
- `FR(S) = (1/N) Σ_i 1[ ŷ_i(S) ≠ y_i^w ]` (Eq 3). Also report **flip-to-correct** separately.
- `LD(x) = z_yc(x) − z_yw(x)`; `Δld(S) = (1/N) Σ_i [ LD(patched_i) − LD(x_w,i) ]` (Eq 4) using **logits**.
  Cross-model raw-logit comparability caveat documented; optional log-prob toggle.
- `S* = min{ S : FR(S')≤ε_FR and Δld(S')≤ε_ld ∀ S'≥S }` (Eq 5), defaults `ε_FR=0.05`, `ε_ld=1.0`,
  **calibrated** from a null control (patch with a *different* problem's correct trace + patch with own wrong trace).
- **Bootstrap**: 95% percentile CI, B=1000, resample **pairs**, seeded (seed=42); report `mean [low, high]`.

### 5.6 Alignment benchmark
- (a) **Proportional**: `π(t) = ⌊ t·Tc / Tw ⌋` (Eq 1).
- (b) **DTW**: per-token hidden states at layer L//2, cosine distance, Sakoe-Chiba window = 20% of length.
- (c) **Step-based**: split both traces at Transition/sentence boundaries, align steps by index
  (optional similarity re-match), proportional within step.
- Report Δld per stage per scheme, plus agreement; confirm `S*` is scheme-invariant.

### 5.7 Label validation (pointer #3)
- **Independent labeling** = KMeans `k=4` on residual-stream hidden states at layer L//2 (dim-reduced);
  clusters matched to stages by majority vote. Agreement = **adjusted Rand index** + per-stage precision/recall.
- **Secondary** = rule-based/POS semantic parse (different markers than ℒ_Tr).
- Report mean ARI across pairs; flag if ARI < 0.3.

### 5.8 Sentence-level text replacement (pointer #6)
- Split `x_w` into sentences; assign stage by majority token vote (ties → precedence).
- Replace sentences of stage S with the correct trace's same-stage sentence(s) (same problem),
  **resample continuation k=5** (temp 1.0, seeded); report FR/Δld per stage.
- Compare against residual-stream patching on the **same pairs** (apples-to-apples).

---

## 6. Subagent prompts (verbatim, self-contained)

> Each prompt starts with the canonical Memory block below. Subagents must not redefine
> Eq 1–5 or the stage protocol; they implement exactly what is specified.

<details>
<summary><b>Shared context block (prepend to every subagent prompt)</b></summary>

```
# MEMORY (canonical — do not modify, do not redefine formulas)
## Goal
Find the semantic stage of a chain-of-thought trace at which a wrong reasoning
trajectory becomes causally unrecoverable (lock-in), via activation patching.

## Method
Build paired wrong/correct CoT traces for the same problem + same model. Patch the
wrong run's residual stream with correct-run hidden states at each of 4 stages
(Setup, Computation, Transition, Conclusion), all layers + all tokens in the stage
simultaneously. Measure Flip Rate (FR) and Logit-Difference Shift (Δld).

## Key definitions (Eq numbers from the report)
- Alignment (proportional): π(t) = ⌊ t·Tc / Tw ⌋                      (Eq 1)
- Patch: h̃_t(ℓ) ← h_{π(t)}(ℓ)(x_c), ∀ t ∈ P_S, ∀ layers ℓ          (Eq 2)
- LD(x) = z_yc(x) − z_yw(x); Δld(S) = mean_i[ LD(patched_i) − LD(x_w,i) ]  (Eq 4)
- FR(S) = mean_i 1[ ŷ_i(S) ≠ y_i^w ]                                  (Eq 3)
- S* = min{ S : FR(S')≤ε_FR and Δld(S')≤ε_ld ∀ S'≥S }                 (Eq 5)

## Stage labels (precedence: Conclusion → Transition → Computation → Setup)
Conclusion = after final Transition phrase through answer; Transition = logical
connectors; Computation = numbers/operators/=; Setup = residual.

## Data & models
GSM8K test problems 900–1319 (419). Correct = greedy T=0; wrong = sampled T=1.0–1.4
until wrong. Exclude soft failures (z_yc(x_w) > z_yw(x_w)). Smoke = Qwen2.5-14B
(NF4, T4, N=2). Main (BF16) = Qwen2.5-32B-Instruct + Llama-3.1-70B-Instruct.
```
</details>

### 6.1 `data-engineer` (Phases 1–2)
**Inputs**: `config.yaml`, GSM8K `test` split via `datasets`.
**Tasks**:
1. `data.py` — load problems 900–1319 + ground truth; assert count == 419 and log any index/count mismatch.
2. `data.py` — greedy (correct) and sampled (wrong) generation; seeded; retry cap 10; `#### <n>` extraction with last-number fallback (logged).
3. `data.py` — assemble `(x_c, x_w)`; apply soft-failure exclusion via a teacher-forced pass (`z_yc(x_w) > z_yw(x_w)`); record exclusion reason.
4. Persist `data/pairs/pairs.jsonl` (text, token ids, answer, `is_excluded`, `exclusion_reason`) and `data/pairs/stats.json`.
5. Phase 1 only: run the smoke test on Qwen2.5-14B NF4 (T4) at **N=2** to prove the pipeline works end-to-end.
**Outputs**: `pairs.jsonl`, `stats.json` (populates report Table 3).
**Guardrails**: never skip a problem without a logged reason; cache by (model revision, seed, temperature); assert `####` parse ≥ 98% else flag. No inference results may be invented.
**Acceptance**: smoke test completes at N=2; then N ≥ 80 post-exclusion; `stats.json` has all Table 3 fields.

### 6.2 `stage-engineer` (Phase 2)
**Inputs**: `pairs.jsonl`, tokenizer.
**Tasks**:
1. `stages.py` — implement precedence (Conclusion → Transition → Computation → Setup); map char spans → token indices via offset mapping; save per-token stage vector per pair.
2. `stages.py` — KMeans k=4 on residual-stream hidden states at layer L//2; match clusters to stages by majority vote; compute ARI + per-stage precision/recall; secondary rule-based/POS semantic parse.
3. Emit a **10-trace human-review sample** (never assume labels are correct).
**Outputs**: `data/pairs/*.stage.jsonl`, `results/label_validation.json`, Figure 5 data.
**Guardrails**: unit-test precedence on fixed fixtures; flag if ARI < 0.3; do not hardcode layer counts.
**Acceptance**: classification matches Table 2 definitions; ARI reported.

### 6.3 `patch-engineer` (Phases 1, 3)
**Inputs**: `pairs.jsonl` + stage labels.
**Tasks** (all in `patching.py`):
1. Cache — run `x_c`, cache residual-stream hidden states (input to each block) per layer.
2. Align — proportional Eq 1 (floor), DTW (hidden states L//2, cosine, Sakoe-Chiba 20%), step-based.
3. Patch — stage patch (Eq 2), per-layer single-layer patch, occurrence-indexed patch (k=1..3).
4. Phase 1: contribute to the N=2 smoke test.
**Outputs**: `results/stage_patch.jsonl`, `results/per_layer.jsonl`, `results/occurrence.jsonl`, alignment tables.
**Guardrails**: **self-patch sanity tests (x_c⇒y_c, x_w⇒y_w) gate every run**; hook point must be identical between cache and patch; assert dtype; on OOM shard via `accelerate` and checkpoint caches to disk for resume.
**Acceptance**: Eq 2 implemented exactly; a known toy trace reproduces its expected answer; all three patch modes emit outputs.

### 6.4 `metrics-analyst` (Phase 4)
**Inputs**: patching outputs (`stage_patch.jsonl`, etc.).
**Tasks**: `metrics.py` (FR, LD, Δld, S*, flip-to-correct) + bootstrap (B=1000 pair-resampled 95% CI) + null-control calibration for ε thresholds; emit Tables 3–8 and Figures 1–6 via `report.py`.
**Outputs**: `results/tables/*.csv|.tex`, `results/figures/*.png`, `results/metrics.json`.
**Guardrails**: every cell comes from a saved run (never invent); seed bootstrap; compute CI on the same N used for means; log thresholds.
**Acceptance**: Table 4 (FR + CI) and Table 5 (Δld + CI) filled for all 4 stages; `S*` reported with thresholds.

### 6.5 `text-engineer` (Phase 5)
**Inputs**: `pairs.jsonl` + stage labels.
**Tasks**: sentence-replacement section of `patching.py` — sentence split; stage assignment by majority token vote (ties → precedence); replace stage-S sentences with correct-trace same-stage sentences (same problem); resample continuation k=5 (temp 1.0, seeded).
**Outputs**: `results/sentence_replace.jsonl`, Table 8 data.
**Guardrails**: preserve `####` answer format; log every replacement; report residual-patch and text-replace metrics on the **same pairs**.
**Acceptance**: Table 8 populated; the comparison yields a stated explanation of the pilot-vs-Thought-Anchors tension.

### 6.6 `validation-runner` (Phase 6)
**Inputs**: `config.yaml` + the same pipeline (collect → classify → patch → metrics).
**Tasks**: run the protocol on the 2 unquantised BF16 models (Qwen2.5-32B, Llama-3.1-70B); **assert dtype (refuse if quantised)**; save per-model config snapshot.
**Outputs**: `results/cross_model/*.jsonl`, Table 6 data, Figure 4.
**Guardrails**: never fall back to 8-bit/NF4 for "unquantised"; pin HF `revision`; save VRAM budget + runtime; report per-layer results as **relative depth** for cross-model comparability.
**Acceptance**: Table 6 filled for both models with CIs; cross-model commitment-point consistency stated.

### 6.7 `lead` (orchestrator)
Routes subagents, reviews every diff, runs `pytest`, confirms self-patch sanity gates, updates `Memory.md`
only if the method itself changes, and fills report Sections 4.x **only** from `results/` (no fabrication).

---

## 7. Guardrails (binding)

1. **No fabricated results** — every table cell traces to a `results/` artifact with a saved config snapshot + seed + model revision.
2. **Determinism** — set `PYTHONHASHSEED`, `torch.manual_seed`, numpy seed; record `transformers`/`nnsight` versions.
3. **Unquantised integrity** — assert `model.dtype ∈ {float16, bfloat16}`; refuse 8-bit/NF4 fallback in the main runs.
4. **Patching integrity** — self-patch sanity tests gate every patching run.
5. **Token-mapping integrity** — stage labels come from offset-mapped token spans; precedence is unit-tested.
6. **Memory anchoring** — every subagent prompt begins with the full Memory block; Eq 1–5 are canonical.
7. **No report mutation** — the `.docx` is never edited by scripts; outputs go to `results/` and `report/`.

---

## 8. Edge cases & failure modes

| Case | Handling |
|---|---|
| Correct/wrong length mismatch | Proportional vs DTW vs step benchmark (pointer #5) |
| No Transition tokens in a trace | Conclusion/Transition stage empty ⇒ NA (not 0), counted + reported |
| Answer not parseable | Last-number fallback, logged |
| Argmax flips to a third value | Counted as flip (Eq 3) + separately as "flip-to-correct" |
| N < 80 after exclusion | Widen scan or reduce retry cap; never proceed below declared N without recording it |
| Degenerate KMeans | Retry seeds; report ARI distribution |
| 70B OOM | `accelerate` sharding/offload; if still infeasible, document as limitation (with user approval) — never fake the run |
| Gated `meta-llama/*` access | Requires HF token + license acceptance; documented as a prerequisite |

---

## 9. Tests (`pytest`, single file `tests/test_core.py`)

Pure-logic unit tests (no GPU, no model download):
- **classify** — precedence order, lexicon/regex matching, offset-mapped token labels on fixtures.
- **align** — Eq 1 floor rounding, DTW window, step detection.
- **metrics** — FR/LD/Δld/S* on hand-computed fixtures; bootstrap reproducibility (seeded).
- **patching helpers** — span/occurrence splitting and position-mapping logic (the self-patch *sanity gate* itself runs at runtime in `patching.py`, since it needs a model).

---

## 10. Acceptance criteria (whole script)

1. **N ≥ 80** pairs; Table 4 (FR + 95% CI) and Table 5 (Δld + 95% CI) filled for all 4 stages.
2. **Table 6** filled for the 2 unquantised BF16 models (Qwen2.5-32B + Llama-3.1-70B) — 2 families × 2 scales (32B/70B).
3. **Label-validation** ARI + per-stage agreement reported (report §4.6).
4. **Occurrence-indexed** table (k=1..3) reported (report §4.7).
5. **Alignment** table (proportional/DTW/step) reported (report §4.8).
6. **Sentence-replacement vs residual-patch** comparison reported (report §4.9).
7. Smoke test (14B NF4, N=2) passed locally before any supercomputer run; all plots + tables emitted to `results/`; `pytest` green; config snapshots saved.

---

## 11. Assumptions & prerequisites

- Compute: a supercomputer with multi-GPU A100/H100-class VRAM (user-confirmed) for the 32B/70B BF16 runs; per-model VRAM budgets documented; GPU count configurable.
- Local: a single T4 (Kaggle free tier) is sufficient for the N=2 smoke test only.
- HF access incl. gated `meta-llama/*` (HF token + license acceptance).
- GSM8K via HF `openai/gsm8k` (no manual download).
- The actual experiment execution is a later phase; this document only defines the script.

# Memory — COT-Reasoning (Trajectory Lock-In)

## Goal
Find the semantic stage of a chain-of-thought trace at which a wrong reasoning
trajectory becomes causally **unrecoverable** (lock-in), via activation patching.

## Method
- Build **paired wrong/correct CoT traces** for the *same* problem, *same* model.
- **Patch** the wrong run's residual stream with correct-run hidden states at each
  of 4 stages: **Setup, Computation, Transition, Conclusion** (all layers, all
  tokens in the stage, simultaneously).
- Measure **Flip Rate (FR)** and **Logit-Difference Shift (Δld)** per stage.

## Key definitions (Eq numbers from the report)
- Alignment (proportional): `π(t) = ⌊ t·Tc / Tw ⌋` (Eq 1)
- Patch: `h̃_t(ℓ) ← h_{π(t)}(ℓ)(x_c)`, ∀ t ∈ P_S, ∀ layers ℓ (Eq 2)
- `LD(x) = z_yc(x) − z_yw(x)`; `Δld(S) = mean_i[ LD(patched_i) − LD(x_w,i) ]` (Eq 4)
- `FR(S) = mean_i 1[ ŷ_i(S) ≠ y_i^w ]` (Eq 3)
- Commitment point `S* = min{ S : FR(S')≤ε_FR and Δld(S')≤ε_ld ∀ S'≥S }` (Eq 5)

## Stage labels (surface text, precedence order)
1. **Conclusion** — tokens after the *final* Transition phrase, through the answer.
2. **Transition** — logical connectors (Therefore/So/Thus/Hence/We get/…).
3. **Computation** — numbers, operators, `=`.
4. **Setup** — everything else (residual).

## Data & models
- Data: GSM8K **test split problems 900–1319** ("hard tail", 419 problems).
- Correct trace: **greedy (T=0)**. Wrong trace: **sampled (T=1.0–1.4)** until wrong.
- Exclude **soft failures**: pairs where the unpatched teacher-forced wrong run
  already favors the correct answer (`z_yc(x_w) > z_yw(x_w)`).
- Smoke test only (local, N=2): **Qwen2.5-14B-Instruct** (48 layers), NF4, T4.
- Main (unquantised BF16): **Qwen2.5-32B-Instruct** + **Llama-3.1-70B-Instruct**
  (2 families × 2 scales: 32B / 70B). Larger families = future work.

## Pilot result (N=2, reference only — DELETE before submission)
Δld: Setup **+14.6**, Computation **+13.9**, Transition **+0.3**, Conclusion **~0.0**.

## Six required work items (pointers)
1. N≥80 sweep; FR + Δld with **95% bootstrap CIs**.
2. Validate on **unquantised** models ≥2 families & scales.
3. Validate stage labels via **semantic parsing / token-level activation clustering**.
4. **Occurrence-indexed** patching (Computation-1 vs -2 …): initial error vs accumulation.
5. Benchmark **proportional vs DTW vs step-based** alignment.
6. Compare **residual-stream patching vs sentence-level text replacement**
   (resolve tension with Thought Anchors 2025: planning > arithmetic sentences).

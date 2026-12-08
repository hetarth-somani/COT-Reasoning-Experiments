"""Dataset construction, model loading, trace generation, and pair assembly.

Heavy dependencies (torch / transformers / datasets) are imported lazily inside the
functions so that importing this module stays cheap for unit tests and tooling.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")

_DTYPES = {
    "float16": "float16",
    "fp16": "float16",
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
}


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class Problem:
    id: int
    question: str
    answer_raw: str
    answer_num: str | None


@dataclass
class PairRecord:
    id: int
    question: str
    ground_truth: str
    prompt: str
    correct_trace: str
    wrong_trace: str
    correct_answer: str
    wrong_answer: str
    is_excluded: bool = False
    exclusion_reason: str | None = None

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, obj: dict) -> "PairRecord":
        return cls(**obj)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def normalise_number(value: Any) -> float | None:
    if value is None:
        return None
    s = str(value).strip().replace(",", "")
    try:
        return float(s)
    except ValueError:
        m = _NUMBER_RE.search(s)
        return float(m.group(0)) if m else None


def parse_answer(text: str, marker: str = "####") -> str | None:
    """Extract the numeric answer string from a generated trace."""
    if text is None:
        return None
    idx = text.rfind(marker)
    tail = text[idx + len(marker):] if idx >= 0 else text
    nums = list(_NUMBER_RE.finditer(tail))
    if not nums:
        return None
    # With a marker, the answer is the first number after it; without, the last.
    return nums[0].group(0) if idx >= 0 else nums[-1].group(0)


def save_jsonl(records: Iterable[Any], path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    out: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
def load_gsm8k(cfg: dict) -> list[Problem]:
    """Load the GSM8K hard-tail slice (config: dataset.start_index..end_index)."""
    from datasets import load_dataset

    ds_cfg = cfg["dataset"]
    ds = load_dataset(
        ds_cfg["name"], ds_cfg.get("config_name", "main"), split=ds_cfg["split"]
    )
    start = int(ds_cfg["start_index"])
    end = int(ds_cfg["end_index"])
    problems: list[Problem] = []
    for i in range(start, end + 1):
        row = ds[i]
        problems.append(
            Problem(
                id=i,
                question=row["question"],
                answer_raw=row["answer"],
                answer_num=parse_answer(row["answer"]),
            )
        )
    expected = ds_cfg.get("expected_count")
    if expected is not None and len(problems) != int(expected):
        print(f"[warn] expected {expected} hard-tail problems, loaded {len(problems)}")
    return problems


def format_prompt(cfg: dict, question: str) -> str:
    """Build the 8-shot CoT prompt for one question (ends with a space)."""
    p = cfg["prompt"]
    chunks: list[str] = []
    if p.get("instruction"):
        chunks.append(p["instruction"].strip())
    for ex in p.get("fewshot", []):
        if ex and ex.strip():
            chunks.append(ex.strip())
    chunks.append(p["question_template"].format(question=question).strip())
    return "\n\n".join(chunks) + " "


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def resolve_model_spec(cfg: dict, key: str) -> dict:
    models = cfg["models"]
    if key == "smoke":
        return models["smoke"][0]
    if key == "main":
        return models["main"][0]
    for group in ("smoke", "main"):
        for spec in models.get(group, []):
            if spec["hf_id"] == key:
                return spec
    raise KeyError(f"unknown model key/id: {key!r}")


def load_model(cfg: dict, key: str = "smoke"):
    """Load a model + tokenizer and return ``(model, tokenizer, spec)``.

    ``dtype: nf4``   -> 4-bit bitsandbytes (smoke test only)
    ``dtype: bfloat16`` -> unquantised; the dtype is asserted before use.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    spec = resolve_model_spec(cfg, key)
    hf_id = spec["hf_id"]
    dtype = str(spec.get("dtype", "bfloat16")).lower()
    revision = spec.get("revision", "main")
    device_map = spec.get("device_map", "auto")

    tokenizer = AutoTokenizer.from_pretrained(hf_id, revision=revision, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if dtype in ("nf4", "4bit"):
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            hf_id,
            quantization_config=bnb,
            device_map=device_map,
            revision=revision,
        )
    else:
        assert dtype in _DTYPES, f"unsupported dtype {dtype!r}"
        torch_dtype = getattr(torch, _DTYPES[dtype])
        model = AutoModelForCausalLM.from_pretrained(
            hf_id,
            torch_dtype=torch_dtype,
            device_map=device_map,
            revision=revision,
        )
        # Guardrail: never silently accept a quantised model for an unquantised run.
        if cfg.get("patching", {}).get("dtype_check", True):
            param_dtype = next(model.parameters()).dtype
            if param_dtype != torch_dtype:
                raise RuntimeError(
                    f"dtype assertion failed: requested {torch_dtype}, got {param_dtype}"
                )
            for module in model.modules():
                name = type(module).__name__.lower()
                if "4bit" in name or "8bit" in name:
                    raise RuntimeError(
                        "refusing quantised module in an unquantised run "
                        f"({type(module).__name__})"
                    )
    model.eval()
    return model, tokenizer, spec


def load_tokenizer(cfg: dict, key: str = "smoke"):
    """Load only the tokenizer (used by classification-only steps)."""
    from transformers import AutoTokenizer

    spec = resolve_model_spec(cfg, key)
    tokenizer = AutoTokenizer.from_pretrained(
        spec["hf_id"], revision=spec.get("revision", "main"), use_fast=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def model_layer_count(model) -> int:
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        raise AttributeError("model has no model.layers")
    return len(layers)


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
def _device(model):
    dev = getattr(model, "device", None)
    if dev is not None and str(dev) != "meta":
        return dev
    return next(model.parameters()).device


def _generate(
    model,
    tokenizer,
    prompt: str,
    cfg: dict,
    do_sample: bool,
    temperature: float,
) -> tuple[str, list[int]]:
    import torch

    gen_cfg = cfg["generation"]
    device = _device(model)
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
    input_ids = enc["input_ids"].to(device)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    kwargs: dict[str, Any] = dict(
        max_new_tokens=int(gen_cfg["max_new_tokens"]),
        do_sample=bool(do_sample),
        pad_token_id=pad_id,
    )
    if do_sample:
        kwargs["temperature"] = float(max(temperature, 1e-5))
    with torch.no_grad():
        out = model.generate(input_ids=input_ids, **kwargs)
    gen = out[0, input_ids.shape[1]:]
    text = tokenizer.decode(gen, skip_special_tokens=True)
    return text, gen.tolist()


def generate_correct_trace(cfg: dict, model, tokenizer, prompt: str):
    return _generate(
        model, tokenizer, prompt, cfg, do_sample=False, temperature=0.0
    )


def generate_continuation(
    cfg: dict,
    model,
    tokenizer,
    text: str,
    temperature: float | None = None,
) -> str:
    """Sample a continuation from an arbitrary prefix (sentence-replacement step)."""
    if temperature is None:
        sr = cfg.get("sentence_replacement", {}) or {}
        temperature = float(sr.get("temperature", 1.0))
    out, _ids = _generate(
        model, tokenizer, text, cfg, do_sample=True, temperature=temperature
    )
    return out


def generate_wrong_trace(
    cfg: dict,
    model,
    tokenizer,
    prompt: str,
    ground_truth: Any,
    rng: np.random.Generator | None = None,
):
    """Sample until an incorrect, parseable answer is produced (or retries exhaust)."""
    wc = cfg["generation"]["wrong"]
    lo = float(wc.get("temperature_min", 1.0))
    hi = float(wc.get("temperature_max", 1.4))
    max_retries = int(wc.get("max_retries", 10))
    rng = rng if rng is not None else np.random.default_rng(cfg.get("seed", 42))
    gt = normalise_number(ground_truth)
    for _ in range(max_retries):
        temp = float(rng.uniform(lo, hi))
        text, ids = _generate(
            model, tokenizer, prompt, cfg, do_sample=True, temperature=temp
        )
        ans = parse_answer(text, cfg["generation"].get("answer_marker", "####"))
        if ans is not None and normalise_number(ans) != gt:
            return text, ids, ans
    return None, None, None


# ---------------------------------------------------------------------------
# Pair construction
# ---------------------------------------------------------------------------
def build_pairs(
    cfg: dict,
    model,
    tokenizer,
    problems: Sequence[Problem],
    out_dir: str | Path | None = None,
    limit: int | None = None,
) -> list[PairRecord]:
    """Generate correct/wrong traces and assemble paired records."""
    marker = cfg["generation"].get("answer_marker", "####")
    rng = np.random.default_rng(int(cfg.get("seed", 42)))
    selected = list(problems)[:limit] if limit else list(problems)
    records: list[PairRecord] = []
    for prob in selected:
        prompt = format_prompt(cfg, prob.question)
        gt = prob.answer_num
        if gt is None:
            records.append(
                PairRecord(
                    id=prob.id,
                    question=prob.question,
                    ground_truth="",
                    prompt=prompt,
                    correct_trace="",
                    wrong_trace="",
                    correct_answer="",
                    wrong_answer="",
                    is_excluded=True,
                    exclusion_reason="unparseable_ground_truth",
                )
            )
            continue
        c_text, _c_ids = generate_correct_trace(cfg, model, tokenizer, prompt)
        c_ans = parse_answer(c_text, marker)
        if c_ans is None or normalise_number(c_ans) != normalise_number(gt):
            records.append(
                PairRecord(
                    id=prob.id,
                    question=prob.question,
                    ground_truth=str(gt),
                    prompt=prompt,
                    correct_trace=c_text,
                    wrong_trace="",
                    correct_answer=c_ans or "",
                    wrong_answer="",
                    is_excluded=True,
                    exclusion_reason="greedy_failure_or_parse",
                )
            )
            continue
        w_text, _w_ids, w_ans = generate_wrong_trace(
            cfg, model, tokenizer, prompt, gt, rng=rng
        )
        if w_text is None:
            records.append(
                PairRecord(
                    id=prob.id,
                    question=prob.question,
                    ground_truth=str(gt),
                    prompt=prompt,
                    correct_trace=c_text,
                    wrong_trace="",
                    correct_answer=c_ans,
                    wrong_answer="",
                    is_excluded=True,
                    exclusion_reason="wrong_trace_unavailable",
                )
            )
            continue
        records.append(
            PairRecord(
                id=prob.id,
                question=prob.question,
                ground_truth=str(gt),
                prompt=prompt,
                correct_trace=c_text,
                wrong_trace=w_text,
                correct_answer=c_ans,
                wrong_answer=w_ans,
            )
        )
    if out_dir is not None:
        out_dir = ensure_dir(out_dir)
        save_jsonl((r.to_json() for r in records), Path(out_dir) / "pairs.jsonl")
        stats = pair_stats(records)
        (Path(out_dir) / "stats.json").write_text(
            json.dumps(stats, indent=2), encoding="utf-8"
        )
    return records


def pair_stats(records: Sequence[PairRecord]) -> dict:
    excluded = [r for r in records if r.is_excluded]
    kept = [r for r in records if not r.is_excluded]
    reasons: dict[str, int] = {}
    for r in excluded:
        reasons[r.exclusion_reason or "unknown"] = (
            reasons.get(r.exclusion_reason or "unknown", 0) + 1
        )
    return {
        "total_scanned": len(records),
        "correct_traces": sum(1 for r in records if r.correct_trace),
        "wrong_traces": sum(1 for r in records if r.wrong_trace),
        "excluded": len(excluded),
        "exclusion_reasons": reasons,
        "final_pairs": len(kept),
    }


def read_pairs(path: str | Path) -> list[PairRecord]:
    records = [PairRecord.from_json(o) for o in load_jsonl(path)]
    return records


def write_results(records: Iterable[dict], path: str | Path) -> None:
    save_jsonl(records, path)

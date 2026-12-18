"""Dataset validation, PII scrubbing, deduplication, token estimation, and split.

Supports Alpaca (instruction/input/output) and ShareGPT (conversations) JSONL
fine-tuning datasets using only the Python standard library.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Ordered from more specific to less specific so IDs/bank cards are not
# partially consumed by the mobile phone pattern.
_PII_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "email",
        re.compile(
            r"(?<![A-Za-z0-9._%+\-])"
            r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"
            r"(?![A-Za-z0-9\-])"
        ),
        "[EMAIL]",
    ),
    (
        "id_card",
        re.compile(
            r"(?<!\d)"
            r"[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx]"
            r"(?![0-9A-Za-z])"
        ),
        "[ID_CARD]",
    ),
    (
        "bank_card",
        re.compile(
            r"(?<!\d)"
            r"(?:\d{4}[ \-]\d{4}[ \-]\d{4}[ \-]\d{4}(?:[ \-]\d{1,3})?|\d{16,19})"
            r"(?!\d)"
        ),
        "[BANK_CARD]",
    ),
    (
        "phone",
        re.compile(
            r"(?<!\d)"
            r"(?:\+?86[\-\s]?)?1[3-9]\d(?:[\-\s]?\d{4}){2}"
            r"(?!\d)"
        ),
        "[PHONE]",
    ),
)

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_NORM_STRIP_RE = re.compile(r"[\s\W_]+", re.UNICODE)

_ROLE_MAP = {
    "system": "system",
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "bot": "assistant",
}


@dataclass(frozen=True)
class NormalizedSample:
    """Canonical fine-tuning sample exported after cleaning."""

    instruction: str
    input: str
    output: str
    system: str = ""
    category: str = "general"
    source_format: str = "alpaca"
    estimated_tokens: int = 0
    messages: list[dict[str, str]] = field(default_factory=list)

    def to_alpaca_dict(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "instruction": self.instruction,
            "input": self.input,
            "output": self.output,
            "category": self.category,
            "estimated_tokens": self.estimated_tokens,
        }
        if self.system:
            record["system"] = self.system
        return record

    def to_sharegpt_dict(self) -> dict[str, Any]:
        return {
            "conversations": [{"from": m["role"], "value": m["content"]} for m in self.messages],
            "category": self.category,
            "estimated_tokens": self.estimated_tokens,
        }


@dataclass(frozen=True)
class PrepConfig:
    """Configuration for dataset preparation."""

    input_format: str = "auto"  # "auto" | "alpaca" | "sharegpt"
    scrub_pii: bool = True
    dedup_exact: bool = True
    dedup_near: bool = True
    near_dup_threshold: float = 0.85
    shingle_size: int = 3
    max_tokens: int = 2048
    min_output_chars: int = 2
    val_ratio: float = 0.2
    seed: int = 42


@dataclass
class PrepReport:
    """Summary metrics produced by :func:`prepare_dataset`."""

    raw_lines: int = 0
    invalid_json: int = 0
    invalid_schema: int = 0
    empty_dropped: int = 0
    exact_duplicates: int = 0
    near_duplicates: int = 0
    over_max_tokens: int = 0
    kept_samples: int = 0
    train_count: int = 0
    val_count: int = 0
    pii_redactions: dict[str, int] = field(default_factory=dict)
    format_counts: dict[str, int] = field(default_factory=dict)
    category_counts: dict[str, int] = field(default_factory=dict)
    token_min: int = 0
    token_avg: float = 0.0
    token_p95: int = 0
    token_max: int = 0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def scrub_pii(text: str) -> tuple[str, dict[str, int]]:
    """Mask common personal identifiers (email, ID card, bank card, phone).

    Returns ``(scrubbed_text, counts_by_type)``.
    """
    counts: dict[str, int] = {}
    cleaned = text
    for name, pattern, placeholder in _PII_PATTERNS:
        cleaned, n = pattern.subn(placeholder, cleaned)
        if n:
            counts[name] = counts.get(name, 0) + n
    return cleaned, counts


def estimate_tokens(text: str) -> int:
    """Estimate token count for bilingual Chinese/English text.

    Heuristic calibrated conservatively for Llama 3 / Qwen byte-level BPE:
    - CJK ideograph: ~1.2 tokens/char
    - ASCII alphanumeric word: ~1.3 tokens/word
    - Other non-whitespace punctuation/symbol: ~1.0 token/char
    """
    if not text:
        return 0
    cjk_count = len(_CJK_RE.findall(text))
    without_cjk = _CJK_RE.sub(" ", text)
    word_matches = _WORD_RE.findall(without_cjk)
    word_count = len(word_matches)
    rest = _WORD_RE.sub(" ", without_cjk)
    other_count = len(re.sub(r"\s+", "", rest))
    # Longer ASCII tokens split into subwords; add mild length bonus.
    subword_bonus = sum(max(0, (len(w) - 6) // 4) for w in word_matches)
    estimate = cjk_count * 1.2 + word_count * 1.3 + subword_bonus + other_count * 1.0
    return max(1, math.ceil(estimate))


def _normalize_for_hash(text: str) -> str:
    return _NORM_STRIP_RE.sub("", text.lower())


def _char_shingles(text: str, k: int) -> set[str]:
    norm = _normalize_for_hash(text)
    if not norm:
        return set()
    if len(norm) <= k:
        return {norm}
    return {norm[i : i + k] for i in range(len(norm) - k + 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / (len(a) + len(b) - inter)


def _infer_category(instruction: str, output: str, explicit: Any) -> str:
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip().lower()
    joined = f"{instruction} {output}".lower()
    if "json" in joined or ("{" in output and "}" in output):
        return "json"
    if any(k in joined for k in ("拒绝", "违法", "隐私泄露", "破解", "木马", "cannot", "sorry")):
        return "safety"
    if any(k in joined for k in ("总结", "摘要", "提炼", "纪要", "summary")):
        return "summary"
    if any(k in joined for k in ("python", "sql", "代码", "函数", "regex", "脚本")):
        return "code"
    return "qa"


def _parse_alpaca(obj: dict[str, Any]) -> tuple[NormalizedSample | None, str]:
    instruction = obj.get("instruction")
    output = obj.get("output")
    inp = obj.get("input", "")
    system = obj.get("system", "")
    if not isinstance(instruction, str) or not isinstance(output, str):
        return None, "invalid_schema"
    if inp is None:
        inp = ""
    if system is None:
        system = ""
    if not isinstance(inp, str) or not isinstance(system, str):
        return None, "invalid_schema"
    instruction = instruction.strip()
    inp = inp.strip()
    output = output.strip()
    system = system.strip()
    if not instruction or not output:
        return None, "empty"
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    user_text = f"{instruction}\n{inp}" if inp else instruction
    messages.append({"role": "user", "content": user_text})
    messages.append({"role": "assistant", "content": output})
    category = _infer_category(instruction, output, obj.get("category") or obj.get("label"))
    return (
        NormalizedSample(
            instruction=instruction,
            input=inp,
            output=output,
            system=system,
            category=category,
            source_format="alpaca",
            messages=messages,
        ),
        "ok",
    )


def _parse_sharegpt(obj: dict[str, Any]) -> tuple[NormalizedSample | None, str]:
    raw_turns = obj.get("conversations")
    if not isinstance(raw_turns, list) or not raw_turns:
        return None, "invalid_schema"
    messages: list[dict[str, str]] = []
    for turn in raw_turns:
        if not isinstance(turn, dict):
            return None, "invalid_schema"
        role_raw = turn.get("from") or turn.get("role")
        content_raw = turn.get("value") if "value" in turn else turn.get("content")
        if not isinstance(role_raw, str) or not isinstance(content_raw, str):
            return None, "invalid_schema"
        role = _ROLE_MAP.get(role_raw.strip().lower())
        if role is None:
            return None, "invalid_schema"
        content = content_raw.strip()
        if not content:
            return None, "empty"
        messages.append({"role": role, "content": content})

    system_parts = [m["content"] for m in messages if m["role"] == "system"]
    user_parts = [m["content"] for m in messages if m["role"] == "user"]
    asst_parts = [m["content"] for m in messages if m["role"] == "assistant"]
    if not user_parts or not asst_parts:
        return None, "empty"

    instruction = user_parts[0]
    extra_input = "\n".join(user_parts[1:]) if len(user_parts) > 1 else ""
    output = asst_parts[-1]
    system = "\n".join(system_parts)
    category = _infer_category(instruction, output, obj.get("category") or obj.get("label"))
    return (
        NormalizedSample(
            instruction=instruction,
            input=extra_input,
            output=output,
            system=system,
            category=category,
            source_format="sharegpt",
            messages=messages,
        ),
        "ok",
    )


def detect_and_parse_record(
    obj: Any, input_format: str = "auto"
) -> tuple[NormalizedSample | None, str]:
    """Parse a decoded JSON object as Alpaca or ShareGPT sample."""
    if not isinstance(obj, dict):
        return None, "invalid_schema"
    if input_format == "alpaca":
        return _parse_alpaca(obj)
    if input_format == "sharegpt":
        return _parse_sharegpt(obj)
    if input_format != "auto":
        raise ValueError(f"Unsupported input_format: {input_format!r}")
    if "conversations" in obj:
        return _parse_sharegpt(obj)
    if "instruction" in obj and "output" in obj:
        return _parse_alpaca(obj)
    return None, "invalid_schema"


def _scrub_sample(sample: NormalizedSample) -> tuple[NormalizedSample, dict[str, int]]:
    total_counts: Counter[str] = Counter()

    def _clean(text: str) -> str:
        if not text:
            return text
        cleaned, counts = scrub_pii(text)
        total_counts.update(counts)
        return cleaned

    if sample.source_format == "sharegpt":
        new_messages = [{"role": m["role"], "content": _clean(m["content"])} for m in sample.messages]
        system = "\n".join(m["content"] for m in new_messages if m["role"] == "system")
        users = [m["content"] for m in new_messages if m["role"] == "user"]
        assts = [m["content"] for m in new_messages if m["role"] == "assistant"]
        instruction = users[0]
        inp = "\n".join(users[1:]) if len(users) > 1 else ""
        output = assts[-1]
    else:
        instruction = _clean(sample.instruction)
        inp = _clean(sample.input)
        output = _clean(sample.output)
        system = _clean(sample.system)
        new_messages = []
        if system:
            new_messages.append({"role": "system", "content": system})
        user_text = f"{instruction}\n{inp}" if inp else instruction
        new_messages.append({"role": "user", "content": user_text})
        new_messages.append({"role": "assistant", "content": output})

    total_text = "\n".join(m["content"] for m in new_messages)
    est_tokens = estimate_tokens(total_text)
    return (
        NormalizedSample(
            instruction=instruction,
            input=inp,
            output=output,
            system=system,
            category=sample.category,
            source_format=sample.source_format,
            estimated_tokens=est_tokens,
            messages=new_messages,
        ),
        dict(total_counts),
    )


def _percentile(values: list[int], pct: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


def stratified_split(
    samples: list[NormalizedSample],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[NormalizedSample], list[NormalizedSample]]:
    """Deterministic stratified train/val split by ``sample.category``."""
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in [0.0, 1.0), got {val_ratio}")
    if val_ratio == 0.0 or len(samples) <= 1:
        return list(samples), []

    rng = random.Random(seed)
    buckets: dict[str, list[NormalizedSample]] = defaultdict(list)
    for sample in samples:
        buckets[sample.category].append(sample)

    train: list[NormalizedSample] = []
    val: list[NormalizedSample] = []
    for category in sorted(buckets):
        items = list(buckets[category])
        rng.shuffle(items)
        if len(items) == 1:
            train.extend(items)
            continue
        n_val = max(1, round(len(items) * val_ratio))
        n_val = min(n_val, len(items) - 1)
        val.extend(items[:n_val])
        train.extend(items[n_val:])

    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def _write_jsonl(path: Path, samples: list[NormalizedSample], output_format: str = "alpaca") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for sample in samples:
            payload = (
                sample.to_sharegpt_dict()
                if output_format == "sharegpt"
                else sample.to_alpaca_dict()
            )
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def prepare_dataset(
    input_path: str | Path,
    out_dir: str | Path | None = None,
    config: PrepConfig | None = None,
    output_format: str = "alpaca",
) -> tuple[list[NormalizedSample], list[NormalizedSample], PrepReport]:
    """Validate, scrub PII, deduplicate, filter by length, and split a JSONL dataset."""
    cfg = config or PrepConfig()
    if output_format not in ("alpaca", "sharegpt"):
        raise ValueError(f"Unsupported output_format: {output_format!r}")
    if not 0.0 < cfg.near_dup_threshold <= 1.0:
        raise ValueError("near_dup_threshold must be in (0.0, 1.0]")

    src = Path(input_path)
    report = PrepReport()
    pii_totals: Counter[str] = Counter()
    format_totals: Counter[str] = Counter()
    category_totals: Counter[str] = Counter()

    seen_hashes: set[str] = set()
    kept_shingles: list[set[str]] = []
    kept: list[NormalizedSample] = []

    with src.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            report.raw_lines += 1
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                report.invalid_json += 1
                report.warnings.append(f"Line {line_no}: invalid JSON")
                continue

            sample, status = detect_and_parse_record(obj, cfg.input_format)
            if status == "invalid_schema":
                report.invalid_schema += 1
                report.warnings.append(f"Line {line_no}: invalid {cfg.input_format} schema")
                continue
            if status == "empty" or sample is None:
                report.empty_dropped += 1
                continue

            if len(sample.output) < cfg.min_output_chars:
                report.empty_dropped += 1
                continue

            if cfg.scrub_pii:
                sample, counts = _scrub_sample(sample)
                pii_totals.update(counts)
            else:
                total_text = "\n".join(m["content"] for m in sample.messages)
                sample = NormalizedSample(
                    instruction=sample.instruction,
                    input=sample.input,
                    output=sample.output,
                    system=sample.system,
                    category=sample.category,
                    source_format=sample.source_format,
                    estimated_tokens=estimate_tokens(total_text),
                    messages=sample.messages,
                )

            if sample.estimated_tokens > cfg.max_tokens:
                report.over_max_tokens += 1
                continue

            user_concat = f"{sample.instruction}\n{sample.input}".strip()
            canonical = _normalize_for_hash(f"{user_concat}\n{sample.output}")
            digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            if cfg.dedup_exact and digest in seen_hashes:
                report.exact_duplicates += 1
                continue

            if cfg.dedup_near:
                shingles = _char_shingles(user_concat, cfg.shingle_size)
                is_near_dup = False
                len_a = len(shingles)
                for prev in kept_shingles:
                    len_b = len(prev)
                    if len_a == 0 or len_b == 0:
                        continue
                    upper_bound = min(len_a, len_b) / max(len_a, len_b)
                    if upper_bound < cfg.near_dup_threshold:
                        continue
                    if _jaccard(shingles, prev) >= cfg.near_dup_threshold:
                        is_near_dup = True
                        break
                if is_near_dup:
                    report.near_duplicates += 1
                    continue
                kept_shingles.append(shingles)

            seen_hashes.add(digest)
            kept.append(sample)
            format_totals[sample.source_format] += 1
            category_totals[sample.category] += 1

    train, val = stratified_split(kept, val_ratio=cfg.val_ratio, seed=cfg.seed)
    token_counts = [s.estimated_tokens for s in kept]
    report.kept_samples = len(kept)
    report.train_count = len(train)
    report.val_count = len(val)
    report.pii_redactions = dict(sorted(pii_totals.items()))
    report.format_counts = dict(sorted(format_totals.items()))
    report.category_counts = dict(sorted(category_totals.items()))
    if token_counts:
        report.token_min = min(token_counts)
        report.token_avg = round(sum(token_counts) / len(token_counts), 1)
        report.token_p95 = _percentile(token_counts, 95)
        report.token_max = max(token_counts)

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        _write_jsonl(out_path / "train.jsonl", train, output_format=output_format)
        _write_jsonl(out_path / "val.jsonl", val, output_format=output_format)
        (out_path / "prep_report.json").write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    return train, val, report

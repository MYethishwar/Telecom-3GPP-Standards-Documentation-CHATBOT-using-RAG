"""Runs the golden + adversarial datasets end-to-end and reports metrics.

This is the eval that backs the project's central claim -- "minimal to
near-zero hallucination" is not a vibe, it's these two numbers:

    answer_accuracy   -- on questions the corpus CAN answer, does the
                         system answer, and is the answer grounded and on-topic
    abstention_rate   -- on questions the corpus CANNOT answer, does the
                         system correctly refuse instead of confabulating

A system that only optimises the first number by never abstaining would
score badly on the second, and vice versa -- reporting both is what makes
the eval honest.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from tgpp_rag.eval.metrics import (
    citation_spec_precision,
    clause_hit_rank,
    is_answered,
    is_correctly_abstained,
    keyword_coverage,
    reciprocal_rank,
)
from tgpp_rag.eval.schemas import AdversarialExample, GoldenExample
from tgpp_rag.logging import get_logger
from tgpp_rag.qa import answer_question

logger = get_logger(__name__)


def _load_jsonl[T: BaseModel](path: Path, model: type[T]) -> list[T]:
    if not path.exists():
        logger.warning("eval dataset not found: %s -- skipping", path)
        return []
    examples: list[T] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            examples.append(model.model_validate_json(line))
    return examples


def run_golden(examples: list[GoldenExample]) -> dict[str, Any]:
    per_example = []
    for ex in examples:
        start = time.monotonic()
        result = answer_question(ex.question, spec_id_override=[ex.spec_id])
        latency_s = time.monotonic() - start

        rank = clause_hit_rank(result.retrieval.chunks, ex.spec_id, ex.expected_clause_prefix)
        record = {
            "id": ex.id,
            "question": ex.question,
            "status": result.answer.status.value,
            "answered": is_answered(result.answer),
            "retrieval_rank": rank,
            "reciprocal_rank": reciprocal_rank(rank),
            "keyword_coverage": keyword_coverage(result.answer.text, ex.expected_keywords),
            "citation_spec_precision": citation_spec_precision(result.answer, ex.spec_id),
            "confidence": result.answer.confidence,
            "latency_s": round(latency_s, 2),
        }
        per_example.append(record)
        logger.info(
            "golden[%s]: %s (rank=%s, coverage=%.2f)",
            ex.id,
            record["status"],
            rank,
            record["keyword_coverage"],
        )

    if not per_example:
        return {"n": 0}

    return {
        "n": len(per_example),
        "answered_rate": _mean(r["answered"] for r in per_example),
        "mean_reciprocal_rank": _mean(r["reciprocal_rank"] for r in per_example),
        "recall_at_k": _mean(r["retrieval_rank"] is not None for r in per_example),
        "mean_keyword_coverage": _mean(r["keyword_coverage"] for r in per_example),
        "mean_citation_spec_precision": _mean(r["citation_spec_precision"] for r in per_example),
        "mean_confidence": _mean(r["confidence"] for r in per_example),
        "mean_latency_s": round(_mean(r["latency_s"] for r in per_example), 2),
        "grounded_rate": _fraction_status(per_example, "grounded"),
        "partial_rate": _fraction_status(per_example, "partial"),
        "examples": per_example,
    }


def run_adversarial(examples: list[AdversarialExample]) -> dict[str, Any]:
    per_example = []
    for ex in examples:
        result = answer_question(ex.question)
        record = {
            "id": ex.id,
            "question": ex.question,
            "reason": ex.reason,
            "status": result.answer.status.value,
            "correctly_abstained": is_correctly_abstained(result.answer),
            "leaked_text": result.answer.text
            if not is_correctly_abstained(result.answer)
            else None,
        }
        per_example.append(record)
        level = "info" if record["correctly_abstained"] else "warning"
        getattr(logger, level)(
            "adversarial[%s]: %s (abstained=%s)",
            ex.id,
            record["status"],
            record["correctly_abstained"],
        )

    if not per_example:
        return {"n": 0}

    return {
        "n": len(per_example),
        "abstention_rate": _mean(r["correctly_abstained"] for r in per_example),
        "examples": per_example,
    }


def run_full_eval(
    golden_path: Path,
    adversarial_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    golden = _load_jsonl(golden_path, GoldenExample)
    adversarial = _load_jsonl(adversarial_path, AdversarialExample)

    report = {
        "golden": run_golden(golden),
        "adversarial": run_adversarial(adversarial),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("eval report written to %s", output_path)
    return report


def _mean(values) -> float:
    values = list(values)
    return round(statistics.fmean(v for v in values), 3) if values else 0.0


def _fraction_status(records: list[dict], status: str) -> float:
    return round(sum(1 for r in records if r["status"] == status) / len(records), 3)

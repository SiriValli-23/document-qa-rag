"""
metrics.py

Evaluation metrics for the RAG pipeline.

Metrics
-------
retrieval_hit_rate
    For each evaluation sample, check whether at least one of the
    expected source passages appears in the retrieved chunks. The hit
    rate is the fraction of samples for which this is true.

answer_similarity
    Simple token-level F1 between the expected and generated answers
    (no external model required).

chunking_strategy_comparison
    Run the retrieval stage under two or more chunking configurations
    and compare their hit rates side-by-side.
"""

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .dataset import EvalSample, EvaluationDataset

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class SampleResult:
    """Evaluation outcome for a single Q&A sample."""

    sample_id: str
    question: str
    expected_answer: str
    generated_answer: str
    retrieved_texts: List[str]              # Raw text of retrieved chunks.
    hit: bool                               # True if any source passage was found.
    answer_f1: float                        # Token-overlap F1 (0–1).
    latency_seconds: float = 0.0


@dataclass
class StrategyResult:
    """Aggregated results for one chunking strategy configuration."""

    strategy_name: str
    chunk_size: int
    chunk_overlap: int
    hit_rate: float                         # Fraction of samples that are hits.
    mean_answer_f1: float
    mean_latency_seconds: float
    sample_results: List[SampleResult] = field(default_factory=list)
    total_samples: int = 0
    total_hits: int = 0

    def as_dict(self) -> dict:
        return {
            "strategy": self.strategy_name,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "hit_rate": round(self.hit_rate, 4),
            "mean_answer_f1": round(self.mean_answer_f1, 4),
            "mean_latency_s": round(self.mean_latency_seconds, 4),
            "total_samples": self.total_samples,
            "total_hits": self.total_hits,
        }


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------


def _tokenize(text: str) -> List[str]:
    """Lowercase and split on non-alphanumeric characters."""
    return re.findall(r"\b\w+\b", text.lower())


def token_f1(expected: str, generated: str) -> float:
    """Compute token-level F1 between two strings.

    Returns a float in [0, 1]. A score of 1.0 means the token sets are
    identical; 0.0 means no tokens overlap.
    """
    expected_tokens = set(_tokenize(expected))
    generated_tokens = set(_tokenize(generated))

    if not expected_tokens or not generated_tokens:
        return 0.0

    common = expected_tokens & generated_tokens
    if not common:
        return 0.0

    precision = len(common) / len(generated_tokens)
    recall = len(common) / len(expected_tokens)
    return 2 * precision * recall / (precision + recall)


def passage_hit(source_passages: List[str], retrieved_texts: List[str]) -> bool:
    """Return True if any source passage is substantially contained in any
    retrieved chunk (case-insensitive substring match with a 80 % overlap
    threshold to allow minor whitespace differences).
    """
    for passage in source_passages:
        passage_tokens = set(_tokenize(passage))
        if not passage_tokens:
            continue
        for chunk_text in retrieved_texts:
            chunk_tokens = set(_tokenize(chunk_text))
            overlap = len(passage_tokens & chunk_tokens) / len(passage_tokens)
            if overlap >= 0.8:
                return True
    return False


# ---------------------------------------------------------------------------
# Main evaluation class
# ---------------------------------------------------------------------------


class EvaluationMetrics:
    """Evaluate a RAG pipeline against a labelled dataset.

    The class is intentionally decoupled from the core module: it accepts
    a callable *ask_fn* that wraps whatever RAG pipeline is under test.

    ask_fn signature
    ----------------
        ask_fn(question: str) -> dict

    The returned dict must contain at least:
        "answer"           (str)        Generated answer text.
        "retrieved_chunks" (list[dict]) Each dict must have a "text" key.
    """

    def __init__(self, dataset: Optional[EvaluationDataset] = None):
        """
        Args:
            dataset: EvaluationDataset to evaluate against. If None, the
                     default bundled dataset is loaded automatically.
        """
        self.dataset = dataset or EvaluationDataset()

    # ------------------------------------------------------------------
    # Retrieval hit rate
    # ------------------------------------------------------------------

    def retrieval_hit_rate(
        self,
        ask_fn: Callable[[str], Dict[str, Any]],
        sample_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Compute retrieval hit rate across the dataset.

        Args:
            ask_fn:     Callable that accepts a question and returns a result
                        dict with 'answer' and 'retrieved_chunks'.
            sample_ids: If given, evaluate only those sample IDs.

        Returns:
            Dict with keys: hit_rate, total_samples, total_hits,
            mean_answer_f1, sample_results.
        """
        samples = self._select_samples(sample_ids)
        results: List[SampleResult] = []

        for sample in samples:
            result = self._evaluate_sample(ask_fn, sample)
            results.append(result)

        hits = sum(r.hit for r in results)
        hit_rate = hits / len(results) if results else 0.0
        mean_f1 = sum(r.answer_f1 for r in results) / len(results) if results else 0.0

        logger.info(
            "Hit rate: %.2f%%  (%d/%d)  |  Mean F1: %.4f",
            hit_rate * 100,
            hits,
            len(results),
            mean_f1,
        )
        return {
            "hit_rate": round(hit_rate, 4),
            "total_samples": len(results),
            "total_hits": hits,
            "mean_answer_f1": round(mean_f1, 4),
            "sample_results": results,
        }

    # ------------------------------------------------------------------
    # Chunking strategy comparison
    # ------------------------------------------------------------------

    def compare_chunking_strategies(
        self,
        pipeline_factory: Callable[[str, int, int], Any],
        strategies: List[Dict[str, Any]],
        sample_ids: Optional[List[str]] = None,
    ) -> List[StrategyResult]:
        """Compare multiple chunking configurations side by side.

        Args:
            pipeline_factory: Callable that accepts
                (strategy_name: str, chunk_size: int, chunk_overlap: int)
                and returns a configured pipeline object with an
                ``ask(question)`` method matching the ask_fn contract.

            strategies: List of config dicts, each with keys:
                - name          (str) Human-readable label.
                - chunk_size    (int) Characters per chunk.
                - chunk_overlap (int) Overlap characters.

                Example:
                    [
                        {"name": "fixed-256",      "chunk_size": 256, "chunk_overlap": 0},
                        {"name": "overlap-512-64", "chunk_size": 512, "chunk_overlap": 64},
                    ]

            sample_ids: Evaluate only these sample IDs (all by default).

        Returns:
            List of StrategyResult objects, one per strategy, sorted by
            hit_rate descending.
        """
        samples = self._select_samples(sample_ids)
        strategy_results: List[StrategyResult] = []

        for cfg in strategies:
            name = cfg.get("name", "unnamed")
            chunk_size = cfg.get("chunk_size", 500)
            chunk_overlap = cfg.get("chunk_overlap", 0)

            logger.info(
                "Evaluating strategy '%s' (size=%d, overlap=%d) on %d samples ...",
                name,
                chunk_size,
                chunk_overlap,
                len(samples),
            )

            pipeline = pipeline_factory(name, chunk_size, chunk_overlap)
            ask_fn: Callable[[str], Dict[str, Any]] = pipeline.ask

            sample_results: List[SampleResult] = []
            for sample in samples:
                sample_results.append(self._evaluate_sample(ask_fn, sample))

            hits = sum(r.hit for r in sample_results)
            hit_rate = hits / len(sample_results) if sample_results else 0.0
            mean_f1 = (
                sum(r.answer_f1 for r in sample_results) / len(sample_results)
                if sample_results
                else 0.0
            )
            mean_latency = (
                sum(r.latency_seconds for r in sample_results) / len(sample_results)
                if sample_results
                else 0.0
            )

            strategy_results.append(
                StrategyResult(
                    strategy_name=name,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    hit_rate=round(hit_rate, 4),
                    mean_answer_f1=round(mean_f1, 4),
                    mean_latency_seconds=round(mean_latency, 4),
                    sample_results=sample_results,
                    total_samples=len(sample_results),
                    total_hits=hits,
                )
            )

        strategy_results.sort(key=lambda r: r.hit_rate, reverse=True)
        self._log_comparison_table(strategy_results)
        return strategy_results

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _evaluate_sample(
        self,
        ask_fn: Callable[[str], Dict[str, Any]],
        sample: EvalSample,
    ) -> SampleResult:
        """Run ask_fn for one sample and compute its metrics."""
        t0 = time.perf_counter()
        try:
            result = ask_fn(sample.question)
        except Exception as exc:  # noqa: BLE001
            logger.warning("ask_fn failed for sample '%s': %s", sample.id, exc)
            result = {"answer": "", "retrieved_chunks": []}
        latency = time.perf_counter() - t0

        generated_answer: str = result.get("answer", "")
        retrieved_chunks: List[dict] = result.get("retrieved_chunks", [])
        retrieved_texts = [c.get("text", "") for c in retrieved_chunks]

        hit = passage_hit(sample.source_passages, retrieved_texts)
        f1 = token_f1(sample.expected_answer, generated_answer)

        return SampleResult(
            sample_id=sample.id,
            question=sample.question,
            expected_answer=sample.expected_answer,
            generated_answer=generated_answer,
            retrieved_texts=retrieved_texts,
            hit=hit,
            answer_f1=round(f1, 4),
            latency_seconds=round(latency, 4),
        )

    def _select_samples(self, sample_ids: Optional[List[str]]) -> List[EvalSample]:
        if sample_ids is None:
            return self.dataset.samples
        selected = [self.dataset.get_by_id(sid) for sid in sample_ids]
        missing = [sid for sid, s in zip(sample_ids, selected) if s is None]
        if missing:
            logger.warning("Sample IDs not found: %s", missing)
        return [s for s in selected if s is not None]

    @staticmethod
    def _log_comparison_table(results: List[StrategyResult]) -> None:
        header = f"{'Strategy':<25} {'HitRate':>8} {'F1':>8} {'Latency(s)':>11}"
        logger.info("\nChunking strategy comparison:\n%s", header)
        logger.info("-" * len(header))
        for r in results:
            logger.info(
                "%-25s %8.2f%% %8.4f %11.4f",
                r.strategy_name,
                r.hit_rate * 100,
                r.mean_answer_f1,
                r.mean_latency_seconds,
            )

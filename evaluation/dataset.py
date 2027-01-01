"""
dataset.py

Load and validate the evaluation dataset from a JSON file.

The expected JSON format is a list of objects, each with:
    id               (str)        Unique sample identifier.
    question         (str)        The evaluation question.
    expected_answer  (str)        The reference (gold) answer.
    source_passages  (list[str])  Passages that contain the answer.
    source_document  (str)        Originating PDF filename.
    category         (str)        Optional semantic category tag.
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

# Default location of the bundled evaluation set.
DEFAULT_DATASET_PATH = Path(__file__).parent.parent / "data" / "evaluation_set.json"


@dataclass
class EvalSample:
    """One question-answer pair with associated metadata."""

    id: str
    question: str
    expected_answer: str
    source_passages: List[str]
    source_document: str
    category: str = "general"

    def __post_init__(self) -> None:
        if not self.question.strip():
            raise ValueError(f"Sample '{self.id}' has an empty question.")
        if not self.expected_answer.strip():
            raise ValueError(f"Sample '{self.id}' has an empty expected_answer.")
        if not self.source_passages:
            raise ValueError(f"Sample '{self.id}' has no source_passages.")


class EvaluationDataset:
    """Load, validate, and expose an evaluation dataset."""

    def __init__(self, path: str | Path = DEFAULT_DATASET_PATH):
        """
        Args:
            path: Path to a JSON file containing a list of EvalSample objects.
        """
        self.path = Path(path).resolve()
        self._samples: List[EvalSample] = []
        self._load()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._samples)

    def __iter__(self):
        return iter(self._samples)

    def __getitem__(self, index: int) -> EvalSample:
        return self._samples[index]

    @property
    def samples(self) -> List[EvalSample]:
        """All loaded samples (read-only list)."""
        return list(self._samples)

    def filter_by_category(self, category: str) -> List[EvalSample]:
        """Return samples whose category matches *category* (case-insensitive)."""
        cat = category.lower()
        return [s for s in self._samples if s.category.lower() == cat]

    def categories(self) -> List[str]:
        """Sorted list of unique category tags in the dataset."""
        return sorted({s.category for s in self._samples})

    def get_by_id(self, sample_id: str) -> Optional[EvalSample]:
        """Look up a sample by its id field."""
        for s in self._samples:
            if s.id == sample_id:
                return s
        return None

    def summary(self) -> dict:
        """High-level statistics about the dataset."""
        return {
            "total_samples": len(self._samples),
            "categories": self.categories(),
            "samples_per_category": {
                cat: len(self.filter_by_category(cat)) for cat in self.categories()
            },
            "source_documents": sorted({s.source_document for s in self._samples}),
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load(self) -> None:
        if not self.path.exists():
            raise FileNotFoundError(f"Evaluation dataset not found: {self.path}")

        with open(self.path, encoding="utf-8") as fh:
            raw = json.load(fh)

        if not isinstance(raw, list):
            raise ValueError("Evaluation dataset JSON must be a list of objects.")

        samples: List[EvalSample] = []
        errors: List[str] = []

        for i, item in enumerate(raw):
            try:
                sample = EvalSample(
                    id=item.get("id", f"auto_{i}"),
                    question=item["question"],
                    expected_answer=item["expected_answer"],
                    source_passages=item.get("source_passages", []),
                    source_document=item.get("source_document", ""),
                    category=item.get("category", "general"),
                )
                samples.append(sample)
            except (KeyError, ValueError) as exc:
                errors.append(f"  Item {i}: {exc}")

        if errors:
            logger.warning(
                "Skipped %d malformed samples:\n%s", len(errors), "\n".join(errors)
            )

        self._samples = samples
        logger.info(
            "Loaded %d evaluation samples from '%s'.", len(self._samples), self.path
        )

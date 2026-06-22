"""Abstract base class for dataset adapters."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterator, Optional

from qc.schemas import SpeechSample


class DatasetAdapter(ABC):
    @abstractmethod
    def ingest(self, limit: Optional[int] = None) -> Iterator[SpeechSample]:
        """Yield SpeechSample objects from the dataset source."""
        ...

    @abstractmethod
    def name(self) -> str:
        """Return a human-readable dataset name."""
        ...

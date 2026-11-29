from abc import ABC, abstractmethod
from typing import List, Tuple

import numpy as np


class Index(ABC):
    @abstractmethod
    def add(self, vectors: np.ndarray, metas: List[dict]) -> None: ...

    @abstractmethod
    def search(self, query: np.ndarray, k: int) -> List[Tuple[float, dict]]: ...

    @abstractmethod
    def save(self, path: str) -> None: ...

    @classmethod
    @abstractmethod
    def load(cls, path: str) -> "Index": ...

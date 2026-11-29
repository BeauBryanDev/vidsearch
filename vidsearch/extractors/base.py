from abc import ABC, abstractmethod
from typing import Iterator, Tuple

from PIL import Image


class Extractor(ABC):
    @abstractmethod
    def frames(self, path: str) -> Iterator[Tuple[float, Image.Image]]:
        """Yield (timestamp_seconds, PIL image)."""

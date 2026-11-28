from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class Config:
    input: Path
    output: Path
    tracker: str = 'csrt'
    weights: str = 'sam_b.pt'
    device: str = 'cpu'
    history: int = 90
    show: bool = False
    roi: tuple[int, int, int, int] | None = None

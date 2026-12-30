"""Central paths and project constants."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    """Filesystem locations derived from the repository root."""

    root: Path = Path(__file__).resolve().parent.parent
    data: Path = root / "data"
    checkpoints: Path = root / "checkpoints"
    reports: Path = root / "reports"
    mlruns: Path = root / "mlruns"


PATHS = Paths()
RANDOM_SEED: int = 42
LABEL_NAMES: dict[int, str] = {0: "Real", 1: "Fake"}

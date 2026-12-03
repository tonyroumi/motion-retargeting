from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    project_root: Path
    data_root: Path

    raw_data: Path
    body_models: Path


def get_paths() -> Paths:
    project_root = Path(__file__).resolve().parents[3]

    data_root =  project_root / "data"

    return Paths(
        project_root=project_root,
        data_root=data_root,

        raw_data=data_root / "raw",
        body_models=data_root / "assets" / "body_models",
    )


PATHS = get_paths()

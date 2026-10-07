"""Explicit project-relative paths with no import-time filesystem writes."""

from dataclasses import dataclass
from pathlib import Path
import re


@dataclass(frozen=True)
class ProjectPaths:
    root: Path

    def __post_init__(self) -> None:
        root = Path(self.root).resolve()
        if not root.is_dir():
            raise ValueError("project root must be an existing directory")
        object.__setattr__(self, "root", root)

    def _inside(self, *parts: str) -> Path:
        candidate = self.root.joinpath(*parts).resolve()
        if not candidate.is_relative_to(self.root):
            raise ValueError("output path escapes project root")
        return candidate

    @property
    def config(self) -> Path:
        return self._inside("config")

    @property
    def experiments(self) -> Path:
        return self._inside("experiments")

    @property
    def models(self) -> Path:
        return self._inside("models")

    @property
    def logs(self) -> Path:
        return self._inside("logs")

    def run_directory(self, run_id: str) -> Path:
        if not isinstance(run_id, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", run_id
        ):
            raise ValueError("run_id must be a safe 1-64 character identifier")
        # Windows treats trailing dots specially and reserves device basenames.
        if run_id.endswith(".") or run_id.split(".")[0].upper() in {
            "CON", "PRN", "AUX", "NUL",
            *(f"COM{i}" for i in range(1, 10)),
            *(f"LPT{i}" for i in range(1, 10)),
        }:
            raise ValueError("run_id is not a valid Windows directory name")
        return self._inside("experiments", run_id)

    def create_run_directory(self, run_id: str) -> Path:
        path = self.run_directory(run_id)
        path.mkdir(parents=True, exist_ok=False)
        return path

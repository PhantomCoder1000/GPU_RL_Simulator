"""Run from the repository with its existing Windows virtual environment."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from gpu_robot_platform.rl.cli import main
    raise SystemExit(main())

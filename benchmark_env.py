"""Run the environment benchmark from the checkout without package installation."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from gpu_robot_platform.benchmarking.cli import main

    raise SystemExit(main())

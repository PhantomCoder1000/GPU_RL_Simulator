"""Windows-safe guarded GUI launcher using the repository's existing venv."""

import multiprocessing
import sys
from pathlib import Path

if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from gpu_robot_platform.gui.app import main
    raise SystemExit(main())
